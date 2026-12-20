"""Injection-recovery of galaxy light on real DR1 sky: how much of a galaxy's
flux each model keeps, in circular apertures of growing radius, with the true
flux known.

    flux_injection.py OUT.npz NAME=MODEL.onnx ... [--windows-dir DIR] [--workers 8 --threads 8]

On real sky the true flux of a faint galaxy is unknown: Euclid's own aperture
flux stands in for it, and fainter than ~24 mag one galaxy's is noise
dominated. Here the truth is known by construction:

1. Donors: isolated, bright (VIS <= 23.5 mag), extended (VIS peak pixel < 6% of
   the flux, r50 >= 0.25") real DR1 galaxies, cut from the windows themselves:
   local background removed, the VIS+NISP footprint grown 4 px with a soft
   (1 px Gaussian) edge, all four bands. A donor is only ever scaled DOWN by at
   least 0.5 mag, so the Euclid noise it carries is <= 63% of the sky's (adding
   <= 18% to the local noise), zero-mean, and part of the truth like the rest
   of the template.
2. Injection: per window, a 5x5 grid of spots 100 px apart (jittered 6 px)
   that are not near a blank pixel or a bright source and have no detected
   source within 8 px. For each target VIS magnitude (21-26.5 by 0.5) every
   spot gets a random donor (a random 90-degree rotation and flip), scaled to
   that total VIS magnitude; NISP keeps the donor's colours.
3. Each model super-resolves the window with and without the injections. The
   noise and all real sources are identical in both runs, so
   SR(with) - SR(without), summed 2x2 onto the LR grid, is the model's response to
   the injected galaxy alone; over an aperture it is compared with the
   injected template's flux in the same aperture (``truth_ap``).

Also stored, per injection, what the real-sky method measures (the old
``aperture_flux.py``): SR(with) and LR(with) summed in the aperture with other
sources' segments and bad pixels masked, each minus its median over a
3.5-5" annulus. Pooled over many galaxies its ratio should match the true
kept fraction if the real-sky plots are unbiased.

Output npz: one row per injection (window, magnitude, donor, position, the
window's noise sigma per band) with ``truth_tot`` (4,), ``truth_ap`` (4, R),
``sr_ap`` (M, 4, R), ``old_lr`` (4, R), ``old_sr`` (M, 4, R), ``old_truth``
(4, R: the template in the masked aperture), plus the donor catalogue.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from photutils.segmentation import detect_sources
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dr1_hole_test as ht  # noqa: E402

LO, HI = ht.INNER
N = HI - LO                     # the scored 512x512
PIX = 0.1                       # arcsec per LR pixel
RADII = np.array([0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
MAGS = np.arange(21.0, 27.0, 0.5)
ANNULUS = (3.5, 5.0)
RMAX = int(np.ceil(ANNULUS[1] / PIX)) + 1          # 51: measurement box half-size
HALF = 40                                           # donor template half-size (81 px)
SPOTS = np.arange(56, N, 100)                       # 56, 156, 256, 356, 456
JITTER = 6
CLEAR = 8                       # no detected source this close to a spot's centre
DET_SIGMA, DET_NPIX, SMOOTH = 2.0, 12, 1.5
DONOR_MAX_MAG = 23.5
DONOR_DM = 0.5                  # donors are scaled down by at least this many mag
DONOR_MAX_PEAK = 0.06           # VIS peak pixel / flux: above this, a star or a point-like core
DONOR_MIN_R50 = 0.25            # arcsec
BRIGHT_SIGMA = 300
NEAR = 60                       # px from a bright source
ZPE = np.array([ht.cs.SIM_ZEROPOINT_E[ht.ZP_KEY[b]] for b in ht.BANDS])
GROUPS = ("random", "deep")       # cov1/cov1b: single-coverage hole-test windows, mostly blank

YY, XX = np.mgrid[-RMAX:RMAX + 1, -RMAX:RMAX + 1]
RR = np.hypot(YY, XX) * PIX
ANN = (RR >= ANNULUS[0]) & (RR <= ANNULUS[1])  # noqa: SIM300
APS = [RR <= r + 1e-9 for r in RADII]  # noqa: SIM300

# per-worker state, set by _init in each worker (spawn-safe)
_DONORS: dict = {}
_MODELS: list = []
_RUNNERS: dict = {}
_SEED = 0


def mad(x: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def snr_map(img: np.ndarray) -> np.ndarray:
    s = ndi.gaussian_filter(img, SMOOTH)
    return s / mad(s)


def windows(root: Path, groups) -> list[Path]:
    """Window files, dropping any that overlaps an earlier one (same tile, < 640 px apart)."""
    files = sorted({f for g in groups for f in (root / g).glob("*.npz")})
    seen, keep = [], []
    for f in files:
        meta = json.loads(str(np.load(f)["meta"]))
        key = (meta["tile"], meta["x0"], meta["y0"])
        if any(t == key[0] and abs(x - key[1]) < 640 and abs(y - key[2]) < 640 for t, x, y in seen):
            continue
        seen.append(key)
        keep.append(f)
    return keep


def wid_of(f: Path) -> str:
    return f"{f.parent.name}/{f.stem}"


def scene(L: np.ndarray):
    """Blank/bad masks, noise, bright-source distance and detections of the inner 512x512."""
    blank = (L == 0).any(0)
    if blank.mean() > 0.5:
        return None
    sig = np.array([mad(L[i][~blank]) for i in range(4)])
    if not np.all(np.isfinite(sig) & (sig > 0)):
        return None
    bad = ndi.binary_dilation(blank, iterations=2)
    bright = L[0] > BRIGHT_SIGMA * sig[0]
    dist = ndi.distance_transform_edt(~bright) if bright.any() else np.full(blank.shape, 1e9)
    det_v = snr_map(np.where(blank, 0, L[0] / sig[0]))
    det_n = snr_map(np.where(blank, 0, sum(L[i] / sig[i] for i in (1, 2, 3)) / np.sqrt(3)))
    seg_v = detect_sources(det_v, DET_SIGMA, npixels=DET_NPIX)
    seg_n = detect_sources(det_n, DET_SIGMA, npixels=DET_NPIX)
    occ = np.zeros(blank.shape, bool)
    for s in (seg_v, seg_n):
        if s is not None:
            occ |= np.asarray(s.data) > 0
    return {"blank": blank, "bad": bad, "sig": sig, "dist": dist, "bright": bright,
            "seg_v": seg_v, "seg_n": seg_n, "occ": occ, "occ2": ndi.binary_dilation(occ, iterations=2)}


def load(f: Path):
    e = ht.electrons(np.load(f))
    return e, e[:, LO:HI, LO:HI].astype(np.float64)


def donors_of(f: Path) -> list[dict]:
    """Bright, isolated, extended galaxies of one window as background-free templates
    (from the whole 640x640 window: no SR is needed here)."""
    e, _ = load(f)
    L = e.astype(np.float64)
    n = L.shape[-1]
    sc = scene(L)
    if sc is None or sc["seg_v"] is None:
        return []
    lab = sc["seg_v"].data
    out = []
    c = RMAX
    crop = (slice(None), slice(c - HALF, c + HALF + 1), slice(c - HALF, c + HALF + 1))
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) > 2 * HALF - 20:
            continue
        core = lab[sl] == k
        f0 = L[0][sl][core].sum()
        if f0 <= 0 or ZPE[0] - 2.5 * np.log10(f0) > DONOR_MAX_MAG + 0.5:   # segment flux undercounts
            continue
        cy, cx = ndi.center_of_mass(np.clip(L[0][sl], 0, None) * core)
        if not (np.isfinite(cy) and np.isfinite(cx)):
            continue
        cy, cx = int(round(cy + sl[0].start)), int(round(cx + sl[1].start))
        if min(cy, cx) < RMAX or max(cy, cx) >= n - RMAX:
            continue
        box = (slice(cy - RMAX, cy + RMAX + 1), slice(cx - RMAX, cx + RMAX + 1))
        own = lab[box] == k
        if (sc["bright"][box] & ~ndi.binary_dilation(own, iterations=2)).any():   # its own core may be bright
            continue
        if sc["seg_n"] is not None:                  # the NISP segment(s) of the same galaxy
            nl = sc["seg_n"].data[box]
            ids = np.unique(nl[own])
            own = own | np.isin(nl, ids[ids > 0])
        mask = ndi.binary_dilation(own, iterations=4)
        if mask[crop[1:]].sum() != mask.sum():       # must fit in the template
            continue
        if (ndi.binary_dilation(mask, iterations=4) & sc["bad"][box]).any():
            continue
        others = sc["occ"][box] & ~own
        if (ndi.binary_dilation(mask, iterations=4) & others).any():
            continue
        ann = ANN & ~ndi.binary_dilation(sc["occ"][box], iterations=3) & ~sc["bad"][box]
        if ann.sum() < 200:
            continue
        stamp = L[:, box[0], box[1]]
        stamp = stamp - np.median(stamp[:, ann], axis=1)[:, None, None]
        tmpl = (stamp * ndi.gaussian_filter(mask.astype(np.float64), 1.0))[crop]
        tot = tmpl.sum((1, 2))
        if np.any(tot <= 0) or ZPE[0] - 2.5 * np.log10(tot[0]) > DONOR_MAX_MAG:
            continue
        if tmpl[0].max() / tot[0] > DONOR_MAX_PEAK:
            continue
        r = RR[crop[1:]].ravel()
        order = np.argsort(r)
        cum = np.cumsum(tmpl[0].ravel()[order])
        r50 = float(r[order][np.searchsorted(cum, 0.5 * tot[0])])
        if r50 < DONOR_MIN_R50:
            continue
        out.append({"tmpl": tmpl.astype(np.float32), "mag": ZPE - 2.5 * np.log10(tot),
                    "r50": r50, "src": wid_of(f)})
    return out


def sr_lr(runner, e: np.ndarray) -> np.ndarray:
    """The model's SR of the inner 512x512, 2x2-summed onto the LR grid."""
    return ht.super_resolve(runner, e).reshape(4, N, 2, N, 2).sum((2, 4)).astype(np.float64)


def _init(threads: int, models: list, seed: int, donors: dict) -> None:
    global _MODELS, _SEED
    _MODELS, _SEED = models, seed
    _DONORS.update(donors)
    for name, path in _MODELS:
        _RUNNERS[name] = ht.sr_cache.OnnxRunner(Path(path), threads)


def spots_of(sc: dict, rng: np.random.Generator) -> list[tuple[int, int]]:
    out = []
    for y in SPOTS:
        for x in SPOTS:
            y1 = int(np.clip(y + rng.integers(-JITTER, JITTER + 1), RMAX, N - RMAX - 1))
            x1 = int(np.clip(x + rng.integers(-JITTER, JITTER + 1), RMAX, N - RMAX - 1))
            if sc["bad"][y1 - HALF:y1 + HALF + 1, x1 - HALF:x1 + HALF + 1].any():
                continue
            if sc["dist"][y1, x1] < NEAR + HALF:
                continue
            if sc["occ"][y1 - CLEAR:y1 + CLEAR + 1, x1 - CLEAR:x1 + CLEAR + 1].any():
                continue
            out.append((y1, x1))
    return out


def run_window(job):
    wi, f = job
    t0 = time.time()
    e, L = load(f)
    sc = scene(L)
    if sc is None:
        return wi, None, 0.0
    rng = np.random.default_rng([_SEED, wi])
    spots = spots_of(sc, rng)
    if not spots:
        return wi, None, time.time() - t0
    names = [n for n, _ in _MODELS]
    S0 = [sr_lr(_RUNNERS[n], e) for n in names]
    dmag, dt, dsrc = _DONORS["mag"], _DONORS["tmpl"], _DONORS["src"]
    rows = []
    for mag in MAGS:
        ok = np.flatnonzero((dmag[:, 0] <= mag - DONOR_DM) & (dsrc != wid_of(f)))
        if ok.size == 0:
            continue
        e2 = e.copy()
        inj = []
        for y, x in spots:
            k = int(rng.choice(ok))
            t = np.rot90(dt[k], int(rng.integers(4)), axes=(1, 2))
            if rng.random() < 0.5:
                t = t[:, :, ::-1]
            t = t.astype(np.float64) * 10 ** (-0.4 * (mag - dmag[k, 0]))
            e2[:, LO + y - HALF:LO + y + HALF + 1, LO + x - HALF:LO + x + HALF + 1] += t.astype(np.float32)
            inj.append((y, x, k, t))
        L2 = e2[:, LO:HI, LO:HI].astype(np.float64)
        S1 = [sr_lr(_RUNNERS[n], e2) for n in names]
        for y, x, k, t in inj:
            box = (slice(y - RMAX, y + RMAX + 1), slice(x - RMAX, x + RMAX + 1))
            tp = np.zeros((4, 2 * RMAX + 1, 2 * RMAX + 1))
            tp[:, RMAX - HALF:RMAX + HALF + 1, RMAX - HALF:RMAX + HALF + 1] = t
            valid = ~sc["bad"][box] & ~sc["occ2"][box]
            ann = valid & ANN
            D = [s1[(slice(None),) + box] - s0[(slice(None),) + box] for s0, s1 in zip(S0, S1, strict=True)]
            W = [s1[(slice(None),) + box] for s1 in S1]
            Lb = L2[(slice(None),) + box]
            bl = np.median(Lb[:, ann], axis=1) if ann.sum() >= 200 else np.full(4, np.nan)
            bs = [np.median(w[:, ann], axis=1) if ann.sum() >= 200 else np.full(4, np.nan) for w in W]
            R = len(RADII)
            truth_ap, old_lr, old_truth = np.zeros((4, R)), np.zeros((4, R)), np.zeros((4, R))
            sr_ap, old_sr = np.zeros((len(names), 4, R)), np.zeros((len(names), 4, R))
            for ri, ap in enumerate(APS):
                apv = ap & valid
                npx = apv.sum()
                truth_ap[:, ri] = tp[:, ap].sum(1)
                old_truth[:, ri] = tp[:, apv].sum(1)
                old_lr[:, ri] = Lb[:, apv].sum(1) - bl * npx
                for mi in range(len(names)):
                    sr_ap[mi, :, ri] = D[mi][:, ap].sum(1)
                    old_sr[mi, :, ri] = W[mi][:, apv].sum(1) - bs[mi] * npx
            rows.append({"window": wi, "mag": mag, "donor": k, "y": y, "x": x,
                         "sig": sc["sig"], "truth_tot": tp.sum((1, 2)), "truth_ap": truth_ap,
                         "sr_ap": sr_ap, "old_lr": old_lr, "old_sr": old_sr, "old_truth": old_truth})
    return wi, rows, time.time() - t0


def save(out: str, rows: list, keep: list, donors: dict, names: list) -> None:
    cols: dict[str, Any] = {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}
    np.savez(out, **cols, radii=RADII, mags=MAGS, models=np.array(names), bands=np.array(ht.BANDS),
             window_ids=np.array([wid_of(f) for f in keep]),
             donor_mag=donors["mag"], donor_r50=donors["r50"], donor_src=donors["src"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="+", help="NAME=path/to/model.onnx")
    ap.add_argument("--windows-dir", default=str(ht.REPO / "data/dr1_persistence_windows"))
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 8))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0,
                    help="inject into only the first N windows (smoke test); donors still come from all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    models = [m.split("=", 1) for m in a.models]
    names = [n for n, _ in models]
    keep = windows(Path(a.windows_dir), a.groups)
    pool_of = keep
    if a.limit:
        keep = keep[:a.limit]
    print(f"{len(pool_of)} donor windows, {len(keep)} injection windows, models {names}, "
          f"{a.workers} workers x {a.threads} threads", flush=True)

    t0 = time.time()
    with Pool(a.workers * a.threads) as pool:
        found = [d for ds in pool.map(donors_of, pool_of, chunksize=1) for d in ds]
    if not found:
        sys.exit("no donors")
    donors = {"tmpl": np.stack([d["tmpl"] for d in found]),
              "mag": np.stack([d["mag"] for d in found]),
              "r50": np.array([d["r50"] for d in found]),
              "src": np.array([d["src"] for d in found])}
    hist = np.histogram(donors["mag"][:, 0], bins=np.arange(17, 24.5, 0.5))[0]
    print(f"{len(found)} donors in {time.time() - t0:.0f} s; VIS mag 17-24 by 0.5: {hist.tolist()}; "
          f"median r50 {np.median(donors['r50']):.2f}\"", flush=True)

    rows = []
    with Pool(a.workers, initializer=_init, initargs=(a.threads, models, a.seed, donors)) as pool:
        for n, (wi, rs, dt) in enumerate(pool.imap_unordered(run_window, list(enumerate(keep))), 1):
            if rs:
                rows.extend(rs)
            print(f"[{n}/{len(keep)}] {wid_of(keep[wi])}: {len(rs or [])} injections in {dt:.0f} s "
                  f"(total {len(rows)}, {time.time() - t0:.0f} s)", flush=True)
            if n % 20 == 0:
                save(a.out, rows, keep, donors, names)
    save(a.out, rows, keep, donors, names)
    print(f"wrote {a.out}: {len(rows)} injections", flush=True)


if __name__ == "__main__":
    main()
