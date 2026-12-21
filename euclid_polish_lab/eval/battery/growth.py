"""Test 9 — curves of growth of real galaxies: where the SR puts the input's light.

For every MER galaxy of the NEXUS tiles (:func:`~euclid_polish_lab.eval.mer_photometry.galaxies`:
VIS-detected, ``point_like_prob`` < 0.1, S/N ≥ 10) the cumulative flux F(<r)
inside circular apertures on the MER position, r = 0.05″ … 3″, in all four
bands, on the input and on each model's SR. Both are measured on the SR grid
(the input spread flux-conservingly, each LR pixel → 2×2 of ¼ its value), so
input and SR see the very same apertures and the very same mask: the pixels
inside another MER source's Kron ellipse that belong to it (smallest
elliptical r / r_Kron, r_Kron = KRON_RADIUS / 2.5) and the NISP padding
holes. A galaxy with more than :data:`MAX_MASKED` of its 3″ disc masked is
dropped; a galaxy on two tiles is measured once.

The table is the median per galaxy of F_SR(<r) / F_input(<r) per VIS magnitude
range: > 1 at small r is light moved inwards (the deconvolution), < 1 at 3″ is
light lost. The SR's blank-sky level differs from the input's, which over a 3″
disc outweighs a faint galaxy, so a sky-matched ratio also subtracts the tile's
mean SR − input on blank sky (> 4 r_Kron from every MER source) from each SR
pixel. Blank sky still holds undetected faint galaxies, so the truth sits
between the raw and the sky-matched ratio.

To separate light moved by the resolution from light lost, each SR is also
put through the forward model's noiseless image formation (:func:`forward`):
convolved with the training ePSF of the cluster nearest the tile (the FASRC
``$DATA_DIR/euclid_psf`` files, pulled to :data:`EPSF_DIR`), sum-rebinned to
the input grid and measured the same way. Where it follows the input, the SR
differs from the input only by resolution; what it misses is lost. The SR's
own 0.066″ target PSF stays in, so this is a hair wider than the real image
formation.

The synthetic twin does the same on the score's test fields, whose truth is
known: the isolated sources of the synthetic flux test, the other segments
masked, binned by truth VIS magnitude, through the field-averaged ePSF (each
scene drew one cluster). There SR ⊛ ePSF / input says whether the real-sky
deficit is the model's or the sky's, SR / truth checks it directly, and
truth ⊛ ePSF / input is the method's own bias.

The geometry (rings, masks, input curves) is measured once (no model); each
model adds its SR curves and blank-sky offsets.
"""
from __future__ import annotations

import os

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation
from scipy.signal import fftconvolve

from euclid_polish.config import Config
from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator
from euclid_polish.training.inference import scaled_wcs_header
from euclid_polish_lab.eval import mer_photometry as mer
from euclid_polish_lab.eval.battery.common import (
    MER_CATALOGUE,
    SHORT,
    Battery,
    ModelInfo,
    catalogue_column,
    field_key,
    field_truth,
    nexus_key,
    nexus_lr,
)
from euclid_polish_lab.eval.battery.flux import (
    boot_median,
    paired_median,
    segment,
    synthetic_sources,
    truth_mag,
)
from euclid_polish_lab.eval.jwst_tiles import nexus_entries
from euclid_polish_lab.eval.real_tiles import listing

SR_PIXEL_ARCSEC = 0.05
R_MAX = 60                                              # SR px: apertures out to 3″
RADII = np.arange(1, R_MAX + 1) * SR_PIXEL_ARCSEC       # aperture radii (″)
#: Drop a galaxy with more of its 3″ disc masked than this.
MAX_MASKED = 0.2
#: A pixel belongs to a source inside this r / r_Kron (its Kron ellipse).
OWNED = 2.5
#: Blank sky: farther than this r / r_Kron from every source.
BLANK = 4.0
MIN_BLANK_PX = 1000
MAG_RANGES = ((0.0, 22.0), (22.0, 23.0), (23.0, 24.0), (24.0, 99.0))
QUOTED_RADII = (0.5, 1.0, 3.0)
#: The Kron aperture in r_Kron (MER's KRON_RADIUS).
KRON_APERTURE = 2.5
#: Synthetic sources: other segments grown by this many SR px are masked.
SYN_GROW = 4
#: The training ePSFs (FASRC ``$DATA_DIR/euclid_psf``; the local
#: ``data/euclid_psf`` is an older VIS-only extraction).
EPSF_DIR = os.path.join(Config.DATA_DIR, "euclid_psf_training")


def range_name(lo: float, hi: float) -> str:
    return f"<{hi:g}" if lo <= 0 else (f">{lo:g}" if hi >= 99 else f"{lo:g}-{hi:g}")


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #

def ownership(x, y, kron, ell, pa, shape) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: the source with the smallest elliptical r / r_Kron (``-1``
    for none within reach) and that value. ``kron`` in pixels of this grid."""
    h, w = shape
    owner = np.full(shape, -1, np.int32)
    best = np.full(shape, np.inf, np.float32)
    reach = BLANK * kron / np.maximum(1 - np.nan_to_num(ell), 0.05) + 2
    yy, xx = np.mgrid[0:h, 0:w]
    for i in np.flatnonzero((x > -reach) & (x < w + reach) & (y > -reach) & (y < h + reach)):
        r = int(np.ceil(reach[i]))
        x0, x1 = max(0, int(x[i]) - r), min(w, int(x[i]) + r + 2)
        y0, y1 = max(0, int(y[i]) - r), min(h, int(y[i]) + r + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = xx[y0:y1, x0:x1] - x[i], yy[y0:y1, x0:x1] - y[i]
        e = ell[i] if np.isfinite(ell[i]) else 0.0
        th = np.deg2rad((pa[i] if np.isfinite(pa[i]) else 0.0) + 90)
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        rn = np.sqrt(u ** 2 + (v / max(1 - e, 0.05)) ** 2) / kron[i]
        better = rn < best[y0:y1, x0:x1]
        best[y0:y1, x0:x1][better] = rn[better]
        owner[y0:y1, x0:x1][better] = i
    return owner, best


def ring_map(bad: np.ndarray, x: float, y: float) -> tuple[np.ndarray, float]:
    """The ``(2 R_MAX + 1)²`` ring map centered on the pixel nearest ``(x, y)``
    of a stamp with masked pixels ``bad``: ring k (1 … R_MAX) holds the pixels
    with k − 1 < r ≤ k (r from the exact center, SR px; the central pixel is
    ring 1), masked or farther pixels ``R_MAX + 1``. Also the masked share of
    the disc."""
    cx, cy = int(round(x)), int(round(y))
    yy, xx = np.mgrid[-R_MAX:R_MAX + 1, -R_MAX:R_MAX + 1]
    r = np.hypot(xx + cx - x, yy + cy - y)
    ring = np.maximum(np.ceil(r), 1).astype(np.int64)
    ring[bad | (ring > R_MAX)] = R_MAX + 1
    return ring.astype(np.uint8), float(bad[r < R_MAX].mean())


def rings(owner, best, hole, index: int, x: float, y: float) -> tuple[np.ndarray, float]:
    """:func:`ring_map` of source ``index``, masking the holes and the pixels
    inside another source's Kron ellipse that belong to it."""
    sl = centre(x, y)
    return ring_map(hole[sl] | ((owner[sl] != index) & (owner[sl] >= 0) & (best[sl] < OWNED)), x, y)


def syn_rings(labels: np.ndarray, x: float, y: float) -> tuple[np.ndarray, float]:
    """:func:`ring_map` of the synthetic source at ``(x, y)`` (SR px), masking
    the other segments of ``labels`` (SR grid) grown by :data:`SYN_GROW`."""
    sl = centre(x, y)
    stamp = labels[sl]
    c = R_MAX
    near = stamp[c - SYN_GROW:c + SYN_GROW + 1, c - SYN_GROW:c + SYN_GROW + 1]
    own = stamp[c, c] if stamp[c, c] else (np.bincount(near[near > 0]).argmax() if (near > 0).any() else 0)
    return ring_map(binary_dilation((stamp > 0) & (stamp != own), iterations=SYN_GROW), x, y)


def cumulative(ring: np.ndarray, image: np.ndarray) -> np.ndarray:
    """F(<r) for r = 1 … R_MAX SR px of ``image`` ``(n, n, C)`` (or the
    unmasked pixel count for a 2-D image of ones)."""
    flat = ring.ravel()
    planes = image.reshape(flat.size, -1)
    sums = np.stack([np.bincount(flat, weights=planes[:, c], minlength=R_MAX + 2)
                     for c in range(planes.shape[1])], -1)
    return np.cumsum(sums[1:R_MAX + 1], axis=0)


def centre(x: float, y: float) -> tuple[slice, slice]:
    cx, cy = int(round(x)), int(round(y))
    return slice(cy - R_MAX, cy + R_MAX + 1), slice(cx - R_MAX, cx + R_MAX + 1)


def spread(lr: np.ndarray) -> np.ndarray:
    """The input on the SR grid, flux-conserving."""
    return np.repeat(np.repeat(lr, 2, 0), 2, 1) / 4.0


def epsf_paths(psf_dir: str = EPSF_DIR) -> list[str] | None:
    """The four bands' ePSF files, or ``None`` when one is missing."""
    paths = [os.path.join(psf_dir, band.psf_fits_filename) for band in Config.BANDS]
    return paths if all(os.path.isfile(p) for p in paths) else None


def nearest_cluster(centroids: np.ndarray, ra: float, dec: float) -> int:
    """Index of the ePSF cluster (``(K, 2)`` RA/Dec, deg) nearest ``(ra, dec)``."""
    r1, d1 = np.radians(ra), np.radians(dec)
    r2, d2 = np.radians(centroids[:, 0]), np.radians(centroids[:, 1])
    cos = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return int(np.argmax(cos))


def forward(sr: np.ndarray, kernels: list[np.ndarray]) -> np.ndarray:
    """An SR ``(h, w, 4)`` through the noiseless image formation: each band
    convolved with its kernel (unit sum, SR grid), sum-rebinned 2× and spread
    back onto the SR grid like the input."""
    return np.stack([spread(ObservationSimulator.sum_rebin(fftconvolve(sr[..., b], k, mode="same"), 2))
                     for b, k in enumerate(kernels)], -1)


def geometry(bt: Battery) -> dict[str, np.ndarray]:
    """Per galaxy: tile, object id, SR-grid center, VIS magnitude, r_Kron (″),
    masked share, ring map, unmasked area and the input's curves; per tile its
    blank-sky mask (packed bits)."""
    def compute():
        cat = mer.fetch_catalogue(MER_CATALOGUE)
        object_id = np.asarray(cat["object_id"])
        is_galaxy = np.isin(object_id, np.asarray(mer.galaxies(cat)["object_id"]))
        ra, dec = catalogue_column(cat, "right_ascension"), catalogue_column(cat, "declination")
        kron_lr = catalogue_column(cat, "kron_radius")
        kron = np.clip(np.where(kron_lr > 0, kron_lr, 3.75) / 2.5, 1.0, 25.0) * 2.0   # SR px
        ell, pa = catalogue_column(cat, "ellipticity"), catalogue_column(cat, "position_angle")
        mag = np.asarray(uJy_to_ab_mag(catalogue_column(cat, "flux_detection_total")))
        out = {k: [] for k in ("tile", "object_id", "x", "y", "mag", "kron_arcsec", "masked", "rings",
                               "area", "lr")}
        blank_tiles, blank = [], []
        seen: set = set()
        for entry in nexus_entries(bt.limits.tiles):
            lr = nexus_lr(entry)
            lr = spread(np.where(np.isfinite(lr), lr, 0.0).astype(np.float64))
            hole = (lr == 0).any(-1)
            sr_wcs = WCS(scaled_wcs_header(listing.required_lr_header(entry), 2)).celestial
            x, y = sr_wcs.world_to_pixel_values(ra, dec)
            owner, best = ownership(x, y, kron, ell, pa, hole.shape)
            free = (best > BLANK) & ~hole
            blank_tiles.append(entry.id)
            blank.append(np.packbits(free.ravel()))
            h, w = hole.shape
            inside = is_galaxy & (x >= R_MAX) & (x < w - R_MAX - 1) & (y >= R_MAX) & (y < h - R_MAX - 1)
            for i in np.flatnonzero(inside):
                if object_id[i] in seen:
                    continue
                ring, masked = rings(owner, best, hole, int(i), x[i], y[i])
                if masked > MAX_MASKED:
                    continue
                seen.add(object_id[i])
                out["tile"].append(entry.id)
                out["object_id"].append(object_id[i])
                out["x"].append(x[i])
                out["y"].append(y[i])
                out["mag"].append(mag[i])
                out["kron_arcsec"].append(kron[i] * SR_PIXEL_ARCSEC)
                out["masked"].append(masked)
                out["rings"].append(ring)
                out["area"].append(cumulative(ring, np.ones(ring.shape + (1,)))[:, 0])
                out["lr"].append(cumulative(ring, lr[centre(x[i], y[i])]))
        arrays = {k: np.asarray(v) for k, v in out.items()}
        arrays["blank_tiles"] = np.asarray(blank_tiles)
        arrays["blank"] = np.asarray(blank)
        return {"n_galaxies": len(out["tile"]), "n_tiles": len(set(out["tile"]))}, arrays

    bt.stage(None, "growth_geometry", compute)
    return bt.store.arrays(None, "growth_geometry")


def _measure(bt: Battery, info: ModelInfo, geo: dict, transform, sky: bool) -> dict[str, np.ndarray]:
    """The curves of ``transform(SR, tile id)`` for every galaxy of
    :func:`geometry` and, with ``sky``, its tiles' blank-sky SR − input
    (e⁻ per SR px)."""
    entries = {e.id: e for e in nexus_entries(bt.limits.tiles)}
    blank = dict(zip(geo["blank_tiles"].tolist(), geo["blank"], strict=True))
    cog = np.full(geo["lr"].shape, np.nan)
    offsets = np.full((len(geo["tile"]), cog.shape[-1]), np.nan)
    tiles = geo["tile"]
    for tid in dict.fromkeys(tiles.tolist()):
        raw = nexus_lr(entries[tid])
        sr = transform(np.nan_to_num(np.asarray(bt.cache.get(info, nexus_key(tid), raw), np.float64)), tid)
        sel = np.flatnonzero(tiles == tid)
        if sky:
            lr = spread(np.where(np.isfinite(raw), raw, 0.0).astype(np.float64))
            free = np.unpackbits(blank[tid])[:sr.shape[0] * sr.shape[1]].reshape(sr.shape[:2]).astype(bool)
            if free.sum() >= MIN_BLANK_PX:
                offsets[sel] = (sr[free] - lr[free]).mean(0)
        for i in sel:
            cog[i] = cumulative(geo["rings"][i], sr[centre(geo["x"][i], geo["y"][i])])
    return {"cog": cog, **({"sky": offsets} if sky else {})}


def run(bt: Battery, info: ModelInfo) -> dict:
    """The model's SR curves of every galaxy of :func:`geometry` and its
    tiles' blank-sky SR − input (e⁻ per SR px)."""
    geo = geometry(bt)
    return bt.stage(info, "growth", lambda: ({"n_galaxies": len(geo["tile"])},
                                            _measure(bt, info, geo, lambda sr, _: sr, True)))


def tile_clusters(bt: Battery, centroids: np.ndarray) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """Per NEXUS tile, the ePSF cluster nearest its center and the input's
    per-band padding holes on the SR grid."""
    clusters, holes = {}, {}
    for entry in nexus_entries(bt.limits.tiles):
        lr = nexus_lr(entry)
        h, w = lr.shape[:2]
        ra, dec = WCS(listing.lr_header(entry)).celestial.pixel_to_world_values((w - 1) / 2, (h - 1) / 2)
        clusters[entry.id] = nearest_cluster(centroids, float(ra), float(dec))
        holes[entry.id] = spread(np.where(np.isfinite(lr), lr, 0.0)) == 0
    return clusters, holes


def run_epsf(bt: Battery, info: ModelInfo) -> dict:
    """The curves of the model's SR through the training ePSF of each tile's
    nearest cluster (:func:`forward`); skipped without :data:`EPSF_DIR`."""
    paths = epsf_paths()
    if paths is None:
        bt.log(f"  growth_epsf · {info.name}: skipped, no training ePSFs in {EPSF_DIR}")
        return {}

    def compute():
        geo = geometry(bt)
        sets = [PSFSet.from_fits(p) for p in paths]
        clusters, holes = tile_clusters(bt, np.asarray(sets[0].centroids))
        kernels = {k: [s.psfs[k].background_cleaned().resampled_to(SR_PIXEL_ARCSEC).data.astype(np.float64)
                       for s in sets] for k in set(clusters.values())}
        payload = {"n_galaxies": len(geo["tile"]), "epsf_dir": EPSF_DIR,
                   "clusters": {str(k): {"n_tiles": sum(v == k for v in clusters.values()),
                                         "fwhm_arcsec": [s.psfs[k].fwhm_arcsec for s in sets]}
                                for k in kernels}}
        def seen(sr, tid):
            # the input is empty in the holes, so the SR there must not shine into the apertures
            return forward(np.where(holes[tid], 0.0, sr), kernels[clusters[tid]])

        return payload, _measure(bt, info, geo, seen, False)

    return bt.stage(info, "growth_epsf", compute)


# --------------------------------------------------------------------------- #
# the synthetic twin
# --------------------------------------------------------------------------- #

def syn_kernels(paths: list[str]) -> list[np.ndarray]:
    """Per band, the field-averaged training ePSF (each synthetic scene draws
    one cluster, so no one cluster is the field's)."""
    means = [PSFSet.from_fits(p).mean().background_cleaned().resampled_to(SR_PIXEL_ARCSEC) for p in paths]
    return [m.data.astype(np.float64) for m in means]


def _syn_field(lr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(input on the SR grid, segment labels on the SR grid, blank sky)`` of
    a synthetic field's LR."""
    lr = np.nan_to_num(np.asarray(lr, np.float64))
    seg = segment(lr[..., 0])[0]
    labels = np.zeros(lr.shape[:2], np.int64) if seg is None else seg.data
    labels = np.repeat(np.repeat(labels, 2, 0), 2, 1)
    return spread(lr), labels, ~binary_dilation(labels > 0, iterations=SYN_GROW)


def syn_geometry(bt: Battery) -> dict[str, np.ndarray] | None:
    """The synthetic twin of :func:`geometry` on the score's test fields: per
    isolated source of :func:`~.flux.synthetic_sources` its field, SR-grid
    center, truth VIS magnitude, ring map (other segments masked), unmasked
    area and the curves of the input, the truth (target PSF) and the truth
    through the field-averaged ePSF; ``None`` without :data:`EPSF_DIR`."""
    paths = epsf_paths()
    if paths is None:
        return None

    def compute():
        src = synthetic_sources(bt)
        kernels = syn_kernels(paths)
        fwhm = bt.records.target_fwhm
        mags = truth_mag(src["truth_big"])
        out = {k: [] for k in ("field", "x", "y", "mag", "rings", "area", "lr", "truth", "truth_epsf")}
        for index, lr, target in bt.records.fields(bt.limits.fields):
            sel = np.flatnonzero(src["field"] == index)
            if not sel.size:
                continue
            inp, labels, _free = _syn_field(lr)
            truth = np.asarray(field_truth(target, fwhm), np.float64)
            seen = forward(truth, kernels)
            h, w = labels.shape
            for i in sel:
                x, y = 2 * src["x"][i] + 0.5, 2 * src["y"][i] + 0.5
                if not (R_MAX <= round(x) < w - R_MAX - 1 and R_MAX <= round(y) < h - R_MAX - 1):
                    continue
                ring, masked = syn_rings(labels, x, y)
                if masked > MAX_MASKED:
                    continue
                sl = centre(x, y)
                for k, v in (("field", index), ("x", x), ("y", y), ("mag", mags[i]), ("rings", ring)):
                    out[k].append(v)
                out["area"].append(cumulative(ring, np.ones(ring.shape + (1,)))[:, 0])
                out["lr"].append(cumulative(ring, inp[sl]))
                out["truth"].append(cumulative(ring, truth[sl]))
                out["truth_epsf"].append(cumulative(ring, seen[sl]))
        arrays = {k: np.asarray(v) for k, v in out.items()}
        return {"n_sources": len(out["field"]), "n_fields": len(set(out["field"]))}, arrays

    bt.stage(None, "growth_syn_geometry", compute)
    return bt.store.arrays(None, "growth_syn_geometry")


def run_syn(bt: Battery, info: ModelInfo) -> dict:
    """The model's SR curves of every source of :func:`syn_geometry`, raw and
    through the field-averaged ePSF, and each field's blank-sky SR − truth;
    skipped without :data:`EPSF_DIR`."""
    paths, geo = epsf_paths(), syn_geometry(bt)
    if paths is None or geo is None:
        bt.log(f"  growth_syn · {info.name}: skipped, no training ePSFs in {EPSF_DIR}")
        return {}

    def compute():
        kernels = syn_kernels(paths)
        fwhm = bt.records.target_fwhm
        cog = np.full(geo["lr"].shape, np.nan)
        seen_cog = np.full(geo["lr"].shape, np.nan)
        sky = np.full((len(geo["field"]), *cog.shape[-1:]), np.nan)
        for index, lr, target in bt.records.fields(bt.limits.fields):
            sel = np.flatnonzero(geo["field"] == index)
            if not sel.size:
                continue
            sr = np.nan_to_num(np.asarray(bt.cache.get(info, field_key(index), lr), np.float64))
            seen = forward(sr, kernels)
            free = _syn_field(lr)[2]
            sky[sel] = (sr - np.asarray(field_truth(target, fwhm), np.float64))[free].mean(0)
            for i in sel:
                sl = centre(geo["x"][i], geo["y"][i])
                cog[i] = cumulative(geo["rings"][i], sr[sl])
                seen_cog[i] = cumulative(geo["rings"][i], seen[sl])
        return {"n_sources": len(geo["field"])}, {"cog": cog, "epsf": seen_cog, "sky": sky}

    return bt.stage(info, "growth_syn", compute)


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #

def ratios(geo: dict, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per galaxy, radius and band: F_SR(<r) / F_input(<r), raw and sky-matched
    (NaN where the input's F(<r) is not positive)."""
    lr = np.where(geo["lr"] > 0, geo["lr"], np.nan)
    matched = model["cog"] - np.nan_to_num(model["sky"])[:, None, :] * geo["area"][:, :, None]
    return model["cog"] / lr, matched / lr


def half_light(curve: np.ndarray) -> np.ndarray:
    """r50 (″) of each ``(N, R)`` curve, against its own F(<3″)."""
    out = np.full(len(curve), np.nan)
    for i, c in enumerate(curve):
        if not np.isfinite(c).all() or c[-1] <= 0:
            continue
        c = c / c[-1]
        k = int(np.argmax(c >= 0.5))
        out[i] = RADII[0] if k == 0 else np.interp(0.5, [c[k - 1], c[k]], [RADII[k - 1], RADII[k]])
    return out


def at_kron(ratio: np.ndarray, kron_arcsec: np.ndarray) -> np.ndarray:
    """``ratio`` ``(N, R)`` at the Kron aperture, NaN beyond 3″."""
    r = KRON_APERTURE * kron_arcsec
    out = np.array([np.interp(ri, RADII, row) for ri, row in zip(r, ratio, strict=True)])
    out[r > RADII[-1]] = np.nan
    return out


def _index(radius: float) -> int:
    return int(np.argmin(np.abs(RADII - radius)))


def _selections(mag: np.ndarray) -> dict[str, np.ndarray]:
    return {"all": np.ones(len(mag), bool),
            **{range_name(a, b): (mag >= a) & (mag < b) for a, b in MAG_RANGES}}


def _ratio_cells(ratio: np.ndarray, selections: dict[str, np.ndarray]) -> dict:
    """``band → range → r<radius> →`` bootstrap median of ``ratio`` ``(N, R, C)``."""
    return {band: {name: {f"r{r:g}": boot_median(ratio[sel, _index(r), b]) for r in QUOTED_RADII}
                   for name, sel in selections.items()}
            for b, band in enumerate(SHORT)}


def syn_summary(bt: Battery, infos: list[ModelInfo], geo: dict) -> dict:
    """The synthetic twin per truth VIS magnitude range: SR ⊛ ePSF / input
    (the real-sky ePSF ratio), SR / truth, the fields' blank-sky SR − truth,
    and (no model) truth ⊛ ePSF / input, the method's own bias."""
    selections = _selections(geo["mag"])
    lr = np.where(geo["lr"] > 0, geo["lr"], np.nan)
    truth = np.where(geo["truth"] > 0, geo["truth"], np.nan)
    out: dict = {"n_sources": int(len(geo["mag"])), "n_fields": int(len(set(geo["field"].tolist()))),
                 "reference": _ratio_cells(geo["truth_epsf"] / lr, selections), "models": {}}
    for info in infos:
        if bt.store.read(info, "growth_syn"):
            model = bt.store.arrays(info, "growth_syn")
            out["models"][info.spec] = {"sky": [float(v) for v in np.nanmean(model["sky"], 0)],
                                        "epsf": _ratio_cells(model["epsf"] / lr, selections),
                                        "truth": _ratio_cells(model["cog"] / truth, selections)}
    return out


def summary(bt: Battery, infos: list[ModelInfo]) -> dict:
    geo = geometry(bt)
    mag = geo["mag"]
    selections = _selections(mag)
    out: dict = {"n_galaxies": int(len(mag)), "n_tiles": int(len(set(geo["tile"].tolist()))),
                 "ranges": list(selections), "radii": list(QUOTED_RADII), "models": {}, "vs_baseline": {}}
    r50_lr = [half_light(geo["lr"][:, :, b]) for b in range(len(SHORT))]
    raw3 = {}
    for info in infos:
        if not bt.store.read(info, "growth"):
            continue
        model = bt.store.arrays(info, "growth")
        raw, matched = ratios(geo, model)
        cell: dict = {"sky": [float(v) for v in np.nanmean(model["sky"], 0)], "bands": {}}
        for b, band in enumerate(SHORT):
            r50 = half_light(model["cog"][:, :, b] - np.nan_to_num(model["sky"][:, b])[:, None]
                             * geo["area"]) / r50_lr[b]
            kron = at_kron(raw[:, :, b], geo["kron_arcsec"])
            cell["bands"][band] = {name: {**{f"r{r:g}": boot_median(raw[sel, _index(r), b])
                                             for r in QUOTED_RADII},
                                          "r3_sky": boot_median(matched[sel, _index(3.0), b]),
                                          "kron": boot_median(kron[sel]),
                                          "r50": boot_median(r50[sel])}
                                   for name, sel in selections.items()}
        if bt.store.read(info, "growth_epsf"):
            psf = bt.store.arrays(info, "growth_epsf")["cog"]
            seen = psf / np.where(geo["lr"] > 0, geo["lr"], np.nan)
            for b, band in enumerate(SHORT):
                # sky-matched like the SR's r50 (a unit-sum kernel keeps the blank-sky level)
                r50 = half_light(psf[:, :, b] - np.nan_to_num(model["sky"][:, b])[:, None]
                                 * geo["area"]) / r50_lr[b]
                for name, sel in selections.items():
                    cell["bands"][band][name].update(
                        {f"epsf_r{r:g}": boot_median(seen[sel, _index(r), b]) for r in QUOTED_RADII})
                    cell["bands"][band][name]["epsf_r50"] = boot_median(r50[sel])
        out["models"][info.spec] = cell
        raw3[info.spec] = raw[:, _index(3.0), :]
    if infos and infos[0].spec in raw3:
        base = raw3[infos[0].spec]
        for info in infos[1:]:
            if info.spec in raw3:
                d = raw3[info.spec] - base
                out["vs_baseline"][info.spec] = {
                    band: {name: paired_median(d[sel, b]) for name, sel in selections.items()}
                    for b, band in enumerate(SHORT)}
    if any(bt.store.read(i, "growth_syn") for i in infos):
        syn = syn_geometry(bt)
        if syn is not None:
            out["synthetic"] = syn_summary(bt, infos, syn)
    return out


def median_curves(bt: Battery, infos: list[ModelInfo], sel: np.ndarray | None = None, band: int = 0) -> dict:
    """Median curves of one band (VIS by default) for the figure: per model
    raw, sky-matched and ePSF-forward SR/input, and
    F(<r) / F_input(<3″) of the input and each model."""
    geo = geometry(bt)
    sel = np.ones(len(geo["mag"]), bool) if sel is None else sel
    norm = np.where(geo["lr"][sel, -1:, band] > 0, geo["lr"][sel, -1:, band], np.nan)
    out = {"input": np.nanmedian(geo["lr"][sel, :, band] / norm, 0), "models": {}}
    for info in infos:
        if not bt.store.read(info, "growth"):
            continue
        model = bt.store.arrays(info, "growth")
        raw, matched = ratios(geo, model)
        cell = {"raw": np.nanmedian(raw[sel, :, band], 0), "sky": np.nanmedian(matched[sel, :, band], 0),
                "norm": np.nanmedian(model["cog"][sel, :, band] / norm, 0)}
        if bt.store.read(info, "growth_epsf"):
            psf = bt.store.arrays(info, "growth_epsf")["cog"][sel, :, band]
            lr = geo["lr"][sel, :, band]
            cell["epsf"] = np.nanmedian(psf / np.where(lr > 0, lr, np.nan), 0)
            cell["epsf_norm"] = np.nanmedian(psf / norm, 0)
        out["models"][info.spec] = cell
    return out


def syn_median_curves(bt: Battery, infos: list[ModelInfo], band: int = 0) -> dict:
    """Median synthetic curves of one band for the figure: truth ⊛ ePSF / input
    and per model SR / truth and SR ⊛ ePSF / input."""
    if not any(bt.store.read(i, "growth_syn") for i in infos):
        return {"reference": None, "models": {}}
    geo = syn_geometry(bt)
    if geo is None:
        return {"reference": None, "models": {}}
    lr = np.where(geo["lr"][:, :, band] > 0, geo["lr"][:, :, band], np.nan)
    truth = np.where(geo["truth"][:, :, band] > 0, geo["truth"][:, :, band], np.nan)
    out = {"reference": np.nanmedian(geo["truth_epsf"][:, :, band] / lr, 0), "models": {}}
    for info in infos:
        if bt.store.read(info, "growth_syn"):
            model = bt.store.arrays(info, "growth_syn")
            out["models"][info.spec] = {"truth": np.nanmedian(model["cog"][:, :, band] / truth, 0),
                                        "epsf": np.nanmedian(model["epsf"][:, :, band] / lr, 0)}
    return out
