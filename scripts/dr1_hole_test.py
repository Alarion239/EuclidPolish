"""Multi-tile hole test: does a model lose VIS light beside NISP-only blank
pixels on real DR1 sky, beyond what it loses on the same faint light with no
defect nearby?

    python scripts/dr1_hole_test.py OUT_DIR NAME=MODEL.onnx [NAME=MODEL.onnx ...] \
        [--windows 'data/dr1_persistence_windows/*/*.npz'] [--threads 8]

Input: 640x640 DR1 windows (BGSUB, RMS, FLAG of VIS/Y/J/H and the NISP
exposure coverage), as ``output/persistence_light/scripts/collect.py`` saves
them. ADU/s become electrons with the cutout server's factors
(``10^((SIM_ZEROPOINT_E - MAGZERO)/2.5)``), and each model (an ONNX export,
``scripts/export_onnx.py``) runs on the inner 512x512 of every window, in
the viewer's 256-px blocks with 32 px of real margin.

Sites: connected NISP-only blank components (any of Y/J/H blank, VIS
measured; components grown by 2 px), scored over the region within 6 px of
them when VIS there is 1-3 sigma per pixel and has no blank (as
``output/dr1_artifacts_20261203/scripts/ablate.py`` scores one galaxy).
Score: SR VIS flux over LR VIS flux in the region, and the difference in
units of the LR noise over the region.

Controls: the same region shape moved to up to 5 random places of the same
window with no blank pixel of any band within 8 px, a median VIS level
within 0.4 sigma of the site's, and the same distance (within 30%, or both
beyond 80 px) to the nearest bright source (VIS > 300 sigma or a VIS blank):
near bright sources the model loses VIS light with or without a blank
(filling the blanks there changes nothing), so unmatched controls would
charge that loss to the blank. A site's *excess* is its SR/LR minus the
median of its controls: the part of the loss the defect causes, apart from
the model's general faint-light deficit (which moves from checkpoint to
checkpoint on its own).

Output: OUT_DIR/NAME.json per model (every site with its controls: SR/LR,
difference in sigma, SR and LR flux sums), and a table by NISP exposure count
at the site (1, 2, 3+): the pooled SR/LR (total SR over total LR flux) of the
sites and of their controls, their difference with a 68% bootstrap interval
over windows, and the share of sites and controls with a >5 sigma deficit.
Per-site ratios on 1-3 sigma light are too noisy to compare by median.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services/cutout"))
import cutout_server as cs  # noqa: E402  # pyright: ignore[reportMissingImports] - from services/cutout
import sr_cache  # noqa: E402  # pyright: ignore[reportMissingImports] - from services/cutout

BANDS = ("VIS", "Y", "J", "H")
ZP_KEY = {"VIS": "VIS", "Y": "Y_E", "J": "J_E", "H": "H_E"}
R = 6                  # region: within 6 px of the blank component
INNER = (64, 576)      # the 512x512 the model is scored on (window coordinates)
BLOCK, MARGIN = 256, sr_cache.SR_MARGIN
N_CONTROLS = 5
CONTROL_CLEAR = 8       # no blank pixel of any band this close to a control region
CONTROL_LEVEL_TOL = 0.4 # control median VIS level within this many sigma of the site's
BRIGHT_SIGMA = 300      # a bright source: VIS above this many sigma, or a VIS blank
BRIGHT_FAR = 80         # distances to one beyond this (px) count as "far"
BRIGHT_MATCH = 1.3      # control distance to a bright source within this factor of the site's


def electrons(d) -> np.ndarray:
    meta = json.loads(str(d["meta"]))
    out = []
    for b in BANDS:
        img = np.nan_to_num(d[f"sub_{b}"].astype(np.float64))
        out.append(img * 10.0 ** ((cs.SIM_ZEROPOINT_E[ZP_KEY[b]] - meta["magzero"][b]) / 2.5))
    return np.stack(out).astype(np.float32)


def super_resolve(runner, e: np.ndarray) -> np.ndarray:
    """SR (4, 1024, 1024) of the window's inner 512x512."""
    lo = INNER[0]
    out = np.zeros((4, 2 * (INNER[1] - lo), 2 * (INNER[1] - lo)), np.float32)
    n = (INNER[1] - lo) // BLOCK
    for j in range(n):
        for i in range(n):
            y, x = lo + j * BLOCK - MARGIN, lo + i * BLOCK - MARGIN
            out[:, 2 * j * BLOCK:2 * (j + 1) * BLOCK, 2 * i * BLOCK:2 * (i + 1) * BLOCK] = runner(
                e[:, y:y + BLOCK + 2 * MARGIN, x:x + BLOCK + 2 * MARGIN])
    return out


def sites_of(d, e: np.ndarray, rng: np.random.Generator) -> list:
    """Site and control regions of one window (model-independent)."""
    blank = e == 0
    vis = e[0]
    good = vis[~blank[0]]
    sig = 1.4826 * float(np.median(np.abs(good - np.median(good))))
    nisp_only = blank[1:].any(0) & ~blank[0]
    lab, _ = ndi.label(ndi.binary_dilation(nisp_only, iterations=2))
    far_from_blank = ~ndi.binary_dilation(blank.any(0), iterations=CONTROL_CLEAR)
    # Distance to bright sources (VIS > BRIGHT_SIGMA or a VIS blank inside the
    # footprint): the model loses VIS light near them with or without a blank,
    # so controls must sit as close to one as their site.
    cov = d["rms_VIS"] < 1e10
    bright = (vis > BRIGHT_SIGMA * sig) | (blank[0] & ndi.binary_erosion(cov, iterations=3))
    dist = ndi.distance_transform_edt(~bright) if bright.any() else np.full(vis.shape, 1e9)
    cov = [d[f"cov_{b}"] for b in "YJH"]
    lo, hi = INNER
    out = []
    for kk, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        pad = R + 1
        y0, y1, x0, x1 = sl[0].start - pad, sl[0].stop + pad, sl[1].start - pad, sl[1].stop + pad
        if y0 < lo or x0 < lo or y1 > hi or x1 > hi:
            continue
        comp = lab[y0:y1, x0:x1] == kk
        reg = ndi.binary_dilation(comp, iterations=R)
        if blank[0, y0:y1, x0:x1][reg].any():
            continue
        level = float(np.median(vis[y0:y1, x0:x1][reg])) / sig
        if not 1.0 <= level < 3.0:
            continue
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        d_site = min(float(dist[y0:y1, x0:x1][reg].min()), BRIGHT_FAR)
        ctrls = []
        for _ in range(5000):
            yy = int(rng.integers(lo, hi - reg.shape[0])); xx = int(rng.integers(lo, hi - reg.shape[1]))
            if not far_from_blank[yy:yy + reg.shape[0], xx:xx + reg.shape[1]][reg].all():
                continue
            ctrl_level = float(np.median(vis[yy:yy + reg.shape[0], xx:xx + reg.shape[1]][reg])) / sig
            if abs(ctrl_level - level) > CONTROL_LEVEL_TOL:
                continue
            d_ctrl = min(float(dist[yy:yy + reg.shape[0], xx:xx + reg.shape[1]][reg].min()), BRIGHT_FAR)
            if not d_site / BRIGHT_MATCH <= d_ctrl <= d_site * BRIGHT_MATCH:
                continue
            ctrls.append((yy, xx))
            if len(ctrls) == N_CONTROLS:
                break
        out.append({"y0": y0, "x0": x0, "mask": reg, "level": level, "controls": ctrls,
                    "d_bright": d_site, "n_exp": int(max(c[cy, cx] for c in cov)), "sig": sig,
                    "bands": "".join(b for i, b in enumerate("YJH")
                                     if blank[1 + i, y0:y1, x0:x1][comp].any())})
    return out


def score(e, sr, y0, x0, mask, sig) -> tuple[float, float, float, float]:
    """SR/LR VIS flux of a region, its difference in LR-noise units, and the
    two flux sums."""
    lo = INNER[0]
    h, w = mask.shape
    lr = e[0, y0:y0 + h, x0:x0 + w][mask].sum()
    stamp = sr[0, 2 * (y0 - lo):2 * (y0 - lo + h), 2 * (x0 - lo):2 * (x0 - lo + w)]
    s = stamp.reshape(h, 2, w, 2).sum((1, 3))[mask].sum()
    return float(s / lr), float((s - lr) / (sig * np.sqrt(mask.sum()))), float(s), float(lr)


def _pooled(rs: list) -> tuple[float, float]:
    """Total SR over total LR VIS flux of the sites, and of their controls
    (each site's controls averaged, so every site weighs the same in both)."""
    site = sum(r["site"][2] for r in rs) / sum(r["site"][3] for r in rs)
    ctrl = (sum(np.mean([c[2] for c in r["controls"]]) for r in rs)
            / sum(np.mean([c[3] for c in r["controls"]]) for r in rs))
    return site, float(ctrl)


def summarise(name: str, rows: list) -> str:
    """Per exposure count: pooled SR/LR of sites and controls and their
    difference (the defect's own loss) with a 68% bootstrap interval over
    windows; the share of sites and controls with a >5 sigma deficit."""
    rng = np.random.default_rng(0)
    lines = []
    groups = [("all", lambda r: True), ("1 exp", lambda r: r["n_exp"] == 1),
              ("2 exp", lambda r: r["n_exp"] == 2), ("3+ exp", lambda r: r["n_exp"] >= 3),
              ("far", lambda r: r.get("d_bright", 0) >= BRIGHT_FAR),
              ("near", lambda r: r.get("d_bright", 0) < BRIGHT_FAR)]
    for label, sel in groups:
        rs = [r for r in rows if sel(r) and r["controls"]]
        if len(rs) < 5:
            continue
        site, ctrl = _pooled(rs)
        by_win: dict = {}
        for r in rs:
            by_win.setdefault(r["window"], []).append(r)
        wins = list(by_win)
        boot = []
        for _ in range(1000):
            pick = [r for w in rng.choice(len(wins), len(wins)) for r in by_win[wins[w]]]
            a, b = _pooled(pick)
            boot.append(a - b)
        lo, hi = np.percentile(boot, [16, 84])
        dsite = np.array([r["site"][1] for r in rs])
        dctrl = np.array([c[1] for r in rs for c in r["controls"]])
        lines.append(f"{name:10s} {label:6s} sites {len(rs):4d} in {len(wins):3d} windows"
                     f" | pooled SR/LR site {site:.3f} control {ctrl:.3f}"
                     f" excess {site - ctrl:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                     f" | >5σ deficit site {np.mean(dsite < -5):.2f} control {np.mean(dctrl < -5):.2f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("models", nargs="+", help="NAME=path/to/model.onnx")
    ap.add_argument("--windows", default=str(REPO / "data/dr1_persistence_windows/*/*.npz"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-windows", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(a.windows))
    # sites first: model-independent, the same for every model
    plan = []
    for f in files:
        d = np.load(f)
        e = electrons(d)
        s = sites_of(d, e, np.random.default_rng(zlib.crc32(Path(f).name.encode())))
        if s:
            plan.append((f, s))
        if a.max_windows and len(plan) >= a.max_windows:
            break
    print(f"{len(files)} windows, {len(plan)} with sites, {sum(len(s) for _, s in plan)} sites", flush=True)
    for spec in a.models:
        name, path = spec.split("=", 1)
        runner = sr_cache.OnnxRunner(Path(path), threads=a.threads)
        rows = []
        for f, sites in plan:
            d = np.load(f)
            e = electrons(d)
            sr = super_resolve(runner, e)
            for s in sites:
                rows.append({"window": Path(f).name, "n_exp": s["n_exp"], "level": s["level"],
                             "bands": s["bands"], "d_bright": s["d_bright"],
                             "site": score(e, sr, s["y0"], s["x0"], s["mask"], s["sig"]),
                             "controls": [score(e, sr, yy, xx, s["mask"], s["sig"])
                                          for yy, xx in s["controls"]]})
        json.dump({"model": path, "rows": rows}, open(out / f"{name}.json", "w"))
        print(summarise(name, rows), flush=True)


if __name__ == "__main__":
    main()
