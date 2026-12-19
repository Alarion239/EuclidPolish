"""Build euclid_polish/sky/observation/nisp_artefact_library.npz: real DR1
single-band NISP artefacts (unmasked persistence arcs, cosmic-ray and hot-pixel
remnants) for live training (``nisp_artefacts="real"``).

    build_nisp_artefact_library.py [--windows-dir data/dr1_persistence_windows]

Each artefact is a 4-connected group of pixels flagged by the viewer's own
criterion (nisp_artefacts.single_band_artefacts before growing: above 5 sigma
in one NISP band, every other band below 2 sigma after a 1-px Gaussian). Its
stamp is the group grown by ARTEFACT_GROW px (what the mask removes), values in
units of the window's noise in that band, pixels below 1 sigma set to 0 so the
window's own noise is not pasted twice. Groups within 3 px of the window edge or
touching a blank are skipped. Stamps come from all windows (random, deep and the
single-coverage cov1/cov1b); densities (groups per Mpx) only from the random and
deep windows, which sample ordinary DR1 coverage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import dr1_hole_test as ht  # noqa: E402

from euclid_polish.sky.observation import nisp_artefacts as na  # noqa: E402

GROUPS = ("random", "deep", "cov1", "cov1b")
DENSITY_GROUPS = ("random", "deep")
EDGE = 3


def windows(root: Path) -> list[Path]:
    files = sorted({f for g in GROUPS for f in (root / g).glob("*.npz")})
    seen, keep = [], []
    for f in files:
        meta = json.loads(str(np.load(f)["meta"]))
        key = (meta["tile"], meta["x0"], meta["y0"])
        if any(t == key[0] and abs(x - key[1]) < 640 and abs(y - key[2]) < 640 for t, x, y in seen):
            continue
        seen.append(key)
        keep.append(f)
    return keep


def artefacts_of(e: np.ndarray):
    """Stamps (band, (h, w) float32 sigma units) of one window, and its pixel count."""
    cores, z, good = na.artefact_cores(e)
    if cores is None:
        return [], 0
    n = e.shape[-1]
    out = []
    for b in (1, 2, 3):
        lab, _ = ndi.label(cores[b])
        for lbl, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            y0, y1 = sl[0].start - na.ARTEFACT_GROW, sl[0].stop + na.ARTEFACT_GROW
            x0, x1 = sl[1].start - na.ARTEFACT_GROW, sl[1].stop + na.ARTEFACT_GROW
            if y0 < EDGE or x0 < EDGE or y1 > n - EDGE or x1 > n - EDGE:
                continue
            region = lab[y0:y1, x0:x1] == lbl
            for _ in range(na.ARTEFACT_GROW):
                region = na._grow4(region)
            if not good[b, y0:y1, x0:x1][region].all():
                continue
            v = z[b, y0:y1, x0:x1]
            out.append((b, np.where(region & (v > 1.0), v, 0.0).astype(np.float32)))
    return out, int(good[0].size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows-dir", default=str(REPO / "data/dr1_persistence_windows"))
    ap.add_argument("--out", default=str(na.LIBRARY_PATH))
    a = ap.parse_args()
    files = windows(Path(a.windows_dir))
    bands, shapes, vals, dens = [], [], [], []
    for i, f in enumerate(files):
        found, npx = artefacts_of(ht.electrons(np.load(f)))
        for b, s in found:
            bands.append(b)
            shapes.append(s.shape)
            vals.append(s.ravel())
        if f.parent.name in DENSITY_GROUPS and npx:
            dens.append(len(found) / npx * 1e6)
        if (i + 1) % 25 == 0:
            print(f"[{i + 1}/{len(files)}] {len(bands)} artefacts", flush=True)
    sizes = np.array([np.count_nonzero(v) for v in vals])
    peaks = np.array([v.max() for v in vals])
    offset = np.concatenate([[0], np.cumsum([v.size for v in vals])[:-1]])
    np.savez_compressed(
        a.out, band=np.array(bands, np.int8), shape=np.array(shapes, np.int16),
        offset=offset.astype(np.int64), values=np.concatenate(vals).astype(np.float16),
        density_per_mpx=np.array(dens), input_version=np.array(na.INPUT_VERSION))
    print(f"wrote {a.out}: {len(bands)} artefacts from {len(files)} windows "
          f"(Y/J/H {[bands.count(b) for b in (1, 2, 3)]}); stamp pixels >1 sigma median "
          f"{np.median(sizes):g}, 90% {np.percentile(sizes, 90):g}; peak sigma median "
          f"{np.median(peaks):.1f}, 99% {np.percentile(peaks, 99):.0f}, max {peaks.max():.0f}; "
          f"density per Mpx from {len(dens)} random/deep windows: median {np.median(dens):.0f}, "
          f"10-90% {np.percentile(dens, 10):.0f}-{np.percentile(dens, 90):.0f}")


if __name__ == "__main__":
    main()
