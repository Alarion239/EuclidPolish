"""12-02 (user): the talk's POLISHed pictures from the model the website runs, member_285 @3M (from scratch).
Super-resolves NEXUS tiles' Euclid inputs (data/jwst_euclid_overlap/resolution_cache/<tid>.npz "lr", the same
255 x 255 x 4 cube model 257's tiles/starfull_combiner_NNNN.fits were computed from) with dihedral TTA x8, and writes
tiles_m285/starfull_combiner_NNNN.fits beside the old tiles, with the old file's header (triples_lib reads that
folder when TRIPLES_SR_DIR points at it).

    python nexus_sr_285.py f200w-0253 f200w-0036 ...      # or: --all
"""
import os
import sys

import numpy as np
from astropy.io import fits

REPO = "/Users/alarion239/Desktop/EuclidPolish"
sys.path.insert(0, REPO)
os.chdir(REPO)
from euclid_polish.web.helpers import milestones  # noqa: E402

OVER = os.path.join(REPO, "data/jwst_euclid_overlap")
CACHE = os.path.join(OVER, "resolution_cache")
FIELD = os.path.join(OVER, "nexus_fields/nexus-qdr-ep05-f200w-euclid255")
OUT = os.path.join(FIELD, "tiles_m285")
MEMBER, STEP = "member_285", 3_000_000


def fwd(a, t):
    if t & 4:
        a = np.swapaxes(a, 0, 1)
    return np.rot90(a, t & 3, axes=(0, 1))


def inv(a, t):
    a = np.rot90(a, -(t & 3), axes=(0, 1))
    if t & 4:
        a = np.swapaxes(a, 0, 1)
    return a


def tta8(model, lr):
    acc = None
    for t in range(8):
        sr = np.asarray(model.member_arrays(np.ascontiguousarray(fwd(lr, t), np.float32))[0], np.float64)
        sr = inv(sr, t)
        acc = sr if acc is None else acc + sr
    return (acc / 8).astype(np.float32)


def main():
    tids = sys.argv[1:]
    if tids == ["--all"]:
        tids = sorted(f[:-4] for f in os.listdir(CACHE) if f.startswith("f200w-") and f.endswith(".npz"))
    os.makedirs(OUT, exist_ok=True)
    model = milestones.load(MEMBER, STEP)
    for tid in tids:
        num = tid.split("-")[1]
        out = os.path.join(OUT, f"starfull_combiner_{num}.fits")
        if os.path.exists(out):
            continue
        with np.load(os.path.join(CACHE, f"{tid}.npz")) as d:
            lr = np.asarray(d["lr"], np.float32)
        sr = tta8(model, lr)                                    # (510, 510, 4)
        old = os.path.join(FIELD, "tiles", f"starfull_combiner_{num}.fits")
        hdr = fits.getheader(old) if os.path.exists(old) else fits.Header()
        hdr["POLMODEL"] = (f"{MEMBER}@{STEP}", "POLISH model (TTA x8)")
        fits.writeto(out, np.moveaxis(sr, -1, 0).astype(np.float32), hdr, overwrite=True)
        print(tid, out, flush=True)


if __name__ == "__main__":
    main()
