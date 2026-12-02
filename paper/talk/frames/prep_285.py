"""12-02: member_285 super-resolutions for the talk pictures that read saved model-257 outputs (sr285.py), written
beside the old files (nothing overwritten):
  data/euclid_inference/talk/{ring102042919,ngc6505,hudf}/SR_m285.fits  (lens_frames.py, hudf_ladder.py)
  output/lens_dr1_dspl_285/Gold_0{2..5}_*.fits                          (dr1_lens_panels.py; HDU "SR" = 285)
  output/battery/sr_cache_m285/{poster-target_181255,nexus-f200w-0038}.npy  (limits_panels.py)
  paper/talk/data/cat/cat_cubes_m285.npz ("sr" from the cached cat LR)  (f14_cat.py)
"""
import glob
import os
import shutil

import numpy as np
from astropy.io import fits

import sr285

R = sr285.REPO
TALK = os.path.join(R, "data/euclid_inference/talk")
for folder in ("ring102042919", "ngc6505", "hudf"):
    out = os.path.join(TALK, folder, "SR_m285.fits")
    if os.path.exists(out):
        continue
    with fits.open(os.path.join(TALK, folder, "original_stack.fits")) as h:
        lr, hdr = np.moveaxis(h[0].data.astype(np.float32), 0, -1), h[0].header.copy()
    old = fits.getheader(os.path.join(TALK, folder, "SR.fits"))
    old["POLMODEL"] = (sr285.LABEL, "POLISH model")
    fits.writeto(out, np.moveaxis(sr285.sr(lr), -1, 0).astype(np.float32), old, overwrite=True)
    print("wrote", out, flush=True)

src, dst = os.path.join(R, "output/lens_dr1_dspl"), os.path.join(R, "output/lens_dr1_dspl_285")
os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src, "Gold_0[2-5]_J*.fits"))):
    out = os.path.join(dst, os.path.basename(f))
    if os.path.exists(out):
        continue
    with fits.open(f) as h:
        hdus = [x.copy() for x in h]
    lr = np.moveaxis(hdus[0].data, 0, -1).astype(np.float32)
    h1 = hdus[1].header.copy()
    h1["MODEL"], h1["TTA"] = (sr285.LABEL, "POLISH model"), (8, "dihedral TTA, mean of 8")
    fits.HDUList([hdus[0], fits.ImageHDU(np.moveaxis(sr285.sr(lr), -1, 0).astype(np.float32), h1, name="SR")]
                 ).writeto(out, overwrite=True)
    print("wrote", out, flush=True)

cache = os.path.join(R, "output/battery/sr_cache_m285")
os.makedirs(cache, exist_ok=True)
poster = os.path.join(cache, "poster-target_181255.npy")
if not os.path.exists(poster):
    # the whole poster LR (eval.battery real_tile_input), 285 TTA x8, made by output/dr1_runs_1M/wide.py on 12-01
    shutil.copyfile(os.path.join(R, "output/dr1_runs_1M/wide_member_285_3000000.npy"), poster)
    print("wrote", poster)
nexus = os.path.join(cache, "nexus-f200w-0038.npy")
if not os.path.exists(nexus):
    t = fits.getdata(os.path.join(R, "data/jwst_euclid_overlap/nexus_fields/nexus-qdr-ep05-f200w-euclid255/"
                                     "tiles_m285/starfull_combiner_0038.fits"))
    np.save(nexus, np.moveaxis(t, 0, -1).astype(np.float32))
    print("wrote", nexus)

cat = os.path.join(R, "paper/talk/data/cat/cat_cubes_m285.npz")
if not os.path.exists(cat):
    with np.load(os.path.join(R, "paper/talk/data/cat/cat_cubes.npz")) as d:
        lr = np.asarray(d["lr"], np.float32)
    np.savez_compressed(cat, sr=sr285.sr(lr).astype(np.float32))
    print("wrote", cat)
