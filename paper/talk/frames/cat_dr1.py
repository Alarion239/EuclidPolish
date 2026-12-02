"""12-02: the cat through member_285's OWN training forward model (not the 11-18 simulator defaults).

f14_cat.py made the cat's Euclid view on 11-18 with ``ObservationSimulatorConfig()`` defaults: one fixed PSF set,
no PSF warp, the always-on rectangular saturation blackout, a fixed noise texture, and no blank pixels. 285
was trained with the live forward model of ``training/forward_onthefly.py``:
  - the pre-rotated ePSF pools, bagged to 64 clusters by its seed;
  - elastic PSF warps with p 1;
  - saturation p 0.5;
  - randomised noise texture;
  - DR1-rate blank pixels;
  - Q1-v6 noise levels.
Its target is the sky blurred to 0.066″. Here the same ``OnTheFlyForward`` (285's origin.json values) makes the
LR. The truth shown is that target (the model's job), not the unblurred photo.

Same photo truth as f14_cat.py (``cat_cubes.npz`` "truth"), no injected stars and no galaxy blur/flux scale (those
are training augmentations of the truth, not of the observation). Writes data/cat/cat_cubes_dr1.npz
(truth = target, lr, sr = 285 TTA x8). ``--scale s`` multiplies the truth by s first (regime test; file gets _s).
"""
import json
import os
import sys

REPO = "/Users/alarion239/Desktop/EuclidPolish"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "paper_figures/generation_collages"))
os.chdir(REPO)

import numpy as np  # noqa: E402

import sr285  # noqa: E402
from euclid_polish.config import Config  # noqa: E402
from euclid_polish.image.core import Image  # noqa: E402
from euclid_polish.training.forward_onthefly import OnTheFlyForward, member_psf_sets  # noqa: E402
from euclid_polish.training.target_blur import blur_target_array  # noqa: E402
from euclid_polish.visualization import color  # noqa: E402
from build import BALANCE, BANDS  # noqa: E402

# J on a smooth spectrum (12-02, user: "colours on the cat are a little wrong"). The photo gave Y and J the same
# green, so the fur stepped from J (green) to H (red), +0.3 dex where galaxies have ~0.05. 285 knows only smooth
# galaxy spectra and lifted J 25% in the fur (an olive cast). Now J sits a fraction W_J of the way from Y to H in
# log calibrated flux, as in real galaxies (NGC 6505 0.70, HUDF 0.55, ring lens 0.57). The display reads green
# from Y alone, so the truth still shows the photo's colours.
W_J = 0.6

scale = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 1.0
ORIGIN = os.path.join(REPO, "data/euclid_inference/milestones/member_285/ensembles/step_003000000/member_285/origin.json")
o = json.load(open(ORIGIN))
CAT = os.path.join(REPO, "paper/talk/data/cat")
with np.load(os.path.join(CAT, "cat_cubes.npz")) as d:
    truth = np.asarray(d["truth"], np.float64) * scale
cal = color.calibrate(np.ones((1, 1, 4)), band_names=BANDS, reference="solar")[0, 0] / np.asarray(BALANCE)
c = np.maximum(truth * cal, 0.0)                                  # calibrated: Y = J = photo green, H = red
truth[..., 2] = c[..., 1] ** (1 - W_J) * c[..., 3] ** W_J / cal[2]
truth = truth.astype(np.float32)

psf_sets, note = member_psf_sets(seed=o["seed"], psf_subset=o["psf_subset"])
print("PSF:", note, flush=True)
fwd = OnTheFlyForward(
    psf_sets, seed=3, crops_per_field=1, hr_crop_size=256, inject_stars=False,
    psf_warp_prob=o["psf_warp_prob"], psf_warp_alpha_max=o["psf_warp_alpha_max"],
    psf_warp_sigma=o["psf_warp_sigma"], saturation_mask_prob=o["saturation_mask_prob"],
    target_fwhm_arcsec=o["target_psf_fwhm_arcsec"], noise_texture_jitter=o["noise_texture_jitter"],
    galaxy_blur_prob=0.0, galaxy_flux_scale_prob=0.0, blank_pixels=o["blank_pixels"])
assert Config.NOISE_MODEL == o["noise_model"], (Config.NOISE_MODEL, o["noise_model"])
rng = np.random.default_rng(3)
lr_img, hr_out = fwd._sim.process(Image(truth, Config.DEFAULT_PIXEL_SCALE, Config.LR_INPUT_BAND_NAMES, True),
                                  rng, star_hr_4ch=np.zeros_like(truth))
lr = np.asarray(lr_img.data, np.float32)
target = blur_target_array(np.asarray(hr_out.data, np.float32), o["target_psf_fwhm_arcsec"],
                           pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE)
print("LR", lr.shape, "blank share per band", np.round((lr == 0).mean((0, 1)), 4), flush=True)
sr = sr285.sr(lr)
n = min(sr.shape[0], target.shape[0])
for b, name in enumerate(Config.LR_INPUT_BAND_NAMES):
    print(f"{name}: LR/truth {lr[..., b].sum() / truth[..., b].sum():.3f}  "
          f"SR/target {sr[:n, :n, b].sum() / target[:n, :n, b].sum():.3f}", flush=True)
tag = "" if scale == 1.0 else f"_s{scale:g}"
np.savez_compressed(os.path.join(CAT, f"cat_cubes_dr1{tag}.npz"), truth=target.astype(np.float32),
                    lr=lr, sr=sr.astype(np.float32))
print("ok", tag)
