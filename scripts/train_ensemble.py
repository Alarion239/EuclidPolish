#!/usr/bin/env python
"""Train ensemble members: add new ones, continue existing, or fork.

Members live in ``<base-dir>/member_NN/`` and train on the same train/validate
TFRecords, each with a distinct seed (recorded in its provenance).  A WebUI
submission uses a SLURM array and this process trains exactly one selected
member; direct CLI use without ``--array-task`` may still train sequentially.

Modes:
  --mode add       (default) create --count NEW members and train only them.
  --mode continue  train --members m,… either for --extra-steps MORE steps
                   each, or up to the absolute --target-steps checkpoint
                   (warm cosine restart: the schedule recomputes over the
                   new absolute total; warmup is already past).
  --mode fork      create --count new members initialized from
                   --fork-from's weights (--fork-track psnr|loss), step 0,
                   fresh optimizer + LR schedule.

New-member names normally arrive via --member-names (allocated from the
LOCAL registry at WebUI submit time so archived indices are never reused);
without it the script takes the next free on-disk indices.

    python -u scripts/train_ensemble.py --mode add --count 3 --steps 200000
    python -u scripts/train_ensemble.py --mode continue --members member_03 --extra-steps 50000
    python -u scripts/train_ensemble.py --mode continue --members member_03 --target-steps 200000
    python -u scripts/train_ensemble.py --mode fork --fork-from member_02 --count 2
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.config import Config  # noqa: E402
from euclid_polish.ensemble import (  # noqa: E402
    EnsembleModel,
    MemberTrainSpec,
    member_is_starless,
)
from euclid_polish.image.collection import ImageSet  # noqa: E402
from euclid_polish.image.tfio import tfrecord_path  # noqa: E402
from euclid_polish.observability import Reporter, ResourceSampler  # noqa: E402
from euclid_polish.provenance.defaults import default_store  # noqa: E402
from euclid_polish.sky.observation import nisp_artefacts  # noqa: E402
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases  # noqa: E402
from euclid_polish.sky.observation.bright_stars import canonical_bright_star_recipe  # noqa: E402
from euclid_polish.training.forward_onthefly import (  # noqa: E402
    DEFAULT_CROPS_PER_FIELD,
    DEFAULT_ONTHEFLY_HR_CROP_SIZE,
    validate_galaxy_blur,
    validate_galaxy_flux_scale,
    validate_smooth_light,
)
from euclid_polish.training.inference import checkpoint_step  # noqa: E402
from euclid_polish.training.isotropy import DEFAULT_KNEE_E as DEFAULT_ISOTROPY_KNEE_E  # noqa: E402
from euclid_polish.training.isotropy import DEFAULT_SCALES as DEFAULT_ISOTROPY_SCALES  # noqa: E402
from euclid_polish.training.isotropy import DEFAULT_TOLERANCE as DEFAULT_ISOTROPY_TOLERANCE  # noqa: E402
from euclid_polish.training.isotropy import LEGACY_SCALES as LEGACY_ISOTROPY_SCALES  # noqa: E402
from euclid_polish.training.isotropy import canonical_scales  # noqa: E402
from euclid_polish.training.loss_names import KNEE_LOSS_MODES, LOSS_NAMES  # noqa: E402
from euclid_polish.training.models.output_knee import (  # noqa: E402
    DEFAULT_INIT_KNEE_E,
    KNEE_MAX_E,
    KNEE_MIN_E,
)
from euclid_polish.training.staging import stage_records  # noqa: E402
from euclid_polish.training.target_blur import (  # noqa: E402
    validate_target_fwhm_arcsec,
)


def _default_base_dir() -> str:
    parent = os.path.dirname(Config.DEFAULT_CHECKPOINT_DIR.rstrip("/")) or "."
    return os.path.join(parent, "ensemble")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-dir", default=None,
                   help="Ensemble root holding member_NN/ (default: "
                        "<ckpt parent>/ensemble).")
    p.add_argument("--records-dir", default=Config.RECORDS_DIR_V2)
    p.add_argument("--mode", choices=["add", "continue", "fork"],
                   default="add")
    p.add_argument("--count", type=int, default=None,
                   help="add/fork: how many new members "
                        "(default 5 for add, 1 for fork).")
    p.add_argument("--member-names", default="",
                   help="Explicit new-member names (comma-separated), "
                        "allocated by the WebUI from the registry. Absent → "
                        "next free on-disk indices.")
    p.add_argument("--array-task", action="store_true",
                   help="Train only the member selected by "
                        "SLURM_ARRAY_TASK_ID. Requires explicit member names "
                        "for add/fork mode.")
    p.add_argument("--members", default="",
                   help="continue: comma-separated existing member names.")
    continue_steps = p.add_mutually_exclusive_group()
    continue_steps.add_argument(
        "--extra-steps", type=int, default=None,
        help="continue: train each member this many MORE steps "
             "(default: 50000 when neither continuation option is given).",
    )
    continue_steps.add_argument(
        "--target-steps", type=int, default=None,
        help="continue: train each member UP TO this absolute step; each "
             "member adds target-current, and members already there are "
             "successful no-ops.",
    )
    p.add_argument("--fork-from", default="",
                   help="fork: source member name (e.g. member_02).")
    p.add_argument("--fork-track", choices=["psnr", "loss"], default="psnr",
                   help="fork: which of the source's save-best checkpoints "
                        "seeds the new member's weights.")
    p.add_argument("--base-seed", type=int, default=-1,
                   help="Member i is seeded base_seed+i. -1 (default) draws a "
                        "fresh entropy base seed; the value used is recorded on "
                        "each member's provenance for replay.")
    p.add_argument("--steps", type=int, default=Config.DEFAULT_TRAIN_STEPS)
    # Diversity knobs — run-wide defaults; --member-spec overrides per member.
    p.add_argument("--loss", choices=list(LOSS_NAMES), default="l1",
                   help="Reconstruction loss on the asinh residuals: l1=MAE, "
                        "l2=RMSE, l3=root mean cube, mse=mean squared error. "
                        "Only MSE omits the outer p-th root. "
                        "(berhu was tried and deprecated.)")
    p.add_argument("--noise-aug", type=float, default=0.0,
                   help="Extra Gaussian LR noise in READ-NOISE units (VIS "
                        "3.6 e⁻, NISP 6.1 e⁻ per unit), drawn fresh per crop "
                        "on top of the baked-in realization. 0 = off. "
                        "Decorrelates members; ~0.5–1.0 is a sane range.")
    p.add_argument("--bootstrap", type=float, default=0.0,
                   help="Train each member on this fraction (0<f<1) of the "
                        "training fields — a deterministic pseudo-random "
                        "subset keyed by the member's seed, stable across "
                        "epochs/resumes. 0/1 = off (all fields).")
    p.add_argument("--forward-onthefly", type=int, default=0,
                   help="1/0 — train on the LIVE forward model instead of "
                        "the baked dirty records: each visit of a clean "
                        "field re-draws PSF (from the member's bagged "
                        "pre-rotated pool) + noise + artifacts on the FULL "
                        "field (out-of-crop stars contaminate crops exactly "
                        "as in a real exposure), then cuts crops-per-field "
                        "training crops. Needs clean_train records; dirty "
                        "records are ignored for training (validation "
                        "still uses them).")
    p.add_argument("--psf-subset", type=int, default=0,
                   help="PSF bagging: each member draws its kernels from "
                        "this many source clusters of the pre-rotated pool "
                        "(subset keyed by the member's seed; different "
                        "members → different instrument-response bags). "
                        "0 = default (64). Only with --forward-onthefly.")
    p.add_argument("--crops-per-field", type=int,
                   default=DEFAULT_CROPS_PER_FIELD,
                   help="On-the-fly mode: random crops cut per forward-"
                        "modelled field before the crop-level shuffle. "
                        "Default: 8.")
    p.add_argument("--hr-crop-size", type=int,
                   default=DEFAULT_ONTHEFLY_HR_CROP_SIZE,
                   help="On-the-fly mode: HR side of each aligned training "
                        "example. Default: 256 (128 LR), the nearest "
                        "scale-aligned half-side crop of a 510² field. Must "
                        "be divisible by the 2x scale.")
    p.add_argument("--psf-warp-prob", type=float,
                   default=Config.TRAIN_PSF_WARP_PROB,
                   help="On-the-fly mode: probability that the shared "
                        "observation PSF receives an elastic warp. Default 1; "
                        "0 disables.")
    p.add_argument("--psf-warp-alpha-max", type=float,
                   default=Config.TRAIN_PSF_WARP_ALPHA_MAX,
                   help="On-the-fly mode: upper bound for observation-PSF "
                        "elastic-warp alpha, sampled uniformly from [0,max] "
                        "per exposure. Default 20, matching polish-pub.")
    p.add_argument("--psf-warp-sigma", type=float,
                   default=Config.TRAIN_PSF_WARP_SIGMA,
                   help="On-the-fly mode: Gaussian smoothing scale of the "
                        "warp displacement field in HR pixels. Default 3, "
                        "matching polish-pub.")
    p.add_argument("--saturation-mask-prob", type=float,
                   default=Config.TRAIN_SATURATION_MASK_PROB,
                   help="On-the-fly mode: probability that an above-well "
                        "source receives a dark rectangular core. Default "
                        "0.2; maximum 0.5 so intact bright stars remain "
                        "common.")
    p.add_argument("--starless", type=int, default=0,
                   help="1/0 — DEFAULT 0 (starfull): the forward injects a "
                        "fresh star realization each visit and keeps it in the "
                        "target, so the model RECONSTRUCTS stars (scored on "
                        "lr↔hr). 1 = starless: same injected stars in the LR "
                        "but the target is the starless scene, so the model "
                        "learns to ERASE them (scored on lr↔clean). Recorded "
                        "in origin.json; drives the /ensemble eval mode. "
                        "Forks always inherit their source member's regime.")
    p.add_argument("--star-prior-json", default="",
                   help="JSON-encoded activated point-source prior for live "
                        "on-the-fly star magnitudes and colours.")
    p.add_argument("--star-prior-file", default="",
                   help="Path to the activated point-source prior JSON.")
    p.add_argument("--asinh-knee", type=float, default=None,
                   help="Per-member asinh stretch knee in ELECTRONS — the "
                        "linear/log crossover of asinh(x/knee) the network "
                        "sees on both input and target. Default (unset) = the "
                        "per-band config 100 e⁻ (what every existing member "
                        "trained under). A different knee reweights the loss "
                        "across brightness (a lower knee compresses bright "
                        "cores harder, a higher one keeps them more linear) → "
                        "a genuinely different estimator → ensemble diversity, "
                        "with no TFRecord regen (it's an on-the-fly "
                        "normalization). ADD members only; continue/fork "
                        "inherit the existing/source member's knee.")
    p.add_argument("--asinh-knees", default="",
                   help="Comma-separated asinh knees in ELECTRONS for a "
                        "MULTI-KNEE member (e.g. 0.001,0.01,0.1,1,10,100,1000,10000): the "
                        "LR input and the HR target are stretched at every "
                        "knee and stacked on the channel axis (4 bands x K "
                        "knees in and out), so the network sees and predicts "
                        "every brightness scale. Excludes --asinh-knee. ADD "
                        "members only; continue/fork read it from origin.json.")
    p.add_argument("--output-knee", type=float, default=None,
                   help="With --asinh-knees: output ONE image, stretched at "
                        "this knee (e⁻), scored at every knee against the "
                        "multi-knee target, instead of one image per knee.")
    p.add_argument("--learn-output-knee", action="store_true",
                   help="With --asinh-knees: learn the output knee during "
                        "training, one value per band, bounded to 0.01–10⁴ e⁻ "
                        "and starting at --output-knee (default "
                        f"{DEFAULT_INIT_KNEE_E:g} e⁻); the member then outputs "
                        "electrons. ADD members only; "
                        "continue/fork read it from the checkpoint. Member-"
                        "spec key: learn_output_knee (true/false).")
    p.add_argument("--loss-floor", type=float, default=None,
                   help="Learned-knee member: floor inside the loss stretch, "
                        "asinh((x + f)/k) on prediction and target, as a "
                        "fraction of each band's per-pixel sky scatter (1 = "
                        "the noise). Unbiased, unlike noise on the targets; "
                        "below f the loss stops rewarding sub-noise detail. "
                        "Member-spec key: loss_floor.")
    p.add_argument("--knee-tilt", type=float, default=0.0,
                   help="Balanced multi-knee member: tilt the loss across its "
                        "scored knees, knee k weighing (k / k_ref)^tilt with "
                        "k_ref their geometric mean (< 0: more weight on the "
                        "small knees, faint light; > 0: on the large ones, "
                        "bright cores). 0 = equal. Member-spec key: knee_tilt.")
    p.add_argument("--loss-knee-weights", default=None,
                   help="Balanced multi-knee member: comma-separated loss weight "
                        "per scored knee, normalised to a mean of 1 (times the "
                        "tilt's when both are set). E.g. 3,1,1,1,1,1 on knees "
                        "0.1…1e4 under a loss floor keeps the weight the three "
                        "identical sub-noise knees 1e-3/1e-2/0.1 had. Member-"
                        "spec key: loss_knee_weights (list).")
    p.add_argument("--lupton-loss", action="store_true",
                   help="Learned-knee member: train on one Lupton asinh "
                        "magnitude per band, softened at its per-pixel sky "
                        "scatter, instead of the knee grid (no loss_knees, "
                        "loss_floor or knee_tilt with it). Member-spec key: "
                        "lupton_loss.")
    p.add_argument("--brightness-consistency", action="store_true",
                   help="Learned-knee live member: the sky re-observed as "
                        "Euclid would (PSF + 2x sum-rebin) must match the truth "
                        "within Euclid's noise at blocks of 1/2/4/8 archive "
                        "pixels; the excess beyond 1 sigma multiplies the "
                        "stop-gradient loss (euclid_polish.training.brightness). "
                        "Member-spec key: brightness_consistency.")
    p.add_argument("--noise-texture-jitter", action="store_true",
                   help="Live training: randomise the noise texture per scene "
                        "and band (dithered exposure count and a white share, "
                        "Config.NOISE_TEXTURE_JITTER_*), so the member cannot "
                        "fit one texture. Member-spec key: noise_texture_jitter.")
    p.add_argument("--galaxy-blur-prob", type=float, default=Config.TRAIN_GALAXY_BLUR_PROB,
                   help="Live training: share of field visits whose clean GALAXY "
                        "light is smoothed by a Gaussian (FWHM ~ U(0, "
                        "--galaxy-blur-fwhm-max) arcsec, all bands) before the "
                        "stars are added and the field is observed; stars stay "
                        "sharp. 0 = off. Member-spec key: galaxy_blur_prob.")
    p.add_argument("--galaxy-flux-scale-prob", type=float,
                   default=Config.TRAIN_GALAXY_FLUX_SCALE_PROB,
                   help="Live training: share of field visits whose clean GALAXY "
                        "light is multiplied by s ~ LogUniform"
                        f"{Config.TRAIN_GALAXY_FLUX_SCALE_RANGE} before the stars are "
                        "added, so bright extended cores saturate and blank like "
                        "real bright nuclei; stars untouched. 0 = off. Member-spec "
                        "key: galaxy_flux_scale_prob.")
    p.add_argument("--smooth-light-prob", type=float,
                   default=Config.TRAIN_SMOOTH_LIGHT_PROB,
                   help="Live training: share of field visits that get a piece of a "
                        "large smooth Sersic galaxy (r_e ~ LogU"
                        f"{Config.TRAIN_SMOOTH_LIGHT_RE_ARCSEC}\") in truth and input, "
                        "so smooth extended light is not deleted on real sky. 0 = off. "
                        "Member-spec key: smooth_light_prob.")
    p.add_argument("--nisp-artefacts", default=Config.TRAIN_NISP_ARTEFACTS,
                   choices=nisp_artefacts.MODES,
                   help="Live training: 'real' pastes real DR1 single-band NISP "
                        "artefacts (persistence arcs, cosmic-ray remnants) into the "
                        "LR input and blanks them with the viewer's mask; 'mask' only "
                        "applies the mask; 'off' neither. Member-spec key: nisp_artefacts.")
    p.add_argument("--blank-pixels", default=Config.TRAIN_BLANK_PIXELS,
                   choices=blank_pixel_releases() + ("off",),
                   help="Live training: blank (zero) the pixels that no "
                        "exposure of the stack measured — persistence masks, "
                        "cosmic rays, bad pixels, bright star cores — at this "
                        "release's rates (euclid_polish.sky.observation."
                        f"blank_pixels; default {Config.TRAIN_BLANK_PIXELS}; "
                        "dr1_light adds unmasked persistence light and the "
                        "J/H/Y detector shift to dr1; dr1_light2 refits that "
                        "light to DR1). "
                        "'off' keeps the legacy rectangular saturation "
                        "blackout. Member-spec key: blank_pixels.")
    p.add_argument("--bright-stars", default="off",
                   help="Live training: bright-star recipe "
                        "(euclid_polish.sky.observation.bright_stars): 'off' "
                        "(default), 'on' (the adopted recipe: far,nisp_taper,"
                        "off_field,trails,infield=9) or a comma list of far (halo + spikes beyond "
                        "the ePSF stamp), nisp_taper (cut the NISP pedestal), "
                        "off_field (stars outside the field; needs far), trails "
                        "(VIS bleed + NISP persistence; needs --blank-pixels), "
                        "infield or infield=<VIS cap> (stars brighter than VIS "
                        f"12, cap default {Config.TRAIN_INFIELD_BRIGHT_MAG_MIN:g}). "
                        "Member-spec key: bright_stars.")
    p.add_argument("--galaxy-blur-fwhm-max", type=float,
                   default=Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC,
                   help="Largest galaxy pre-blur FWHM in arcsec (default "
                        f"{Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC:g}). Member-spec "
                        "key: galaxy_blur_fwhm_max.")
    p.add_argument("--isotropy-penalty", type=float, default=0.0,
                   help="Learned-knee live member: weight λ of the residual-"
                        "isotropy penalty (euclid_polish.training.isotropy). "
                        "On average over recent batches the error must not "
                        "prefer a direction, which a pixel-axis grid does. 0 "
                        "= off. Member-spec key: isotropy_penalty.")
    p.add_argument("--isotropy-knee", type=float, default=None,
                   help="The asinh knee (e⁻) the isotropy penalty stretches "
                        "the error at (default "
                        f"{DEFAULT_ISOTROPY_KNEE_E:g}: nearly logarithmic, faint "
                        "light counts as much as bright). Member-spec key: "
                        "isotropy_knee.")
    p.add_argument("--isotropy-scales", default=None,
                   help="The isotropy penalty's scales, window:shortest:longest "
                        "period in px[:weight], comma-separated (default "
                        + ",".join(f"{w:g}:{a:g}:{b:g}:{c:g}" for w, a, b, c in DEFAULT_ISOTROPY_SCALES)
                        + "). Member-spec key: isotropy_scales, a list of "
                        "[window, shortest, longest(, weight)].")
    p.add_argument("--isotropy-per-batch", action="store_true",
                   help="Judge each batch's error directions by that batch "
                        "alone, not by the moving average over recent "
                        "batches. Member-spec key: isotropy_per_batch.")
    p.add_argument("--isotropy-tolerance", type=float, default=None,
                   help="How far above its ring's mean a direction's error "
                        "power may sit before the isotropy penalty charges it "
                        f"(default {DEFAULT_ISOTROPY_TOLERANCE:g}). Member-spec "
                        "key: isotropy_tolerance.")
    p.add_argument("--real-equivariance", type=float, default=0.0,
                   help="Learned-knee live member: weight λ of the real-sky "
                        "dihedral equivariance penalty (euclid_polish.training."
                        "equivariance): the SR of a flipped/rotated real crop "
                        "must be the flipped/rotated SR, in units of the "
                        "member's loss. 0 = off. Member-spec key: real_equivariance.")
    p.add_argument("--real-equivariance-tiles", default=None,
                   help="The real LR tiles for --real-equivariance: a .npy of "
                        "(N, S, S, 4) float32 electrons. Member-spec key: "
                        "real_equivariance_tiles.")
    p.add_argument("--real-equivariance-batch", type=int, default=None,
                   help="Real crops per step (default: the training batch). "
                        "Member-spec key: real_equivariance_batch.")
    p.add_argument("--real-equivariance-ramp", default=None,
                   help="'start,full': fractions of the run over which the "
                        "equivariance λ ramps in from 0 (default 0.2,0.4). "
                        "Member-spec key: real_equivariance_ramp ([start, full]).")
    p.add_argument("--real-equivariance-mask", default=None,
                   help="'border,blank': LR px of the real crop's edge and around "
                        "exactly-zero input pixels that the equivariance penalty "
                        "does not charge (default 4,4; 0,0 = unmasked). Member-spec "
                        "key: real_equivariance_mask ([border, blank]).")
    p.add_argument("--loss-knees", default=None,
                   help="Comma-separated knees (e⁻) a single-image multi-knee "
                        "member is SCORED at — a subset of the knees it reads "
                        "(default: all of them). E.g. 0.1,1,10,100,1000,10000 "
                        "keeps the 1e-3/1e-2 inputs but drops them from the "
                        "loss. Recorded in origin.json; continue keeps it. "
                        "Member-spec key: loss_knees (list).")
    p.add_argument("--knee-loss", choices=KNEE_LOSS_MODES, default="plain",
                   help="How a multi-knee member combines its channels' "
                        "errors: 'plain' = the --loss over all channels at "
                        "once (dominated by the lowest knees and VIS); "
                        "'balanced' = every channel (band x knee) weighted "
                        "equally (geometric mean of the per-channel losses, "
                        "i.e. the mean PSNR over bands and knees).")
    p.add_argument("--target-psf-fwhm-arcsec", type=float,
                   default=Config.TARGET_PSF_FWHM_ARCSEC,
                   help="Desired Gaussian PSF FWHM of PSF-free clean/HR "
                        "training and evaluation targets in arcseconds. "
                        "Default 0.066; 0 disables target smoothing. This "
                        "does not change the dirty-image PSF.")
    p.add_argument("--icnr", action="store_true",
                   help="ICNR-initialise the sub-pixel (pixel-shuffle) convs "
                        "so the upsampler starts as a checkerboard-free "
                        "nearest-neighbour resize — kills the background "
                        "speckle / peristellar hot-dots that L2 otherwise "
                        "spends training budget learning to cancel. Init-only "
                        "(ADD members only; fork/continue load weights and "
                        "ignore it); old checkpoints restore identically.")
    p.add_argument("--xla", action="store_true",
                   help="Compile the training step with XLA (training only; "
                        "checkpoints and inference are unchanged). Member-"
                        "spec key: xla (true/false).")
    p.add_argument("--bf16", action="store_true",
                   help="Run the residual blocks' convolutions in bfloat16 "
                        "while training (weights, residual stream, skip and "
                        "output stay float32; inference stays float32). "
                        "Member-spec key: bf16 (true/false).")
    p.add_argument("--member-spec", default="",
                   help='Per-member override JSON, applied positionally: '
                        '\'[{"loss":"l2","noise_aug":1.0,"bootstrap":0.7,'
                        '"num_res_blocks":16}, {}, …]\'. Members beyond the '
                        "list length use the run-wide flags. Keys: loss, "
                        "noise_aug, bootstrap, num_res_blocks (add mode), "
                        "seed, forward_onthefly, psf_subset, "
                        "crops_per_field, psf_warp_prob, "
                        "psf_warp_alpha_max, psf_warp_sigma, "
                        "saturation_mask_prob, icnr.")
    p.add_argument("--batch-size", type=int, default=4,
                   help="Training examples per optimizer update. Default 4 "
                        "for 256² HR crops (about the pixels of one 510² "
                        "field while mixing parent exposures).")
    p.add_argument("--evaluate-every", type=int, default=Config.DEFAULT_EVALUATE_EVERY)
    p.add_argument("--milestones", default=None,
                   help="Comma-separated steps whose state each member keeps for good "
                        "(milestones/step_<N>/ in its checkpoint dir), e.g. "
                        "200000,500000,1000000; each a multiple of --evaluate-every.")
    p.add_argument("--num-res-blocks", type=int, default=Config.DEFAULT_NUM_RES_BLOCKS)
    # LR schedule (warmup → cosine) + reduce-LR-on-plateau guard. Defaults from
    # Config; the WebUI System › Config page (/system/config) injects these on
    # FASRC submission.
    p.add_argument("--lr-peak", type=float, default=Config.LR_PEAK)
    p.add_argument("--lr-final", type=float, default=Config.LR_FINAL)
    p.add_argument("--lr-warmup-steps", type=int, default=Config.LR_WARMUP_STEPS)
    p.add_argument("--plateau-lr-enabled", type=int,
                   default=int(Config.PLATEAU_LR_ENABLED),
                   help="1/0 — reduce LR (+ rollback) when the val metric "
                        "stalls. Applies to L1 members ONLY (its job is "
                        "escaping L1's degenerate skip-only basin); forced off "
                        "for L2/L3/BerHu, which have no such basin.")
    p.add_argument("--plateau-lr-factor", type=float,
                   default=Config.PLATEAU_LR_FACTOR)
    p.add_argument("--plateau-lr-patience", type=int,
                   default=Config.PLATEAU_LR_PATIENCE)
    p.add_argument("--plateau-lr-min-delta", type=float,
                   default=Config.PLATEAU_LR_MIN_DELTA)
    p.add_argument("--plateau-lr-min-delta-rel", type=float,
                   default=Config.PLATEAU_LR_MIN_DELTA_REL,
                   help="Relative improvement threshold (fraction of |best|); "
                        "effective threshold = max(min_delta, |best|·rel).")
    p.add_argument("--plateau-lr-cooldown", type=int,
                   default=Config.PLATEAU_LR_COOLDOWN)
    p.add_argument("--plateau-lr-min-lr", type=float,
                   default=Config.PLATEAU_LR_MIN_LR)
    p.add_argument("--plateau-lr-metric", default=Config.PLATEAU_LR_METRIC,
                   choices=["combined_loss", "psnr_stretched"])
    p.add_argument("--plateau-rollback-min-gap", type=float,
                   default=Config.PLATEAU_ROLLBACK_MIN_GAP,
                   help="A plateau firing this far (dB) below the run's best "
                        "restores the best-PSNR checkpoint before cooling "
                        "(degenerate-basin escape) instead of reducing the "
                        "LR in place.")
    p.add_argument("--plateau-lr-recovery", type=int,
                   default=int(Config.PLATEAU_LR_RECOVERY),
                   help="1/0 — undo one plateau LR cut per NEW best PSNR "
                        "(cuts are provisional; the LR climbs back toward "
                        "the schedule value once training moves again).")
    return p.parse_args(argv)


def _has_ckpt(d: str) -> bool:
    return (os.path.isfile(os.path.join(d, "checkpoint"))
            or bool(glob.glob(os.path.join(d, "*.index"))))


def _next_free_names(base: str, k: int, *, start_past: int = -1) -> list[str]:
    used = [int(tail)
            for tail in (os.path.basename(d).removeprefix("member_")
                         for d in glob.glob(os.path.join(base, "member_*")))
            if tail.isdigit()]
    start = max([start_past, *used]) + 1
    return [f"member_{i:02d}" for i in range(start, start + k)]


def _member_index(name: str) -> int | None:
    tail = str(name).removeprefix("member_")
    return int(tail) if tail.isdigit() else None


def _claim_fresh_name(base: str, wanted: str | None, *,
                      reserved: list[str]) -> str:
    """Atomically reserve ``wanted``, shifting beyond sibling reservations.

    Several queued jobs may receive the same submit-time allocation.  The
    directory creation is the cross-process claim: if another task/job won
    it, keep advancing until this task claims a genuinely unused member.
    """
    if wanted:
        try:
            os.makedirs(os.path.join(base, wanted), exist_ok=False)
            return wanted
        except FileExistsError:
            pass

    reserved_indices = [i for i in map(_member_index, reserved)
                        if i is not None]
    start_past = max(reserved_indices, default=-1)
    while True:
        shifted = _next_free_names(base, 1, start_past=start_past)[0]
        try:
            os.makedirs(os.path.join(base, shifted), exist_ok=False)
        except FileExistsError:
            # Another array task claimed the same candidate between the scan
            # and mkdir. Re-scan and try the next index.
            continue
        if wanted:
            print(f"  ⚠ {wanted} already exists on disk — shifted to "
                  f"{shifted}")
        return shifted


def _fresh_names(args, base: str, k: int) -> list[str]:
    """Names for members this run CREATES: the submitted allocation, with a
    collision shift past any name that already exists on this filesystem
    (two queued jobs can allocate the same index at submit time). Each name is
    claimed atomically so concurrent tasks cannot share a directory."""
    wanted = [n.strip() for n in args.member_names.split(",") if n.strip()]
    out: list[str] = []
    reserved = wanted[:k]
    for n in reserved:
        out.append(_claim_fresh_name(base, n, reserved=reserved))
    while len(out) < k:
        out.append(_claim_fresh_name(base, None, reserved=reserved))
    return out


def _array_index(args, count: int) -> int | None:
    """Validate and return this process's array index, if array mode is on."""
    if not args.array_task:
        return None
    raw = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    try:
        index = int(raw)
    except ValueError as e:
        print("✗ --array-task requires integer SLURM_ARRAY_TASK_ID")
        raise SystemExit(2) from e
    if not 0 <= index < count:
        print(f"✗ SLURM_ARRAY_TASK_ID={index} is outside 0..{count - 1}")
        raise SystemExit(2)
    return index


def _member_overrides(args, k: int) -> list[dict]:
    """``--member-spec`` JSON → one (possibly empty) override dict per member.

    Applied positionally; a short list pads with ``{}`` (run-wide flags), a
    long one is truncated. Unknown keys are rejected loudly — a typo silently
    training 5 members with default knobs would be an expensive no-op.
    """
    if not args.member_spec.strip():
        return [{} for _ in range(k)]
    try:
        spec = json.loads(args.member_spec)
    except json.JSONDecodeError as e:
        print(f"✗ --member-spec is not valid JSON: {e}")
        raise SystemExit(2) from e
    if not isinstance(spec, list) or not all(isinstance(o, dict) for o in spec):
        print("✗ --member-spec must be a JSON LIST of objects (one per member)")
        raise SystemExit(2)
    allowed = {"loss", "noise_aug", "bootstrap", "num_res_blocks", "seed",
               "forward_onthefly", "psf_subset", "crops_per_field",
               "hr_crop_size", "icnr",
               "psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma",
               "saturation_mask_prob",
               "starless", "asinh_knee", "asinh_knees", "knee_loss",
               "loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights", "lupton_loss",
               "brightness_consistency", "noise_texture_jitter",
               "galaxy_blur_prob", "galaxy_blur_fwhm_max", "galaxy_flux_scale_prob",
               "smooth_light_prob", "nisp_artefacts", "blank_pixels", "bright_stars",
               "isotropy_penalty", "isotropy_knee", "isotropy_scales", "isotropy_per_batch",
               "isotropy_tolerance",
               "real_equivariance", "real_equivariance_tiles", "real_equivariance_batch",
               "real_equivariance_ramp", "real_equivariance_mask", "output_knee",
               "learn_output_knee", "xla", "bf16"}
    for i, o in enumerate(spec):
        bad = set(o) - allowed
        if bad:
            print(f"✗ --member-spec[{i}]: unknown key(s) {sorted(bad)} "
                  f"(allowed: {sorted(allowed)})")
            raise SystemExit(2)
        if o.get("loss") is not None and o["loss"] not in LOSS_NAMES:
            print(f"✗ --member-spec[{i}]: loss must be one of "
                  f"{list(LOSS_NAMES)}, got {o['loss']!r}")
            raise SystemExit(2)
        if o.get("knee_loss") is not None and o["knee_loss"] not in KNEE_LOSS_MODES:
            print(f"✗ --member-spec[{i}]: knee_loss must be one of "
                  f"{list(KNEE_LOSS_MODES)}, got {o['knee_loss']!r}")
            raise SystemExit(2)
    return [dict(spec[i]) if i < len(spec) else {} for i in range(k)]


def _loss_floor(value) -> float | None:
    """``loss_floor`` → a non-negative float, or ``None`` when unset/zero."""
    if value in (None, ""):
        return None
    try:
        floor = float(value)
    except (TypeError, ValueError) as exc:
        print(f"✗ loss_floor must be a number, got {value!r}")
        raise SystemExit(2) from exc
    if not floor >= 0.0:
        print(f"✗ loss_floor must be non-negative, got {value!r}")
        raise SystemExit(2)
    return floor or None


def _knee_tilt(value) -> float:
    """``knee_tilt`` → a finite float in [-2, 2] (0 when unset)."""
    try:
        tilt = float(value or 0.0)
    except (TypeError, ValueError) as exc:
        print(f"✗ knee_tilt must be a number, got {value!r}")
        raise SystemExit(2) from exc
    if not -2.0 <= tilt <= 2.0:
        print(f"✗ knee_tilt must be within [-2, 2], got {value!r}")
        raise SystemExit(2)
    return tilt


def _milestones(value, evaluate_every: int) -> tuple[int, ...]:
    """``--milestones`` (comma string) → sorted distinct steps, each a
    positive multiple of ``evaluate_every`` (else it would never be reached
    at a validation); () when unset."""
    if value in (None, ""):
        return ()
    try:
        steps = sorted({int(float(s)) for s in str(value).split(",") if s.strip()})
    except ValueError as exc:
        print(f"✗ --milestones must be comma-separated steps, got {value!r}")
        raise SystemExit(2) from exc
    bad = [s for s in steps if s <= 0 or s % int(evaluate_every)]
    if bad:
        print(f"✗ --milestones {bad} are not positive multiples of --evaluate-every {evaluate_every}")
        raise SystemExit(2)
    return tuple(steps)


def _loss_knee_weights(value, scored: tuple[float, ...] | None) -> tuple[float, ...] | None:
    """``loss_knee_weights`` (comma string or list) → a tuple of positive
    finite weights, one per scored knee when those are known (a fork's knees
    come from its source and are checked when the model is built)."""
    if value in (None, "", []):
        return None
    try:
        items = value.split(",") if isinstance(value, str) else list(value)
        weights = tuple(float(w) for w in items if str(w).strip() != "")
    except (TypeError, ValueError) as exc:
        print(f"✗ loss_knee_weights must be a list of numbers, got {value!r}")
        raise SystemExit(2) from exc
    if not weights or min(weights) <= 0.0 or not all(math.isfinite(w) for w in weights):
        print(f"✗ loss_knee_weights must be positive and finite, got {value!r}")
        raise SystemExit(2)
    if scored and len(weights) != len(scored):
        print(f"✗ loss_knee_weights needs one weight per scored knee ({len(scored)}), got {len(weights)}")
        raise SystemExit(2)
    return weights


def _isotropy(penalty, knee) -> tuple[float, float | None]:
    """``isotropy_penalty`` / ``isotropy_knee`` → a non-negative weight and
    a positive knee (``None`` = the default); the knee only with a weight."""
    try:
        weight = float(penalty or 0.0)
        knee = None if knee in (None, "") else float(knee)
    except (TypeError, ValueError) as exc:
        print(f"✗ isotropy_penalty / isotropy_knee must be numbers, got {penalty!r}, {knee!r}")
        raise SystemExit(2) from exc
    if not weight >= 0.0:
        print(f"✗ isotropy_penalty must be non-negative, got {penalty!r}")
        raise SystemExit(2)
    if knee is not None and not knee > 0.0:
        print(f"✗ isotropy_knee must be positive, got {knee!r}")
        raise SystemExit(2)
    if knee is not None and not weight:
        print("✗ isotropy_knee needs an isotropy_penalty")
        raise SystemExit(2)
    return weight, knee


def _isotropy_scales(value) -> tuple[tuple[float, float, float, float], ...] | None:
    """``isotropy_scales`` (CLI ``w:a:b[:weight],…`` or a member-spec list
    of ``[w, a, b(, weight)]``) → (window px, shortest, longest period px,
    weight) tuples, or ``None`` (the default) when unset."""
    if value in (None, "", []):
        return None
    try:
        items = ([part.split(":") for part in value.split(",") if part.strip()]
                 if isinstance(value, str) else list(value))
        scales = canonical_scales(items)
    except (TypeError, ValueError) as exc:
        print(f"✗ isotropy_scales must be window:shortest:longest[:weight], got {value!r}")
        raise SystemExit(2) from exc
    for w, a, b, weight in scales:
        if not (w >= 16 and w == int(w) and 2.0 <= a < b and w / b >= 2.0 and weight > 0):
            print(f"✗ isotropy scale {w:g}:{a:g}:{b:g}:{weight:g}: need an integer window >= 16 px, "
                  f"2 <= shortest < longest <= window/2 and a positive weight")
            raise SystemExit(2)
    return scales


def _isotropy_tolerance(value, penalty: float) -> float | None:
    """``isotropy_tolerance`` → a non-negative float, or ``None`` (the
    module default) when unset; only with an isotropy penalty."""
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        print(f"✗ isotropy_tolerance must be a number, got {value!r}")
        raise SystemExit(2)
    try:
        tolerance = float(value)
    except (TypeError, ValueError) as exc:
        print(f"✗ isotropy_tolerance must be a number, got {value!r}")
        raise SystemExit(2) from exc
    if not tolerance >= 0.0:
        print(f"✗ isotropy_tolerance must be non-negative, got {value!r}")
        raise SystemExit(2)
    if not penalty:
        print("✗ isotropy_tolerance needs an isotropy_penalty")
        raise SystemExit(2)
    return tolerance


def _real_equivariance_ramp(value) -> tuple[float, float] | None:
    """``real_equivariance_ramp`` ([start, full] or 'start,full') → two
    fractions ``0 <= start <= full <= 1``; ``None`` = the default ramp."""
    if value in (None, ""):
        return None
    parts = value.split(",") if isinstance(value, str) else value
    try:
        ramp = tuple(float(v) for v in parts)
    except (TypeError, ValueError) as exc:
        print(f"✗ real_equivariance_ramp must be two fractions [start, full], got {value!r}")
        raise SystemExit(2) from exc
    if len(ramp) != 2 or not 0.0 <= ramp[0] <= ramp[1] <= 1.0:
        print(f"✗ real_equivariance_ramp must be two fractions 0 <= start <= full <= 1, "
              f"got {value!r}")
        raise SystemExit(2)
    return ramp


def _real_equivariance_mask(value) -> tuple[int, int] | None:
    """``real_equivariance_mask`` ([border, blank] or 'border,blank') → two
    non-negative whole numbers of LR px; ``None`` = the default mask."""
    if value in (None, ""):
        return None
    parts = value.split(",") if isinstance(value, str) else value
    try:
        if isinstance(parts, bool) or any(isinstance(v, bool) for v in parts):
            raise TypeError(value)
        numbers = tuple(float(v) for v in parts)
    except (TypeError, ValueError) as exc:
        print(f"✗ real_equivariance_mask must be two whole numbers [border, blank], got {value!r}")
        raise SystemExit(2) from exc
    if len(numbers) != 2 or any(v < 0 or v != int(v) for v in numbers):
        print(f"✗ real_equivariance_mask must be two whole numbers >= 0 (LR px), got {value!r}")
        raise SystemExit(2)
    return int(numbers[0]), int(numbers[1])


def _real_equivariance(weight, tiles, batch, *, learn: bool, onthefly: bool,
                       ) -> tuple[float, str | None, int | None]:
    """``real_equivariance`` / ``_tiles`` / ``_batch`` → a non-negative
    weight, the tile file and the crops per step (``None`` = the training
    batch). Tiles and batch only with a weight; a weight needs tiles, a
    learned output knee and the live forward."""
    if isinstance(weight, bool) or isinstance(batch, bool):
        print(f"✗ real_equivariance / real_equivariance_batch must be numbers, got "
              f"{weight!r}, {batch!r}")
        raise SystemExit(2)
    try:
        lam = float(weight or 0.0)
        crops = None if batch in (None, "", 0) else int(batch)
    except (TypeError, ValueError) as exc:
        print(f"✗ real_equivariance / real_equivariance_batch must be numbers, got "
              f"{weight!r}, {batch!r}")
        raise SystemExit(2) from exc
    path = str(tiles).strip() if tiles not in (None, "") else None
    if not lam >= 0.0:
        print(f"✗ real_equivariance must be non-negative, got {weight!r}")
        raise SystemExit(2)
    if crops is not None and crops < 1:
        print(f"✗ real_equivariance_batch must be positive, got {batch!r}")
        raise SystemExit(2)
    if not lam:
        if path or crops:
            print("✗ real_equivariance_tiles / real_equivariance_batch need a real_equivariance")
            raise SystemExit(2)
        return 0.0, None, None
    if not path:
        print("✗ real_equivariance needs real_equivariance_tiles (a .npy of real LR tiles)")
        raise SystemExit(2)
    if not (learn and onthefly):
        print("✗ real_equivariance needs a learned output knee and the live (on-the-fly) "
              "forward model")
        raise SystemExit(2)
    return lam, path, crops


def _flag(value, name: str) -> bool:
    """A true/false member knob (JSON bool or the CLI's store_true)."""
    if not isinstance(value, bool):
        print(f"✗ {name} must be true or false, got {value!r}")
        raise SystemExit(2)
    return value


def _loss_knees(value, knees: tuple[float, ...] | None) -> tuple[float, ...] | None:
    """``loss_knees`` (comma string or list) → a tuple, checked against the
    member's knees when it names them (a fork's come from its source and are
    checked when the model is built)."""
    if value in (None, "", []):
        return None
    subset = _parse_knees(value)
    if knees and not set(subset) <= set(knees):
        print(f"✗ loss_knees {subset} must be among the member's knees {knees}")
        raise SystemExit(2)
    return subset


def _parse_knees(value) -> tuple[float, ...] | None:
    """``asinh_knees`` from the CLI (comma string) or a member spec (list) →
    a tuple of at least two distinct positive knees, or ``None`` when unset."""
    if value in (None, "", []):
        return None
    try:
        items = value.split(",") if isinstance(value, str) else list(value)
        knees = tuple(float(q) for q in items if str(q).strip() != "")
    except (TypeError, ValueError) as exc:
        print(f"✗ asinh_knees must be a list of numbers, got {value!r}")
        raise SystemExit(2) from exc
    if len(knees) < 2 or len(set(knees)) != len(knees) or min(knees) <= 0:
        print(f"✗ asinh_knees needs at least two distinct positive knees, got {value!r}")
        raise SystemExit(2)
    return knees


def _diversity_kwargs(args, over: dict) -> dict:
    """The spec kwargs shared by every mode: run-wide flag, member override."""
    boot = float(over.get("bootstrap", args.bootstrap) or 0.0)
    subset = int(over.get("psf_subset", args.psf_subset) or 0)
    knee = over.get("asinh_knee", args.asinh_knee)
    knees = _parse_knees(over.get("asinh_knees", args.asinh_knees))
    if knees and knee not in (None, "", 0):
        print("✗ set asinh_knee (one knee) or asinh_knees (multi-knee), not both")
        raise SystemExit(2)
    output_knee = over.get("output_knee", args.output_knee)
    if output_knee is not None:
        if not knees:
            print("✗ output_knee needs asinh_knees (a multi-knee member)")
            raise SystemExit(2)
        try:
            output_knee = float(output_knee)
        except (TypeError, ValueError) as exc:
            print(f"✗ output_knee must be a number, got {output_knee!r}")
            raise SystemExit(2) from exc
        if output_knee <= 0:
            print(f"✗ output_knee must be positive, got {output_knee!r}")
            raise SystemExit(2)
    learn = over.get("learn_output_knee", args.learn_output_knee)
    if not isinstance(learn, bool):
        print(f"✗ learn_output_knee must be true or false, got {learn!r}")
        raise SystemExit(2)
    if learn:
        if not knees:
            print("✗ learn_output_knee needs asinh_knees (a multi-knee member)")
            raise SystemExit(2)
        if output_knee is None:
            output_knee = DEFAULT_INIT_KNEE_E      # its starting value
        if not KNEE_MIN_E < output_knee < KNEE_MAX_E:
            print(f"✗ a learned output knee must start inside "
                  f"({KNEE_MIN_E:g}, {KNEE_MAX_E:g}) e⁻, got {output_knee:g}")
            raise SystemExit(2)
    speedups = {}
    for key, field in (("xla", "jit_compile"), ("bf16", "mixed_precision")):
        value = over.get(key, getattr(args, key))
        if not isinstance(value, bool):
            print(f"✗ {key} must be true or false, got {value!r}")
            raise SystemExit(2)
        speedups[field] = value
    saturation_mask_prob = float(over.get(
        "saturation_mask_prob", args.saturation_mask_prob,
    ))
    target_fwhm_arcsec = validate_target_fwhm_arcsec(
        args.target_psf_fwhm_arcsec)
    isotropy_penalty, isotropy_knee = _isotropy(
        over.get("isotropy_penalty", args.isotropy_penalty),
        over.get("isotropy_knee", args.isotropy_knee))
    isotropy_scales = _isotropy_scales(over.get("isotropy_scales", args.isotropy_scales))
    if isotropy_scales and not isotropy_penalty:
        print("✗ isotropy_scales needs an isotropy_penalty")
        raise SystemExit(2)
    isotropy_per_batch = _flag(over.get("isotropy_per_batch", args.isotropy_per_batch), "isotropy_per_batch")
    if isotropy_per_batch and not isotropy_penalty:
        print("✗ isotropy_per_batch needs an isotropy_penalty")
        raise SystemExit(2)
    isotropy_tolerance = _isotropy_tolerance(over.get("isotropy_tolerance", args.isotropy_tolerance),
                                             isotropy_penalty)
    real_equivariance, real_equivariance_tiles, real_equivariance_batch = _real_equivariance(
        over.get("real_equivariance", args.real_equivariance),
        over.get("real_equivariance_tiles", args.real_equivariance_tiles),
        over.get("real_equivariance_batch", args.real_equivariance_batch),
        learn=bool(learn), onthefly=bool(over.get("forward_onthefly", args.forward_onthefly)))
    real_equivariance_ramp = _real_equivariance_ramp(
        over.get("real_equivariance_ramp", args.real_equivariance_ramp))
    if real_equivariance_ramp and not real_equivariance:
        print("✗ real_equivariance_ramp needs a real_equivariance")
        raise SystemExit(2)
    real_equivariance_mask = _real_equivariance_mask(
        over.get("real_equivariance_mask", args.real_equivariance_mask))
    if real_equivariance_mask is not None and not real_equivariance:
        print("✗ real_equivariance_mask needs a real_equivariance")
        raise SystemExit(2)
    lupton = _flag(over.get("lupton_loss", args.lupton_loss), "lupton_loss")
    brightness = _flag(over.get("brightness_consistency", args.brightness_consistency),
                       "brightness_consistency")
    if (lupton or brightness) and not learn:
        print("✗ lupton_loss and brightness_consistency need a learned output knee "
              "(a member that outputs electrons)")
        raise SystemExit(2)
    if lupton and (over.get("loss_knees", args.loss_knees)
                   or over.get("loss_floor", args.loss_floor)
                   or over.get("knee_tilt", args.knee_tilt)
                   or over.get("loss_knee_weights", args.loss_knee_weights)):
        print("✗ lupton_loss replaces the knee grid: no loss_knees, loss_floor, knee_tilt or "
              "loss_knee_weights with it")
        raise SystemExit(2)
    try:
        galaxy_blur_prob, galaxy_blur_fwhm_max = validate_galaxy_blur(
            over.get("galaxy_blur_prob", args.galaxy_blur_prob),
            over.get("galaxy_blur_fwhm_max", args.galaxy_blur_fwhm_max))
    except (TypeError, ValueError) as exc:
        print(f"✗ {exc}")
        raise SystemExit(2) from exc
    try:
        galaxy_flux_scale_prob = validate_galaxy_flux_scale(
            over.get("galaxy_flux_scale_prob", args.galaxy_flux_scale_prob))
    except (TypeError, ValueError) as exc:
        print(f"✗ {exc}")
        raise SystemExit(2) from exc
    if galaxy_flux_scale_prob and not bool(over.get("forward_onthefly", args.forward_onthefly)):
        print("✗ galaxy_flux_scale_prob needs the live (on-the-fly) forward model")
        raise SystemExit(2)
    try:
        smooth_light_prob = validate_smooth_light(
            over.get("smooth_light_prob", args.smooth_light_prob))
    except (TypeError, ValueError) as exc:
        print(f"✗ {exc}")
        raise SystemExit(2) from exc
    if smooth_light_prob and not bool(over.get("forward_onthefly", args.forward_onthefly)):
        print("✗ smooth_light_prob needs the live (on-the-fly) forward model")
        raise SystemExit(2)
    try:
        artefacts = nisp_artefacts.validate_mode(over.get("nisp_artefacts", args.nisp_artefacts))
    except ValueError as exc:
        print(f"✗ {exc}")
        raise SystemExit(2) from exc
    if artefacts != "off" and not bool(over.get("forward_onthefly", args.forward_onthefly)):
        print("✗ nisp_artefacts needs the live (on-the-fly) forward model")
        raise SystemExit(2)
    blank_pixels = over.get("blank_pixels", args.blank_pixels) or "off"
    if blank_pixels not in blank_pixel_releases() + ("off",):
        print(f"✗ blank_pixels must be one of {blank_pixel_releases()} or 'off', got {blank_pixels!r}")
        raise SystemExit(2)
    if galaxy_blur_prob and not bool(over.get("forward_onthefly", args.forward_onthefly)):
        print("✗ galaxy_blur_prob needs the live (on-the-fly) forward model")
        raise SystemExit(2)
    try:
        bright_stars = canonical_bright_star_recipe(
            over.get("bright_stars", args.bright_stars),
            default_cap=Config.TRAIN_INFIELD_BRIGHT_MAG_MIN)
    except ValueError as exc:
        print(f"✗ {exc}")
        raise SystemExit(2) from exc
    if bright_stars != "off" and not bool(over.get("forward_onthefly", args.forward_onthefly)):
        print("✗ bright_stars needs the live (on-the-fly) forward model")
        raise SystemExit(2)
    if "trails" in bright_stars.split(",") and blank_pixels == "off":
        print("✗ bright_stars trails need --blank-pixels (a release)")
        raise SystemExit(2)
    if brightness and not bool(over.get("forward_onthefly", args.forward_onthefly)):
        print("✗ brightness_consistency needs the live (on-the-fly) forward model")
        raise SystemExit(2)
    if not 0.0 <= saturation_mask_prob <= \
            Config.TRAIN_SATURATION_MASK_PROB_MAX:
        print("✗ saturation_mask_prob must be in [0, "
              f"{Config.TRAIN_SATURATION_MASK_PROB_MAX:g}]")
        raise SystemExit(2)
    return {"loss_norm": str(over.get("loss", args.loss)),
            "asinh_knee": (float(knee) if knee not in (None, "", 0) else None),
            "asinh_knees": knees,
            "output_knee": output_knee,
            "learn_output_knee": learn,
            "knee_loss": str(over.get("knee_loss", args.knee_loss)),
            "loss_knees": _loss_knees(over.get("loss_knees", args.loss_knees), knees),
            "loss_floor": _loss_floor(over.get("loss_floor", args.loss_floor)),
            "knee_tilt": _knee_tilt(over.get("knee_tilt", args.knee_tilt)),
            "loss_knee_weights": _loss_knee_weights(
                over.get("loss_knee_weights", args.loss_knee_weights),
                _loss_knees(over.get("loss_knees", args.loss_knees), knees) or knees),
            "lupton": lupton,
            "brightness_consistency": brightness,
            "noise_texture_jitter": _flag(over.get("noise_texture_jitter", args.noise_texture_jitter),
                                          "noise_texture_jitter"),
            "galaxy_blur_prob": galaxy_blur_prob,
            "galaxy_blur_fwhm_max": galaxy_blur_fwhm_max,
            "galaxy_flux_scale_prob": galaxy_flux_scale_prob,
            "smooth_light_prob": smooth_light_prob,
            "nisp_artefacts": artefacts,
            "blank_pixels": str(blank_pixels),
            "bright_stars": bright_stars,
            "isotropy_penalty": isotropy_penalty,
            "isotropy_knee": isotropy_knee,
            "isotropy_scales": isotropy_scales,
            "isotropy_per_batch": isotropy_per_batch,
            "isotropy_tolerance": isotropy_tolerance,
            "real_equivariance": real_equivariance,
            "real_equivariance_tiles": real_equivariance_tiles,
            "real_equivariance_batch": real_equivariance_batch,
            "real_equivariance_ramp": real_equivariance_ramp,
            "real_equivariance_mask": real_equivariance_mask,
            "noise_aug": float(over.get("noise_aug", args.noise_aug)),
            "bootstrap": boot if 0.0 < boot < 1.0 else None,
            "forward_onthefly": bool(over.get("forward_onthefly",
                                              args.forward_onthefly)),
            "psf_subset": subset if subset > 0 else None,
            "crops_per_field": int(over.get(
                "crops_per_field", args.crops_per_field,
            ) or DEFAULT_CROPS_PER_FIELD),
            "hr_crop_size": int(over.get("hr_crop_size",
                                          args.hr_crop_size)),
            "psf_warp_prob": float(over.get("psf_warp_prob",
                                              args.psf_warp_prob)),
            "psf_warp_alpha_max": float(over.get("psf_warp_alpha_max",
                                                   args.psf_warp_alpha_max)),
            "psf_warp_sigma": float(over.get("psf_warp_sigma",
                                               args.psf_warp_sigma)),
            "saturation_mask_prob": saturation_mask_prob,
            "target_fwhm_arcsec": target_fwhm_arcsec,
            "icnr": bool(over.get("icnr", args.icnr)),
            "starless": bool(over.get("starless", args.starless)),
            **speedups}


def _read_origin(member_dir: str) -> dict:
    """A member's ``origin.json``; ``{}`` for legacy members without one."""
    path = os.path.join(member_dir, "origin.json")
    try:
        with open(path, encoding="utf-8") as handle:
            origin = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"✗ cannot read {path}: {exc}")
        raise SystemExit(2) from exc
    if not isinstance(origin, dict):
        print(f"✗ {path} must contain a JSON object")
        raise SystemExit(2)
    return origin


def _continue_identity(name: str, member_dir: str, diversity: dict,
                       override: dict) -> dict:
    """The recorded knobs that define what a resumed member is learning.

    Continue specs start from run-wide flags, and the WebUI continue form sends
    only step counts, so flag defaults would otherwise retrain an L2 member as
    L1, a starfull member as a star eraser, or change its target blur. The
    member's ``origin.json`` wins for all three. A per-member ``--member-spec``
    loss may still change the loss on purpose; the star regime never changes,
    exactly as in fork mode. Legacy members without a recorded regime are
    starfull. A member created with XLA or bfloat16 steps keeps them.
    """
    origin = _read_origin(member_dir)
    identity: dict = {"starless": bool(origin.get("starless", False))}
    if "loss" not in override and origin.get("loss_norm") is not None:
        loss = str(origin["loss_norm"])
        if loss not in LOSS_NAMES:
            print(f"✗ {name}: recorded loss {loss!r} is no longer supported; "
                  "choose one with --member-spec '[{\"loss\": ...}]'")
            raise SystemExit(2)
        identity["loss_norm"] = loss
    if origin.get("target_psf_fwhm_arcsec") is not None:
        identity["target_fwhm_arcsec"] = validate_target_fwhm_arcsec(
            origin["target_psf_fwhm_arcsec"])
    if origin.get("asinh_knees") and "knee_loss" not in override:
        identity["knee_loss"] = str(origin.get("knee_loss") or "plain")
    if origin.get("loss_knees") and "loss_knees" not in override:
        identity["loss_knees"] = tuple(float(q) for q in origin["loss_knees"])
    if origin.get("loss_floor") and "loss_floor" not in override:
        identity["loss_floor"] = float(origin["loss_floor"])
    if origin.get("knee_tilt") and "knee_tilt" not in override:
        identity["knee_tilt"] = float(origin["knee_tilt"])
    if origin.get("loss_knee_weights") and "loss_knee_weights" not in override:
        identity["loss_knee_weights"] = tuple(float(w) for w in origin["loss_knee_weights"])
    if origin.get("lupton_loss") is True and "lupton_loss" not in override:
        identity["lupton"] = True
    if origin.get("brightness_consistency") is True and "brightness_consistency" not in override:
        identity["brightness_consistency"] = True
    if origin.get("noise_texture_jitter") is True and "noise_texture_jitter" not in override:
        identity["noise_texture_jitter"] = True
    if origin.get("galaxy_blur_prob"):
        if "galaxy_blur_prob" not in override:
            identity["galaxy_blur_prob"] = float(origin["galaxy_blur_prob"])
        if "galaxy_blur_fwhm_max" not in override and origin.get("galaxy_blur_fwhm_max"):
            identity["galaxy_blur_fwhm_max"] = float(origin["galaxy_blur_fwhm_max"])
    if origin.get("galaxy_flux_scale_prob") and "galaxy_flux_scale_prob" not in override:
        identity["galaxy_flux_scale_prob"] = float(origin["galaxy_flux_scale_prob"])
    if origin.get("smooth_light_prob") and "smooth_light_prob" not in override:
        identity["smooth_light_prob"] = float(origin["smooth_light_prob"])
    if "nisp_artefacts" not in override:
        # Members from before the artefact knob continue without it.
        identity["nisp_artefacts"] = str(origin.get("nisp_artefacts") or "off")
    if "blank_pixels" not in override:
        # A member trained before blank pixels existed has no entry: it
        # continues without them, whatever today's default.
        identity["blank_pixels"] = str(origin.get("blank_pixels") or "off")
    if "bright_stars" not in override:
        # Members from before the bright-star recipe continue without it.
        identity["bright_stars"] = str(origin.get("bright_stars") or "off")
    if origin.get("isotropy_penalty") and "isotropy_penalty" not in override:
        identity["isotropy_penalty"] = float(origin["isotropy_penalty"])
    if origin.get("isotropy_penalty"):
        # Knee and scales stay the member's even when a spec re-weights the penalty.
        if "isotropy_knee" not in override and origin.get("isotropy_knee"):
            identity["isotropy_knee"] = float(origin["isotropy_knee"])
        if "isotropy_scales" not in override:
            # Members from before the scales were recorded scored 3-21 px.
            identity["isotropy_scales"] = (_isotropy_scales(origin["isotropy_scales"])
                                           if origin.get("isotropy_scales") else LEGACY_ISOTROPY_SCALES)
        if "isotropy_per_batch" not in override and origin.get("isotropy_per_batch") is True:
            identity["isotropy_per_batch"] = True
        if "isotropy_tolerance" not in override and origin.get("isotropy_tolerance") is not None:
            identity["isotropy_tolerance"] = float(origin["isotropy_tolerance"])
    if origin.get("real_equivariance"):
        for key, cast in (("real_equivariance", float), ("real_equivariance_tiles", str),
                          ("real_equivariance_batch", int)):
            if key not in override and origin.get(key) is not None:
                identity[key] = cast(origin[key])
        if "real_equivariance_ramp" not in override and origin.get("real_equivariance_ramp"):
            identity["real_equivariance_ramp"] = tuple(
                float(v) for v in origin["real_equivariance_ramp"])
        if "real_equivariance_mask" not in override:
            # A member recorded before the mask (11-25) ran unmasked.
            identity["real_equivariance_mask"] = tuple(
                int(v) for v in (origin.get("real_equivariance_mask") or (0, 0)))
    # A member created with faster steps keeps them (a member-spec xla/bf16
    # false turns one off).
    for key, field in (("xla", "jit_compile"), ("bf16", "mixed_precision")):
        if key not in override and origin.get(field) is True:
            identity[field] = True
    for key, kept in identity.items():
        if diversity.get(key) != kept:
            print(f"  ↺ {name}: keeping recorded {key}={kept!r} "
                  f"(run-wide value was {diversity.get(key)!r})")
    return identity


def build_specs(args, base: str) -> list[MemberTrainSpec]:
    """CLI args → the run's :class:`MemberTrainSpec` list (mode-dispatched)."""
    base_seed = (int.from_bytes(os.urandom(4), "little")
                 if args.base_seed < 0 else int(args.base_seed))

    if args.mode == "continue":
        names = [n.strip() for n in args.members.split(",") if n.strip()]
        if not names:
            print("✗ --mode continue needs --members")
            raise SystemExit(2)
        target = (int(args.target_steps)
                  if args.target_steps is not None else None)
        extra = (50_000 if args.extra_steps is None
                 else int(args.extra_steps))
        if target is not None and target <= 0:
            print("✗ --target-steps must be positive")
            raise SystemExit(2)
        if target is None and extra <= 0:
            print("✗ --extra-steps must be positive")
            raise SystemExit(2)
        array_index = _array_index(args, len(names))
        all_names = names
        overrides = _member_overrides(args, len(all_names))
        selected = range(len(all_names)) if array_index is None else [array_index]
        specs = []
        for i in selected:
            name = all_names[i]
            d = os.path.join(base, name)
            cur = checkpoint_step(d) if _has_ckpt(d) else None
            if cur is None:
                print(f"✗ {name}: no checkpoint to continue from in {d}")
                raise SystemExit(2)
            if target is not None and cur >= target:
                print(f"  ✓ {name}: already at step {cur:,} "
                      f"(target {target:,}); nothing to train")
                continue
            run_steps = target - cur if target is not None else extra
            absolute_target = target if target is not None else cur + extra
            diversity = _diversity_kwargs(args, overrides[i])
            diversity.update(
                _continue_identity(name, d, diversity, overrides[i]))
            specs.append(MemberTrainSpec(
                name=name, seed=int(overrides[i].get("seed", base_seed + i)),
                op="continue",
                target_steps=absolute_target,
                run_steps=run_steps,
                **diversity))
        return specs

    k = int(args.count or (1 if args.mode == "fork" else 5))
    array_index = _array_index(args, k)
    init_from = forked_from = None
    fork_starless = None
    if args.mode == "fork":
        if not args.fork_from:
            print("✗ --mode fork needs --fork-from")
            raise SystemExit(2)
        source_member = os.path.join(base, args.fork_from)
        src = source_member
        if args.fork_track == "loss":
            src = os.path.join(src, "loss_best")
        if not _has_ckpt(src):
            print(f"✗ fork source has no checkpoint: {src}")
            raise SystemExit(2)
        init_from = src
        forked_from = f"{args.fork_from}·{args.fork_track}"
        # Regime is a property of the task the source model learned, just like
        # its architecture and input normalization. A fork may change its loss
        # or training distribution, but must not silently turn a starfull model
        # into a star eraser (or vice versa) because the form default differed.
        fork_starless = member_is_starless(source_member)
    if array_index is None:
        names_with_indices = list(enumerate(_fresh_names(args, base, k)))
    else:
        wanted = [n.strip() for n in args.member_names.split(",") if n.strip()]
        if len(wanted) != k or len(set(wanted)) != k:
            print("✗ array add/fork requires one unique --member-name per task")
            raise SystemExit(2)
        name = _claim_fresh_name(
            base, wanted[array_index], reserved=wanted,
        )
        names_with_indices = [(array_index, name)]
    overrides = _member_overrides(args, k)
    # Depth applies to ADD only: a fork inherits its source's depth (weights
    # are copied verbatim), and continue is dictated by the existing ckpt.
    specs = []
    for i, n in names_with_indices:
        over = overrides[i]
        blocks = (int(over.get("num_res_blocks", args.num_res_blocks))
                  if args.mode == "add" else None)
        diversity = _diversity_kwargs(args, over)
        if fork_starless is not None:
            diversity["starless"] = fork_starless
        specs.append(MemberTrainSpec(
            name=n, seed=int(over.get("seed", base_seed + i)), op=args.mode,
            target_steps=int(args.steps), run_steps=int(args.steps),
            init_from=init_from, forked_from=forked_from,
            num_res_blocks=blocks,
            **diversity))
    return specs


def required_record_names(specs) -> list[str]:
    """The TFRecord basenames this run actually reads.

    ``clean_train`` is the training target (and, on-the-fly, the scene the
    live forward model consumes); the validate pair feeds the metric stream
    for every member. ``dirty_train`` is only read by RECORD-mode members —
    an ``--onthefly-train`` generation deliberately doesn't produce it (the
    train split is clean-only), so an all-on-the-fly run must not demand it.
    Starfull members validate against ``hr_validate``; record-mode starfull
    members also train against ``hr_train``.
    """
    names = ["clean_train", "dirty_validate", "clean_validate"]
    if any(not s.forward_onthefly for s in specs):
        names.insert(0, "dirty_train")
    if any(not s.starless for s in specs):
        names.append("hr_validate")
        if any(not s.starless and not s.forward_onthefly for s in specs):
            names.append("hr_train")
    return names


def _load_json_object_arg(
    inline_json: str,
    file_path: str,
    *,
    label: str,
) -> dict | None:
    """Resolve one mutually-exclusive inline/file JSON object argument."""
    inline = str(inline_json or "").strip()
    path = str(file_path or "").strip()
    if inline and path:
        raise ValueError(f"{label} JSON and file are mutually exclusive")
    if path:
        try:
            with open(path, encoding="utf-8") as handle:
                inline = handle.read().strip()
        except OSError as exc:
            raise ValueError(f"could not read {label} file {path!r}") from exc
    if not inline:
        return None
    try:
        payload = json.loads(inline)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _find_noise_model(value) -> str | None:
    """Find the ``noise_model`` identity anywhere in a config snapshot."""
    if isinstance(value, dict):
        direct = value.get("noise_model")
        if isinstance(direct, str) and direct:
            return direct
        values = value.values()
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return None
    for nested in values:
        found = _find_noise_model(nested)
        if found:
            return found
    return None


def _record_noise_model(path: str) -> str | None:
    """The noise model that generated a TFRecord, read from its provenance."""
    try:
        image = next(iter(ImageSet.read(path, num_images=1)))
        stamp = image.prov_stamp()
        if stamp is None or stamp.produced_by is None:
            return None
        process = default_store().get_or_none(stamp.produced_by)
    except Exception as exc:  # noqa: BLE001 - reported; callers fail closed
        print(f"  ⚠ cannot read noise-model provenance of {path}: {exc}")
        return None
    config = getattr(process, "config", None)
    return _find_noise_model(getattr(config, "fields", None))


def _require_current_validation_noise_model(specs, validation_path: str) -> None:
    """On-the-fly training must validate on records with the same noise model."""
    if not any(spec.forward_onthefly for spec in specs):
        return
    observed = _record_noise_model(validation_path)
    if observed != Config.NOISE_MODEL:
        raise ValueError(
            "dirty_validate was generated with noise model "
            f"{observed or 'unrecorded'}, but on-the-fly training uses "
            f"{Config.NOISE_MODEL}; regenerate the validation split"
        )


def _require_matching_record_noise_models(
    specs, training_path: str, validation_path: str,
) -> None:
    """Record-mode training and validation records must share a noise model."""
    if not any(not spec.forward_onthefly for spec in specs):
        return
    training = _record_noise_model(training_path)
    validation = _record_noise_model(validation_path)
    if training != validation:
        raise ValueError(
            "dirty_train and dirty_validate use different noise models "
            f"({training or 'unrecorded'} versus {validation or 'unrecorded'}); "
            "regenerate both record splits"
        )


def main() -> int:
    args = parse_args()
    base = args.base_dir or _default_base_dir()
    specs = build_specs(args, base)
    if not specs:
        print("✓ selected members are already at or beyond the requested "
              "target; nothing to train")
        return 0
    lr = tfrecord_path(args.records_dir, "dirty_train")
    hr = tfrecord_path(args.records_dir, "clean_train")
    needed = required_record_names(specs)
    missing = [n for n in needed
               if not os.path.exists(tfrecord_path(args.records_dir, n))]
    if missing:
        print(f"✗ training records missing in {args.records_dir}: "
              + ", ".join(missing) + ". Generate them first."
              + ("" if "dirty_train" in needed else
                 " (dirty_train is NOT required — every member trains "
                 "on-the-fly.)"))
        return 2
    label = {
        "add": f"add {len(specs)} member(s)",
        "continue": "continue " + ",".join(s.name for s in specs),
        "fork": f"fork {args.fork_from}·{args.fork_track} → "
                + ",".join(s.name for s in specs),
    }[args.mode]
    print(f"Ensemble training ({label}) → {base}")
    for s in specs:
        knobs = f" loss={s.loss_norm}"
        if s.target_fwhm_arcsec:
            knobs += f" target_psf_fwhm={s.target_fwhm_arcsec:g}\""
        if s.asinh_knee is not None:
            knobs += f" asinh_knee={s.asinh_knee:g}e"
        if s.asinh_knees:
            knobs += (" asinh_knees=" + ",".join(f"{q:g}" for q in s.asinh_knees)
                      + f"e knee_loss={s.knee_loss}")
            if s.loss_knees:
                knobs += " loss_knees=" + ",".join(f"{q:g}" for q in s.loss_knees) + "e"
            if s.loss_floor:
                knobs += f" loss_floor={s.loss_floor:g}σ"
            if s.knee_tilt:
                knobs += f" knee_tilt={s.knee_tilt:+g}"
            if s.loss_knee_weights:
                knobs += " loss_knee_weights=" + ",".join(f"{w:g}" for w in s.loss_knee_weights)
            if s.lupton:
                knobs += " lupton_loss"
            if s.brightness_consistency:
                knobs += " brightness_consistency"
            if s.output_knee is not None:
                knobs += f" output_knee={s.output_knee:g}e"
                if s.learn_output_knee:
                    knobs += " (learned)"
        if s.noise_aug:
            knobs += f" noise_aug={s.noise_aug:g}"
        if s.noise_texture_jitter:
            knobs += " noise_texture=jittered"
        if s.galaxy_blur_prob:
            knobs += f" galaxy_blur=p{s.galaxy_blur_prob:g}/fwhm<={s.galaxy_blur_fwhm_max:g}\""
        if s.galaxy_flux_scale_prob:
            knobs += f" galaxy_flux_scale=p{s.galaxy_flux_scale_prob:g}"
        if s.smooth_light_prob:
            knobs += f" smooth_light=p{s.smooth_light_prob:g}"
        if s.nisp_artefacts != "off":
            knobs += f" nisp_artefacts={s.nisp_artefacts}"
        if s.forward_onthefly:
            knobs += f" blank_pixels={s.blank_pixels}"
            if s.bright_stars != "off":
                knobs += f" bright_stars={s.bright_stars}"
        if s.isotropy_penalty:
            knobs += (f" isotropy={s.isotropy_penalty:g}"
                      f"@{s.isotropy_knee or DEFAULT_ISOTROPY_KNEE_E:g}e"
                      " scales=" + ",".join(f"{w:g}:{a:g}:{b:g}:{c:g}" for w, a, b, c in
                                             (s.isotropy_scales or DEFAULT_ISOTROPY_SCALES))
                      + (" per-batch" if s.isotropy_per_batch else "")
                      + (f" tolerance={s.isotropy_tolerance:g}" if s.isotropy_tolerance is not None else ""))
        if s.real_equivariance:
            knobs += (f" real_equivariance={s.real_equivariance:g}"
                      f"({os.path.basename(str(s.real_equivariance_tiles))}"
                      + (f", {s.real_equivariance_batch}/step" if s.real_equivariance_batch else "")
                      + (", ramp {:g}→{:g}".format(*s.real_equivariance_ramp)
                         if s.real_equivariance_ramp else "")
                      + (", mask {}/{} px".format(*s.real_equivariance_mask)
                         if s.real_equivariance_mask is not None else "")
                      + ")")
        if s.bootstrap:
            knobs += f" bootstrap={s.bootstrap:g}"
        if s.forward_onthefly:
            knobs += (f" forward=onthefly(psf_subset={s.psf_subset or 'dflt'},"
                      f" {s.crops_per_field} crops/field, "
                      f"warp=p{s.psf_warp_prob:g}/a{s.psf_warp_alpha_max:g}/"
                      f"s{s.psf_warp_sigma:g} · "
                      f"dark-core=p{s.saturation_mask_prob:g})")
        if s.icnr:
            knobs += " icnr" + ("" if s.op == "add"
                                else "(ignored: not an add)")
        if s.jit_compile:
            knobs += " xla"
        if s.mixed_precision:
            knobs += " bf16"
        print(f"  · {s.name}: seed={s.seed} target_steps={s.target_steps}"
              + knobs
              + (f" init_from={s.init_from}" if s.init_from else ""))

    # Structured progress for the WebUI (no terminal for tqdm under SLURM).
    # One cumulative bar across all specs' run_steps.
    reporter = Reporter.from_env()
    reporter.set_stage(f"ensemble: {label}")
    # Sample CPU + GPU utilisation every 10 s into the events stream so the job
    # log records gpu_util_mean/peak (the "GPU util" column). Daemon thread;
    # stopped when this member (or direct-CLI member sequence) is done.
    sampler = ResourceSampler(reporter).start()

    # Stage the hot train + validate records onto node-local scratch (fast NVMe,
    # no shared-netscratch contention — the input-pipeline stall behind the
    # 48s-vs-100s/1000-step variance). Best-effort: falls back to the original
    # dir if local scratch is missing/too small.
    def _stage_log(m: str) -> None:
        print(m)
        if m.lstrip().startswith("⚠"):      # surface staging fallbacks to the WebUI
            reporter.warn(m.strip())

    records_dir = stage_records(
        args.records_dir,
        needed,
        on_log=_stage_log,
    )
    staged = records_dir != args.records_dir
    lr = tfrecord_path(records_dir, "dirty_train")
    hr = tfrecord_path(records_dir, "clean_train")

    total = sum(max(1, s.run_steps) for s in specs)
    done_specs = [0]                            # specs finished so far

    def _done_before() -> int:
        return sum(max(1, s.run_steps) for s in specs[:done_specs[0]])

    def _spec_progress(s_local: int) -> int:
        # ``s_local`` is the member-local ABSOLUTE step from the trainer; a
        # continue spec only contributes its extra steps to the bar.
        spec = specs[min(done_specs[0], len(specs) - 1)]
        return _done_before() + max(0, s_local
                                    - (spec.target_steps - spec.run_steps))

    def _step_cb(s: int, _t: int) -> None:
        spec = specs[min(done_specs[0], len(specs) - 1)]
        reporter.set_step(_spec_progress(s), total,
                          f"{spec.name} ({done_specs[0] + 1}/{len(specs)}) "
                          f"· step {s}")

    def _eval_cb(row: dict) -> None:
        # Forward per-member eval metrics to the WebUI's structured stream as
        # ONE cumulative curve: offset by the specs already finished so the
        # validation history is continuous across members (the trainer only
        # knows its own member-local step). Tag the member for the UI.
        cum = dict(row)
        if cum.get("step") is not None:
            cum["step"] = _spec_progress(int(cum["step"]))
        cum["total"] = total
        cum["member"] = done_specs[0] + 1
        reporter.metric(cum)

    def _warn_cb(msg: str) -> None:
        # Surface restore/resume notices, gradient-spike rollbacks and LR
        # halvings (which otherwise only reached stdout) to the WebUI.
        spec = specs[min(done_specs[0], len(specs) - 1)]
        reporter.warn(f"{spec.name}: {msg}")

    def _on_member(i: int, n: int, _m) -> None:
        done_specs[0] = i                       # ``i`` is 1-indexed (specs done)
        print(f"\n=== {specs[i - 1].name} done ({i}/{n}) ===\n")
        reporter.set_step(_done_before(), total, f"{specs[i - 1].name} done")

    # Build the training handle WITHOUT discovering existing members:
    # train_members() resets self._models on entry and only constructs the
    # members it is told to train, so restoring every active checkpoint here
    # (the ctor's default) is pure waste — tens of GPU checkpoint loads that
    # are immediately discarded. This handle is used only to train.
    ens = EnsembleModel(base, scale=Config.DEFAULT_REBIN_FACTOR,
                        num_res_blocks=args.num_res_blocks, _models=[])
    try:
        star_prior_payload = _load_json_object_arg(
            args.star_prior_json,
            args.star_prior_file,
            label="stellar prior",
        )
    except ValueError as exc:
        print(f"✗ {exc}")
        return 2
    if (
        star_prior_payload is None
        and any(spec.forward_onthefly for spec in specs)
    ):
        print(
            "✗ on-the-fly training requires the active empirical stellar "
            "prior via --star-prior-json/--star-prior-file"
        )
        return 2
    try:
        _require_current_validation_noise_model(
            specs,
            tfrecord_path(args.records_dir, "dirty_validate"),
        )
        _require_matching_record_noise_models(
            specs,
            tfrecord_path(args.records_dir, "dirty_train"),
            tfrecord_path(args.records_dir, "dirty_validate"),
        )
    except ValueError as exc:
        print(f"✗ {exc}")
        return 2
    try:
        ens.train_members(
            lr, hr, specs,
            batch_size=args.batch_size,
            evaluate_every=args.evaluate_every,
            milestones=_milestones(args.milestones, args.evaluate_every),
            step_callback=_step_cb, eval_callback=_eval_cb, warn_callback=_warn_cb,
            on_member=_on_member,
            # LR schedule + plateau guard (forwarded to each member's Model.train).
            lr_peak=args.lr_peak, lr_final=args.lr_final,
            lr_warmup_steps=args.lr_warmup_steps,
            plateau_lr_enabled=bool(args.plateau_lr_enabled),
            plateau_lr_factor=args.plateau_lr_factor,
            plateau_lr_patience=args.plateau_lr_patience,
            plateau_lr_min_delta=args.plateau_lr_min_delta,
            plateau_lr_min_delta_rel=args.plateau_lr_min_delta_rel,
            plateau_lr_cooldown=args.plateau_lr_cooldown,
            plateau_lr_min_lr=args.plateau_lr_min_lr,
            plateau_lr_metric=args.plateau_lr_metric,
            plateau_rollback_min_gap=args.plateau_rollback_min_gap,
            plateau_lr_recovery=bool(args.plateau_lr_recovery),
            star_prior_payload=star_prior_payload,
        )

        reporter.set_step(total, total, "ensemble training complete")
    finally:
        sampler.stop()
        if staged:                          # remove the node-local staged copy
            shutil.rmtree(records_dir, ignore_errors=True)
    print("\n✓ Ensemble training complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
