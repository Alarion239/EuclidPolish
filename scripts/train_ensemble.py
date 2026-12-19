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
import os
import shutil
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.config import Config  # noqa: E402
from euclid_polish.ensemble import EnsembleModel, MemberTrainSpec, TrainingDiverged  # noqa: E402
from euclid_polish.image.tfio import tfrecord_path  # noqa: E402
from euclid_polish.observability import Reporter, ResourceSampler  # noqa: E402
from euclid_polish.sky.observation import nisp_artefacts  # noqa: E402
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases  # noqa: E402
from euclid_polish.training.forward_onthefly import (  # noqa: E402
    DEFAULT_CROPS_PER_FIELD,
    DEFAULT_ONTHEFLY_HR_CROP_SIZE,
)
from euclid_polish.training.loss_names import KNEE_LOSS_MODES, LOSS_NAMES  # noqa: E402
from euclid_polish.training.members import (  # noqa: E402, F401  (tests import the names main() does not use)
    _continue_identity,
    _find_noise_model,
    _load_json_object_arg,
    _milestones,
    _require_current_validation_noise_model,
    _require_matching_record_noise_models,
    build_specs,
    required_record_names,
)
from euclid_polish.training.models.output_knee import DEFAULT_INIT_KNEE_E  # noqa: E402
from euclid_polish.training.recipe import (  # noqa: E402
    DEFAULT_ISOTROPY_KNEE_E,
    DEFAULT_ISOTROPY_SCALES,
    DEFAULT_ISOTROPY_TOLERANCE,
)
from euclid_polish.training.staging import stage_records  # noqa: E402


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


class _Progress:
    """Reports the run as one bar over the steps of all its jobs, and one validation curve.

    A trainer only knows the steps of its own member; this adds those of the jobs before it.
    """

    def __init__(self, reporter: Reporter, specs: list[MemberTrainSpec]) -> None:
        self.reporter = reporter
        self.specs = specs
        self.total = sum(max(1, spec.run_steps) for spec in specs)
        self.finished = 0

    @property
    def _current(self) -> MemberTrainSpec:
        return self.specs[min(self.finished, len(self.specs) - 1)]

    def _before(self) -> int:
        return sum(max(1, spec.run_steps) for spec in self.specs[:self.finished])

    def _cumulative(self, step: int) -> int:
        """Steps of the run at ``step`` of the current member; a continued one had some before the run."""
        return self._before() + max(0, step - (self._current.target_steps - self._current.run_steps))

    def on_step(self, step: int, _total: int) -> None:
        self.reporter.set_step(self._cumulative(step), self.total,
                               f"{self._current.name} ({self.finished + 1}/{len(self.specs)}) · step {step}")

    def on_eval(self, row: dict) -> None:
        metrics = {**row, "total": self.total, "member": self.finished + 1}
        if metrics.get("step") is not None:
            metrics["step"] = self._cumulative(int(metrics["step"]))
        self.reporter.metric(metrics)

    def on_warning(self, message: str) -> None:
        self.reporter.warn(f"{self._current.name}: {message}")

    def on_member(self, i: int, n: int, _model: object) -> None:
        self._close(i, n, "done")

    def on_diverged(self, i: int, n: int, step: int) -> None:
        spec = self.specs[i - 1]
        self.reporter.warn(f"{spec.name}: training diverged and stopped at step {step:,} "
                           f"of {spec.target_steps:,}")
        self._close(i, n, f"DIVERGED at step {step:,} of {spec.target_steps:,}")

    def _close(self, i: int, n: int, outcome: str) -> None:
        self.finished = i
        name = self.specs[i - 1].name
        print(f"\n=== {name} {outcome} ({i}/{n}) ===\n")
        self.reporter.set_step(self._before(), self.total, f"{name} {outcome}")


def _label(args: argparse.Namespace, specs: list[MemberTrainSpec]) -> str:
    names = ",".join(spec.name for spec in specs)
    if args.mode == "add":
        return f"add {len(specs)} member(s)"
    if args.mode == "continue":
        return f"continue {names}"
    return f"fork {args.fork_from}·{args.fork_track} → {names}"


def _check_records(args: argparse.Namespace, specs: list[MemberTrainSpec]) -> None:
    """Raise ``ValueError`` if the record files are missing or do not fit the jobs."""
    needed = required_record_names(specs)
    missing = [name for name in needed if not os.path.exists(tfrecord_path(args.records_dir, name))]
    if missing:
        hint = ("" if "dirty_train" in needed
                else " (dirty_train is NOT required — every member trains on-the-fly.)")
        raise ValueError(f"training records missing in {args.records_dir}: {', '.join(missing)}. "
                         f"Generate them first.{hint}")


def _check_noise_models(args: argparse.Namespace, specs: list[MemberTrainSpec]) -> None:
    """Raise ``ValueError`` if training and validation would see different noise."""
    validation = tfrecord_path(args.records_dir, "dirty_validate")
    _require_current_validation_noise_model(specs, validation)
    _require_matching_record_noise_models(specs, tfrecord_path(args.records_dir, "dirty_train"), validation)


def _star_prior(args: argparse.Namespace, specs: list[MemberTrainSpec]) -> dict | None:
    payload = _load_json_object_arg(args.star_prior_json, args.star_prior_file, label="stellar prior")
    if payload is None and any(spec.forward_onthefly for spec in specs):
        raise ValueError("on-the-fly training requires the active empirical stellar prior via "
                         "--star-prior-json/--star-prior-file")
    return payload


def _schedule(args: argparse.Namespace) -> dict:
    """The schedule settings of the run, by their names in the recipe."""
    names = ("evaluate_every", "lr_peak", "lr_final", "lr_warmup_steps", "plateau_lr_factor",
             "plateau_lr_patience", "plateau_lr_min_delta", "plateau_lr_min_delta_rel", "plateau_lr_cooldown",
             "plateau_lr_min_lr", "plateau_lr_metric", "plateau_rollback_min_gap")
    return {**{name: getattr(args, name) for name in names},
            "plateau_lr_enabled": bool(args.plateau_lr_enabled),
            "plateau_lr_recovery": bool(args.plateau_lr_recovery),
            "milestones": _milestones(args.milestones, args.evaluate_every)}


def main() -> int:
    """Train the members the arguments ask for; return the exit status.

    0: every member reached its last step. 1: at least one diverged. 2: the arguments or the records are not
    usable, and nothing was trained.
    """
    args = parse_args()
    base = args.base_dir or _default_base_dir()
    schedule = _schedule(args)
    specs = build_specs(args, base)
    if not specs:
        print("✓ selected members are already at or beyond the requested target; nothing to train")
        return 0
    try:
        _check_records(args, specs)
        star_prior = _star_prior(args, specs)
        _check_noise_models(args, specs)
    except ValueError as exc:
        print(f"✗ {exc}")
        return 2
    label = _label(args, specs)
    print(f"Ensemble training ({label}) → {base}")
    for spec in specs:
        print(f"  · {spec.describe()}")

    # A batch job has no terminal for a progress bar: the console reads this stream of events instead.
    reporter = Reporter.from_env()
    reporter.set_stage(f"ensemble: {label}")
    sampler = ResourceSampler(reporter).start()         # CPU and GPU use, for the console
    progress = _Progress(reporter, specs)

    def log_staging(message: str) -> None:
        print(message)
        if message.lstrip().startswith("⚠"):
            reporter.warn(message.strip())

    # Records on the node's own disk do not wait for the shared file system.
    records_dir = stage_records(args.records_dir, required_record_names(specs), on_log=log_staging)
    # ``_models=[]``: training needs none of the members that are already there, so none is loaded.
    ensemble = EnsembleModel(base, scale=Config.DEFAULT_REBIN_FACTOR, num_res_blocks=args.num_res_blocks,
                             _models=[])
    try:
        ensemble.train_members(
            tfrecord_path(records_dir, "dirty_train"), tfrecord_path(records_dir, "clean_train"), specs,
            batch_size=args.batch_size, on_member=progress.on_member, on_diverged=progress.on_diverged,
            step_callback=progress.on_step, eval_callback=progress.on_eval, warn_callback=progress.on_warning,
            star_prior_payload=star_prior, **schedule)
    except TrainingDiverged as exc:
        print(f"\n✗ {len(exc.stopped)} of {len(specs)} member(s) did not finish — {exc}. "
              "The checkpoints they had saved are kept.")
        return 1
    finally:
        sampler.stop()
        if records_dir != args.records_dir:
            shutil.rmtree(records_dir, ignore_errors=True)
    reporter.set_step(progress.total, progress.total, "ensemble training complete")
    print("\n✓ Ensemble training complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
