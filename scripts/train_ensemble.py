#!/usr/bin/env python
"""Train networks of the lab: add new ones, continue existing, or fork.

The flags describe one of two networks: POLISH with one knee (``--asinh-knee``), or EuclidPOLISH with several
(``--asinh-knees``, ``--learn-output-knee`` and ``--loss l2``).

Members live in ``<base-dir>/member_NN/`` and train on the same train/validate
TFRecords, each with a distinct seed (recorded in its provenance).  A WebUI
submission uses a SLURM array and this process trains exactly one selected
member; direct CLI use without ``--array-task`` may still train sequentially.

A new member is trained in one run, with every setting fixed at its start; the paper's network is
``TrainingRecipe.euclid_polish()`` (docs/production_training.md). ``origin.json`` records ``one_shot``: a
fork, and a member resumed with another plan, are not one-shot.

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
import json
import os
import shutil
import sys
from collections.abc import Collection, Sequence
from contextlib import nullcontext
from os import PathLike
from typing import Any, NoReturn

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.config import Config  # noqa: E402
from euclid_polish.image.tfio import tfrecord_path  # noqa: E402
from euclid_polish.io.tolerant import comma_list  # noqa: E402
from euclid_polish.observability import Reporter, ResourceSampler  # noqa: E402
from euclid_polish.settings import settings_context  # noqa: E402
from euclid_polish.sky.observation.bright_star_recipe import TRAIN_INFIELD_BRIGHT_MAG_MIN  # noqa: E402
from euclid_polish.training.kinds import (  # noqa: E402
    LOSSES,
    PLAIN_KNEE_LOSS,
    POLISH,
    RETIRED,
    RetiredError,
    loss_for,
)
from euclid_polish.training.recipe import UNRECORDED  # noqa: E402
from euclid_polish.training.settings import (  # noqa: E402
    DEFAULT_OUTPUT_KNEE_E,
    FACTS,
    GROUP_OF,
    TRAIN_GALAXY_FLUX_SCALE_RANGE,
    ScheduleSettings,
    setting_default,
    setting_help,
    setting_type,
)
from euclid_polish.training.smooth_light import TRAIN_SMOOTH_LIGHT_RE_ARCSEC  # noqa: E402
from euclid_polish_lab.ensemble import MemberTrainSpec, TrainingDiverged, train_members  # noqa: E402
from euclid_polish_lab.ensemble_registry import default_ensemble_dir  # noqa: E402
from euclid_polish_lab.training.members import (  # noqa: E402
    RunOptions,
    continued_run_settings,
    plan_members,
    release_new_members,
    report_changed_kernels,
    require_current_validation_noise_model,
    require_matching_held_out_clusters,
    require_matching_record_noise_models,
    require_matching_test_sources,
    require_usable_inputs,
    require_validation_of_the_live_observation,
    required_record_names,
)
from euclid_polish_lab.training.setting_text import (  # noqa: E402
    check_retired_text,
    member_entries,
    write_setting,
)
from euclid_polish_lab.training.staging import exit_on_sigterm, stage_records  # noqa: E402


def _setting(parser: argparse.ArgumentParser, flag: str, **spelling: Any) -> None:
    """Add the flag of one training setting, with the type, the default and the choices of the recipe.

    A setting that is true or false becomes a flag without a value, or one that takes 1 or 0, and a list stays
    text. ``spelling`` holds the help text, and a default that the command line writes in another way.
    """
    name = flag.removeprefix("--").replace("-", "_")
    kind = setting_type(name)
    options: dict[str, Any] = {"default": setting_default(name)}
    if FACTS[name].flag_takes_number:
        options = {"type": int, "default": int(setting_default(name))}
    elif kind is bool:
        options = {"action": "store_true"}
    elif kind is tuple:
        options = {"default": None}
    elif kind is not str:
        options["type"] = kind
    elif FACTS[name].choices:
        options["choices"] = FACTS[name].choices
    parser.add_argument(flag, **{**options, **spelling})


def _default(name: str) -> str:
    """The default of a setting, or what its ``None`` stands for, as the text of its flag."""
    default = setting_default(name)
    return write_setting(FACTS[name].stands_for if default is None else default)


def _loss(name: str) -> str:
    """Read ``--loss``."""
    try:
        return loss_for(POLISH, name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


class _Retired(argparse.Action):
    """A flag of a setting that is gone: it may only repeat the value that is left.

    A plain ``knee_loss`` stays in the arguments, because only the knees of a member decide about it.
    """

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        if self.metavar == "knee_loss" and values == PLAIN_KNEE_LOSS:
            namespace.knee_loss = values
            return
        try:
            check_retired_text(str(self.metavar), values)
        except RetiredError as error:
            parser.error(f"argument {option_string}: {error}")


def _add_retired_flags(p: argparse.ArgumentParser) -> None:
    """The flags of older command lines, which the help does not show."""
    for name in RETIRED:
        p.add_argument("--" + name.replace("_", "-"), action=_Retired, metavar=name, nargs="?", const=True,
                       dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=argparse.SUPPRESS)


# The flags stand in the order of the help text. A new setting needs none of these lines: _add_other_flags.

def _add_job_flags(p: argparse.ArgumentParser) -> None:
    """Which members to train, and for how long."""
    p.add_argument("--base-dir", default=None,
                   help="Ensemble root holding member_NN/ (default: "
                        "<ckpt parent>/ensemble).")
    p.add_argument("--records-dir", default=Config.RECORDS_DIR_V2)
    p.add_argument("--psf-dir", default=None,
                   help="Folder of the kernels and rotation pools of live training "
                        "(default: the folder euclid_psf_dir of the settings). Pools "
                        "with corrected wings are in a folder of their own.")
    p.add_argument("--allow-observation-mismatch", action="store_true",
                   help="Train even if the validation records say that they were "
                        "observed with other settings than live training uses; "
                        "the differences are printed.")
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
    _setting(p, "--steps")


def _add_data_flags(p: argparse.ArgumentParser) -> None:
    """The loss, and what the member sees: its share of the scenes and their live observation."""
    _setting(p, "--loss", default=loss_for(POLISH, None), type=_loss, choices=LOSSES[POLISH],
             help="Reconstruction loss on the asinh residuals: l1=MAE, "
                  f"l2=RMSE. Default {loss_for(POLISH, None)}. A network with --asinh-knees needs "
                  "l2, which it takes for every band at every knee and "
                  "combines with equal weight.")
    _setting(p, "--forward-onthefly",
             help="1/0 — train on the LIVE forward model instead of "
                  "the baked dirty records: each visit of a clean "
                  "field re-draws PSF (from the member's bagged "
                  "pre-rotated pool) + noise + artifacts on the FULL "
                  "field (out-of-crop stars contaminate crops exactly "
                  "as in a real exposure), then cuts crops-per-field "
                  "training crops. Needs clean_train records; dirty "
                  "records are ignored for training (validation "
                  "still uses them).")
    _setting(p, "--psf-subset", default=0,
             help="PSF bagging: each member draws its kernels from "
                  "this many source clusters of the pre-rotated pool "
                  "(subset keyed by the member's seed; different "
                  "members → different instrument-response bags). "
                  f"0 = default ({_default('psf_subset')}). Only with --forward-onthefly.")
    _setting(p, "--crops-per-field",
             help="On-the-fly mode: random crops cut per forward-"
                  "modelled field before the crop-level shuffle. "
                  f"Default: {_default('crops_per_field')}.")
    _setting(p, "--hr-crop-size",
             help="On-the-fly mode: HR side of each aligned training "
                  f"example. Default: {_default('hr_crop_size')} (128 LR), the nearest "
                  "scale-aligned half-side crop of a 510² field. Must "
                  "be divisible by the 2x scale.")
    _setting(p, "--psf-warp-prob",
             help="On-the-fly mode: probability that the shared "
                  "observation PSF receives an elastic warp. "
                  f"Default {_default('psf_warp_prob')}; "
                  "0 disables.")
    _setting(p, "--psf-warp-alpha-max",
             help="On-the-fly mode: upper bound for observation-PSF "
                  "elastic-warp alpha, sampled uniformly from [0,max] "
                  f"per exposure. Default {_default('psf_warp_alpha_max')}; the original POLISH took 20.")
    _setting(p, "--psf-warp-sigma",
             help="On-the-fly mode: Gaussian smoothing scale of the "
                  "warp displacement field in HR pixels. "
                  f"Default {_default('psf_warp_sigma')}, "
                  "matching polish-pub.")
    _setting(p, "--saturation-mask-prob",
             help="On-the-fly mode: probability that an above-well "
                  "source receives a dark rectangular core. Default "
                  f"{_default('saturation_mask_prob')}; maximum 0.5 so intact bright stars remain "
                  "common.")
    p.add_argument("--star-prior-json", default="",
                   help="JSON-encoded activated point-source prior for live "
                        "on-the-fly star magnitudes and colours.")
    p.add_argument("--star-prior-file", default="",
                   help="Path to the activated point-source prior JSON.")


def _add_knee_flags(p: argparse.ArgumentParser) -> None:
    """The knees of the stretch, and the floor of the loss over several knees."""
    _setting(p, "--asinh-knee",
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
    _setting(p, "--asinh-knees", default="",
             help="Comma-separated asinh knees in ELECTRONS for a "
                  "EuclidPOLISH member (e.g. 0.001,0.01,0.1,1,10,100,1000,10000): "
                  "the LR input is stretched at every knee and stacked on "
                  "the channel axis (4 bands x K knees), so the network "
                  "sees every brightness scale. Needs --learn-output-knee "
                  "and excludes --asinh-knee. ADD members only; "
                  "continue/fork read it from origin.json.")
    _setting(p, "--output-knee",
             help="With --learn-output-knee: where the output knee of "
                  f"every band starts (e⁻, default {DEFAULT_OUTPUT_KNEE_E:g}).")
    _setting(p, "--learn-output-knee",
             help="With --asinh-knees: learn the output knee during "
                  "training, one value per band, bounded to 0.01–10⁴ e⁻; "
                  "the member then outputs electrons. ADD members only; "
                  "continue/fork read it from the checkpoint. Member-"
                  "spec key: learn_output_knee (true/false).")
    _setting(p, "--loss-floor",
             help="EuclidPOLISH member: floor inside the loss stretch, "
                  "asinh((x + f)/k) on prediction and target, as a "
                  "fraction of each band's per-pixel sky scatter (1 = "
                  "the noise). Unbiased, unlike noise on the targets; "
                  "below f the loss stops rewarding sub-noise detail. "
                  "Member-spec key: loss_floor.")


def _add_scene_flags(p: argparse.ArgumentParser) -> None:
    """What the live forward model changes in a scene and its observation."""
    _setting(p, "--noise-texture-jitter",
             help="Live training: randomise the noise texture per scene "
                  "and band (dithered exposure count and a white share, "
                  "Config.NOISE_TEXTURE_JITTER_*), so the member cannot "
                  "fit one texture. Member-spec key: noise_texture_jitter.")
    _setting(p, "--galaxy-blur-prob",
             help="Live training: share of field visits whose clean GALAXY "
                  "light is smoothed by a Gaussian (FWHM ~ U(0, "
                  "--galaxy-blur-fwhm-max) arcsec, all bands) before the "
                  "stars are added and the field is observed; stars stay "
                  "sharp. 0 = off. Member-spec key: galaxy_blur_prob.")
    _setting(p, "--galaxy-flux-scale-prob",
             help="Live training: share of field visits whose clean GALAXY "
                  "light is multiplied by s ~ LogUniform"
                  f"{TRAIN_GALAXY_FLUX_SCALE_RANGE} before the stars are "
                  "added, so bright extended cores saturate and blank like "
                  "real bright nuclei; stars untouched. 0 = off. Member-spec "
                  "key: galaxy_flux_scale_prob.")
    _setting(p, "--smooth-light-prob",
             help="Live training: share of field visits that get a piece of a "
                  "large smooth Sersic galaxy (r_e ~ LogU"
                  f"{TRAIN_SMOOTH_LIGHT_RE_ARCSEC}\") in truth and input, "
                  "so smooth extended light is not deleted on real sky. 0 = off. "
                  "Member-spec key: smooth_light_prob.")
    _setting(p, "--nisp-artefacts",
             help="Live training: 'real' pastes real DR1 single-band NISP "
                  "artefacts (persistence arcs, cosmic-ray remnants) into the "
                  "LR input and blanks them with the viewer's mask; 'mask' only "
                  "applies the mask; 'off' neither. Member-spec key: nisp_artefacts.")
    _setting(p, "--blank-pixels",
             help="Live training: blank (zero) the pixels that no "
                  "exposure of the stack measured — persistence masks, "
                  "cosmic rays, bad pixels, bright star cores — at this "
                  "release's rates (euclid_polish.sky.observation."
                  f"blank_pixels; default {_default('blank_pixels')}; "
                  "dr1_light adds unmasked persistence light and the "
                  "J/H/Y detector shift to dr1; dr1_light2 refits that "
                  "light to DR1). "
                  "'off' keeps the legacy rectangular saturation "
                  "blackout. Member-spec key: blank_pixels.")
    _setting(p, "--lr-pixels",
             help="Live training: sum the HR pixels of an LR pixel (default) or "
                  "read the convolved scene at its center, which does not apply "
                  "the pixel twice. Member-spec key: lr_pixels.")
    _setting(p, "--source-noise",
             help="Live training: noise that the light of sources adds: photon "
                  "(default), or as in the mosaics, by MER's RMS maps (mer_rms) "
                  "or by the scatter of smooth_light. Member-spec key: "
                  "source_noise.")
    _setting(p, "--defect-rates",
             help="Live training: cosmic rays, hot and dead pixels at the nominal "
                  "rates (default) or at those measured on DR1. Member-spec key: "
                  "defect_rates.")
    _setting(p, "--psf-warp-center",
             help="Live training: the PSF warp moves the sources freely (default) "
                  "or keeps their core in place; core needs a --psf-warp-alpha-max "
                  "of at most 20. Member-spec key: psf_warp_center.")
    _setting(p, "--psf-negative-pixels",
             help="Live training: clip the negative pixels of a kernel (default) or "
                  "keep them, which needs rotation pools built with "
                  "--keep-negative-pixels. Member-spec key: psf_negative_pixels.")
    _setting(p, "--psf-wings",
             help="Live training: wings of the kernels, as_measured (default) or "
                  "halo_matched, without their flat pedestal. The rotation pools "
                  "and the validation records must have the same. Member-spec key: "
                  "psf_wings.")
    _setting(p, "--bright-stars",
             help="Live training: bright-star recipe "
                  "(euclid_polish.sky.observation.bright_stars): 'off' "
                  "(default), 'on' (the adopted recipe: far,nisp_taper,"
                  "off_field,trails,infield=9) or a comma list of far (halo + spikes beyond "
                  "the ePSF stamp), nisp_taper (cut the NISP pedestal), "
                  "off_field (stars outside the field; needs far), trails "
                  "(VIS bleed + NISP persistence; needs --blank-pixels), "
                  "infield or infield=<VIS cap> (stars brighter than VIS "
                  f"12, cap default {TRAIN_INFIELD_BRIGHT_MAG_MIN:g}). "
                  "Member-spec key: bright_stars.")
    _setting(p, "--star-positions",
             help="Live training: put every star on the nearest_pixel of the HR "
                  "grid (default) or at its exact position between the pixels, "
                  "in input and target. Not with far or trails of "
                  "--bright-stars. Member-spec key: star_positions.")
    _setting(p, "--test-sources",
             help="Live training: held_out never draws the tenth of the PSF "
                  "clusters that only the test uses, and needs records made with "
                  "run_pipeline.py --test-sources held_out; shared (default) "
                  "draws from all. Member-spec key: test_sources.")
    _setting(p, "--galaxy-blur-fwhm-max",
             help="Largest galaxy pre-blur FWHM in arcsec (default "
                  f"{_default('galaxy_blur_fwhm_max')}). Member-spec "
                  "key: galaxy_blur_fwhm_max.")


def _add_penalty_flags(p: argparse.ArgumentParser) -> None:
    """The penalties on directions of the error and on flipped real sky."""
    _setting(p, "--isotropy-penalty",
             help="EuclidPOLISH live member: weight λ of the residual-"
                  "isotropy penalty (euclid_polish.training.isotropy). "
                  "On average over recent batches the error must not "
                  "prefer a direction, which a pixel-axis grid does. 0 "
                  "= off. Member-spec key: isotropy_penalty.")
    _setting(p, "--isotropy-knee",
             help="The asinh knee (e⁻) the isotropy penalty stretches "
                  "the error at (default "
                  f"{_default('isotropy_knee')}: nearly logarithmic, faint "
                  "light counts as much as bright). Member-spec key: "
                  "isotropy_knee.")
    _setting(p, "--isotropy-scales",
             help="The isotropy penalty's scales, window:shortest:longest "
                  "period in px[:weight], comma-separated (default "
                  f"{_default('isotropy_scales')}). Member-spec key: isotropy_scales, a list of "
                  "[window, shortest, longest(, weight)].")
    _setting(p, "--isotropy-tolerance",
             help="How far above its ring's mean a direction's error "
                  "power may sit before the isotropy penalty charges it "
                  f"(default {_default('isotropy_tolerance')}). Member-spec "
                  "key: isotropy_tolerance.")
    _setting(p, "--real-equivariance",
             help="EuclidPOLISH live member: weight λ of the real-sky "
                  "dihedral equivariance penalty (euclid_polish.training."
                  "equivariance): the SR of a flipped/rotated real crop "
                  "must be the flipped/rotated SR, in units of the "
                  "member's loss. 0 = off. Member-spec key: real_equivariance.")
    _setting(p, "--real-equivariance-tiles",
             help="The real LR tiles for --real-equivariance: a .npy of "
                  "(N, S, S, 4) float32 electrons. Member-spec key: "
                  "real_equivariance_tiles.")
    _setting(p, "--real-equivariance-batch",
             help="Real crops per step (default: the training batch). "
                  "Member-spec key: real_equivariance_batch.")
    _setting(p, "--real-equivariance-ramp",
             help="'start,full': fractions of the run over which the "
                  f"equivariance λ ramps in from 0 (default {_default('real_equivariance_ramp')}). "
                  "Member-spec key: real_equivariance_ramp ([start, full]).")
    _setting(p, "--real-equivariance-mask",
             help="'border,blank': LR px of the real crop's edge and around "
                  "exactly-zero input pixels that the equivariance penalty "
                  f"does not charge (default {_default('real_equivariance_mask')}; 0,0 = unmasked). "
                  "Member-spec key: real_equivariance_mask ([border, blank]).")


def _add_output_flags(p: argparse.ArgumentParser) -> None:
    """The resolution of the target, and the start of the upsampling layer."""
    _setting(p, "--target-psf-fwhm-arcsec",
             help="Desired Gaussian PSF FWHM of PSF-free clean/HR "
                  "training and evaluation targets in arcseconds. "
                  f"Default {_default('target_psf_fwhm_arcsec')}; 0 disables target smoothing. This "
                  "does not change the dirty-image PSF.")
    _setting(p, "--icnr",
             help="ICNR-initialise the sub-pixel (pixel-shuffle) convs "
                  "so the upsampler starts as a checkerboard-free "
                  "nearest-neighbour resize — kills the background "
                  "speckle / peristellar hot-dots that L2 otherwise "
                  "spends training budget learning to cancel. Init-only "
                  "(ADD members only; fork/continue load weights and "
                  "ignore it); old checkpoints restore identically.")


def _add_step_flags(p: argparse.ArgumentParser) -> None:
    """The training step, settings per member, and the size of the network."""
    _setting(p, "--xla",
             help="Compile the training step with XLA (training only; "
                  "checkpoints and inference are unchanged). Member-"
                  "spec key: xla (true/false).")
    _setting(p, "--bf16",
             help="Run the residual blocks' convolutions in bfloat16 "
                  "while training (weights, residual stream, skip and "
                  "output stay float32; inference stays float32). "
                  "Member-spec key: bf16 (true/false).")
    p.add_argument("--member-spec", default="",
                   help='Per-member override JSON, applied positionally: '
                        '\'[{"loss":"l2","num_res_blocks":16}, {}, …]\'. Members beyond the '
                        "list length use the run-wide flags. Keys: loss, "
                        "num_res_blocks (add mode), "
                        "seed, forward_onthefly, psf_subset, "
                        "crops_per_field, psf_warp_prob, "
                        "psf_warp_alpha_max, psf_warp_sigma, "
                        "saturation_mask_prob, icnr.")
    _setting(p, "--batch-size",
             help="Training examples per optimizer update. "
                  f"Default {_default('batch_size')} for {_default('hr_crop_size')}² HR crops "
                  "(about the pixels of one 510² field while mixing parent exposures).")
    _setting(p, "--evaluate-every")
    _setting(p, "--milestones",
             help="Comma-separated steps whose state each member keeps for good "
                  "(milestones/step_<N>/ in its checkpoint dir), e.g. "
                  "200000,500000,1000000; each a multiple of --evaluate-every.")
    _setting(p, "--num-res-blocks")


def _add_schedule_flags(p: argparse.ArgumentParser) -> None:
    """The learning rate, and the guard that cuts it when validation stalls.

    The console sends these from its page System › Config.
    """
    _setting(p, "--lr-peak")
    _setting(p, "--lr-final")
    _setting(p, "--lr-warmup-steps")
    _setting(p, "--plateau-lr-enabled",
             help="1/0 — reduce LR (+ rollback) when the val metric "
                  "stalls. Applies to L1 members ONLY (its job is "
                  "escaping L1's degenerate skip-only basin); forced off "
                  "for L2, which has no such basin.")
    _setting(p, "--plateau-lr-factor")
    _setting(p, "--plateau-lr-patience")
    _setting(p, "--plateau-lr-min-delta")
    _setting(p, "--plateau-lr-min-delta-rel",
             help="Relative improvement threshold (fraction of |best|); "
                  "effective threshold = max(min_delta, |best|·rel).")
    _setting(p, "--plateau-lr-cooldown")
    _setting(p, "--plateau-lr-min-lr")
    _setting(p, "--plateau-lr-metric")
    _setting(p, "--plateau-rollback-min-gap",
             help="A plateau firing this far (dB) below the run's best "
                  "restores the best checkpoint before cooling "
                  "(degenerate-basin escape) instead of reducing the "
                  "LR in place.")
    _setting(p, "--plateau-lr-recovery",
             help="1/0 — undo one plateau LR cut per NEW best checkpoint "
                  "(cuts are provisional; the LR climbs back toward "
                  "the schedule value once training moves again).")
    _setting(p, "--checkpoint-metric")


def _add_other_flags(p: argparse.ArgumentParser) -> None:
    """A flag for every setting that the functions above do not spell out; its documentation is the help."""
    spelled_out = vars(p.parse_known_args([])[0])
    for name, facts in FACTS.items():
        of_this_script = facts.per_member or GROUP_OF[name] == "schedule"
        if of_this_script and name != "seed" and name not in spelled_out:
            _setting(p, "--" + name.replace("_", "-"), help=setting_help(name).replace("%", "%%"))


def _parser() -> argparse.ArgumentParser:
    """The parser of the command line."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_job_flags(p)
    _add_data_flags(p)
    _add_knee_flags(p)
    _add_scene_flags(p)
    _add_penalty_flags(p)
    _add_output_flags(p)
    _add_step_flags(p)
    _add_schedule_flags(p)
    _add_other_flags(p)
    _add_retired_flags(p)
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line; the settings have the names and the defaults of the recipe."""
    return _parser().parse_args(argv)


def named_settings(argv: Sequence[str] | None = None) -> frozenset[str]:
    """Return the settings that the command line names; the others it leaves at their defaults.

    A continued member takes a setting of the whole run that the command line does not name from its own run,
    not from the default.
    """
    # A setting that holds a value before parsing does not take its default, so only a named one changes.
    unnamed = object()
    found = vars(_parser().parse_known_args(argv, argparse.Namespace(**dict.fromkeys(FACTS, unnamed)))[0])
    return frozenset(name for name in FACTS if found[name] is not unnamed)


def _fail(message: object, cause: BaseException | None = None) -> NoReturn:
    """End the script as ``argparse`` does for a bad argument: one line and status 2."""
    print(f"✗ {message}")
    raise SystemExit(2) from cause


def _array_task(args: argparse.Namespace) -> int | None:
    """The position of the member that this job of a SLURM array trains; ``None``: all members."""
    if not args.array_task:
        return None
    try:
        return int(os.environ.get("SLURM_ARRAY_TASK_ID", ""))
    except ValueError as exc:
        raise ValueError("--array-task requires integer SLURM_ARRAY_TASK_ID") from exc


def build_specs(args: argparse.Namespace, base: str | PathLike[str]) -> list[MemberTrainSpec]:
    """Return the jobs that the arguments ask for; end the script with status 2 if they are not valid."""
    try:
        return plan_members(RunOptions(
            mode=args.mode, flags=vars(args), entries=member_entries(args.member_spec),
            base_seed=args.base_seed, count=args.count, new_names=tuple(comma_list(args.member_names)),
            members=tuple(comma_list(args.members)), extra_steps=args.extra_steps,
            target_steps=args.target_steps, fork_from=args.fork_from, fork_track=args.fork_track,
            task=_array_task(args)), base)
    except (OSError, ValueError) as exc:
        _fail(exc, exc)


def _milestones(value: str | None, evaluate_every: int | None) -> tuple[int, ...]:
    """``--milestones`` as sorted steps; a step that no validation reaches is an error.

    ``evaluate_every`` is ``None`` where each member validates at the spacing of its own run.
    """
    if not value:
        return ()
    try:
        steps = sorted({int(float(step)) for step in str(value).split(",") if step.strip()})
    except ValueError as exc:
        _fail(f"--milestones must be comma-separated steps, got {value!r}", exc)
    bad = [step for step in steps if step <= 0 or (evaluate_every and step % int(evaluate_every))]
    if bad:
        _fail(f"--milestones {bad} are not positive multiples of --evaluate-every {evaluate_every}")
    return tuple(steps)


def _check_continued_schedules(base: str, specs: Sequence[MemberTrainSpec], schedule: dict[str, Any]) -> None:
    """End the script before any training if the milestones miss the validations of a continued member."""
    for spec in specs:
        if spec.op != "continue":
            continue
        own = continued_run_settings(os.path.join(base, spec.name), schedule)
        try:
            ScheduleSettings(evaluate_every=own["evaluate_every"], milestones=own["milestones"])
        except ValueError as exc:
            _fail(f"{spec.name}: {exc}", exc)


def _load_json_object_arg(inline_json: str, file_path: str, *, label: str) -> dict[str, Any] | None:
    """A JSON object given as text or as a file, but not both; ``None`` if neither."""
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


def _check_observations(args: argparse.Namespace, specs: list[MemberTrainSpec],
                        star_prior: dict | None) -> None:
    """Raise ``ValueError`` if training and validation would see different observations."""
    validation = tfrecord_path(args.records_dir, "dirty_validate")
    require_current_validation_noise_model(specs, validation)
    require_matching_record_noise_models(specs, tfrecord_path(args.records_dir, "dirty_train"), validation)
    scenes = tfrecord_path(args.records_dir, "clean_train")
    require_validation_of_the_live_observation(
        specs, scenes, validation, star_prior=star_prior, psf_dir=args.psf_dir,
        allow_mismatch=args.allow_observation_mismatch)
    # A run does not read the test split, but a test is only held out if this training leaves its sources out.
    test = tfrecord_path(args.records_dir, "dirty_test")
    observed = (validation, test) if os.path.exists(test) else (validation,)
    require_matching_test_sources(
        specs, (scenes, *observed), allow_undescribed=args.allow_observation_mismatch)
    require_matching_held_out_clusters(specs, observed, scenes_path=scenes, psf_dir=args.psf_dir)


def _star_prior(args: argparse.Namespace, specs: list[MemberTrainSpec]) -> dict | None:
    payload = _load_json_object_arg(args.star_prior_json, args.star_prior_file, label="stellar prior")
    if payload is None and any(spec.forward_onthefly for spec in specs):
        raise ValueError("on-the-fly training requires the active empirical stellar prior via "
                         "--star-prior-json/--star-prior-file")
    return payload


def _schedule(args: argparse.Namespace, named: Collection[str]) -> dict:
    """The settings of the whole run that the command line names, by their names in the recipe."""
    schedule = {name: setting_type(name)(getattr(args, name)) for name in UNRECORDED
                if name in named and name != "milestones"}
    if "milestones" in named:
        # A continued member validates at the spacing of its own run unless the command line names one.
        own_spacing = args.mode == "continue" and "evaluate_every" not in named
        schedule["milestones"] = _milestones(args.milestones, None if own_spacing else args.evaluate_every)
    return schedule


def main() -> int:
    """Train the members the arguments ask for; return the exit status.

    0: every member reached its last step. 1: at least one diverged. 2: the arguments or the records are not
    usable, and nothing was trained.
    """
    args = parse_args()
    base = args.base_dir or default_ensemble_dir()
    schedule = _schedule(args, named_settings())
    specs = build_specs(args, base)
    if not specs:
        print("✓ selected members are already at or beyond the requested target; nothing to train")
        return 0
    _check_continued_schedules(base, specs, schedule)
    try:
        _check_records(args, specs)
        star_prior = _star_prior(args, specs)
        require_usable_inputs(specs, psf_dir=args.psf_dir)
        _check_observations(args, specs, star_prior)
        report_changed_kernels(specs, base, psf_dir=args.psf_dir)
    except (OSError, ValueError) as exc:
        release_new_members(specs, base)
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
    psf_folder = settings_context(euclid_psf_dir=args.psf_dir) if args.psf_dir else nullcontext()
    try:
        with psf_folder:
            train_members(
                base, tfrecord_path(records_dir, "dirty_train"), tfrecord_path(records_dir, "clean_train"),
                specs, num_res_blocks=args.num_res_blocks, batch_size=args.batch_size,
                on_member=progress.on_member, on_diverged=progress.on_diverged,
                step_callback=progress.on_step, eval_callback=progress.on_eval,
                warn_callback=progress.on_warning, star_prior_payload=star_prior, **schedule)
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
    with exit_on_sigterm():
        raise SystemExit(main())
