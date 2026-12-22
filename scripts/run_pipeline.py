#!/usr/bin/env python
"""Non-interactive pipeline driver for the multi-band EuclidPolish workflow.

Mirrors the three CLI menu steps but drives them sequentially without prompts:

    1. Generate clean, starless HR fields with PHZ-conditioned TNG galaxies +
       lenses (saved as ``clean_{train,validate,test}.tfrecord`` in v2 schema,
       4 channels). Fixed stars are drawn alongside (none for an on-the-fly
       train split, which injects fresh stars per visit) but only recorded in
       the ``sources_*.csv`` sidecar; step 2 re-injects them.
    2. Run the per-band forward model HR → LR (PSF convolution + detector/MER
       noise), including a seeded elastic PSF deformation. NISP Y/J/H noise is
       drawn per native 0.30" dither and resampled to the 0.10" archive grid.
       Saved as ``dirty_{train,validate,test}.tfrecord``, 4-channel LR at
       0.10″/pix.
    3. Train WDSR (4-channel input, 4-channel VIS+NISP HR target).

Any step can be skipped via ``--skip-{generate,convolve,train}``.

All file paths and constants come from :mod:`euclid_polish.config`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from typing import Any

# One BLAS thread per process, set before numpy is imported: every parallel worker has one CPU. TensorFlow
# has its own threads, so the training step keeps its speed.
for _threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_threads, "1")

# ``euclid_polish`` is importable when this file runs alone.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from euclid_polish.config import Config
from euclid_polish.forward import RECIPES, observation_config
from euclid_polish.forward.recipes import TRAIN_SATURATION_MASK_PROB_MAX
from euclid_polish.forward.record_sets.files import SPLITS
from euclid_polish.forward.record_sets.parallel import make_records
from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun, SplitRequest, resolve_seed
from euclid_polish.forward.record_sets.serial import generate_scenes, observe_scenes
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.instrument import EUCLID
from euclid_polish.io.holdout import SHARED, TEST_SOURCES
from euclid_polish.observability.reporter import Reporter
from euclid_polish.settings import get_settings
from euclid_polish.sky.generation.mer_aperture import GAUSSIAN_IN_STAMP, VIS_APERTURES
from euclid_polish.sky.generation.phz_galaxy_prior import build_phz_galaxy_population_payload
from euclid_polish.sky.generation.sky_config import default_radius_manifest_path
from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases
from euclid_polish.sky.observation.bright_star_recipe import bright_star_kwargs
from euclid_polish.sky.observation.defect_rates import DEFECT_RATES
from euclid_polish.sky.observation.kernel_choices import LR_PIXELS, NEGATIVE_PIXELS, WARP_CENTERS
from euclid_polish.sky.observation.noise import SOURCE_NOISE
from euclid_polish.sky.observation.observation_config import NEAREST_PIXEL, STAR_POSITIONS
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from euclid_polish.sky.observation.psf_wings import AS_MEASURED, PSF_WINGS
from euclid_polish.tng import box_face
from euclid_polish.tng.radius_manifest import ensure_manifest
from euclid_polish.tng.settings import FROM_FIRST_RING, HALFLIGHT_RADII, TNGSettings
from euclid_polish_lab.observability.stage_timer import StageTimer
from euclid_polish_lab.tng import box_light
from euclid_polish_lab.tng.atlas_store import sync_working_copy

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def _banner(msg: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n[{_ts()}] {msg}\n{bar}", flush=True)


def _parse_regenerate_splits(value: str) -> tuple[str, ...]:
    """Parse a comma-separated, de-duplicated list of dataset splits."""
    splits = tuple(dict.fromkeys(
        part.strip().lower() for part in value.split(",") if part.strip()
    ))
    invalid = [split for split in splits if split not in SPLITS]
    if not splits:
        raise argparse.ArgumentTypeError(
            "--regenerate-splits needs train, validate, and/or test")
    if invalid:
        raise argparse.ArgumentTypeError(
            "invalid regeneration split(s): " + ", ".join(invalid))
    return splits


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_observation_options(ap: argparse.ArgumentParser) -> None:
    """Where the PSFs are and what the observation does to a scene."""
    ap.add_argument(
        "--catalog",
        default="",
        help=argparse.SUPPRESS,  # accepted only for old submitted-job replay
    )
    ap.add_argument("--psf-dir",        default=Config.EUCLID_PSF_DIR,
                    help="Directory containing per-band ePSF FITS files. A "
                         "missing band is an error unless "
                         "--allow-gaussian-psf is given.")
    ap.add_argument("--psf-wings", choices=PSF_WINGS, default=AS_MEASURED,
                    help="'halo_matched' subtracts the flat pedestal of the "
                         "measured kernels when they are loaded. Default %(default)s.")
    ap.add_argument("--psf-warp-prob", type=float,
                    default=RECIPES["training"]["psf_warp_prob"],
                    help="Probability that each generated dirty exposure "
                         "receives an elastic deformation of its shared "
                         "empirical PSF. Default 1; 0 disables it.")
    ap.add_argument("--psf-warp-alpha-max", type=float,
                    default=RECIPES["training"]["psf_warp_alpha_max"],
                    help="Maximum observation-PSF elastic displacement in HR "
                         "pixels; alpha is drawn uniformly from [0, max] "
                         "for each exposure (default 5).")
    ap.add_argument("--psf-warp-sigma", type=float,
                    default=RECIPES["training"]["psf_warp_sigma"],
                    help="Gaussian smoothing scale of the elastic "
                         "displacement field in HR pixels (default 3).")
    ap.add_argument("--lr-pixels", choices=LR_PIXELS, default=ObservationSimulatorConfig.lr_pixels,
                    help="Sum the HR pixels of an LR pixel, or read the "
                         "convolved scene at its center. Default %(default)s.")
    ap.add_argument("--source-noise", choices=SOURCE_NOISE,
                    default=ObservationSimulatorConfig.source_noise,
                    help="Noise that the light of sources adds: photon noise, "
                         "or as in the mosaics, by MER's RMS maps or by the "
                         "scatter of smooth galaxy light. Default %(default)s.")
    ap.add_argument("--defect-rates", choices=DEFECT_RATES,
                    default=ObservationSimulatorConfig.defect_rates,
                    help="Cosmic rays, hot and dead pixels at the nominal rates "
                         "or at those measured on DR1. Default %(default)s.")
    ap.add_argument("--psf-warp-center", choices=WARP_CENTERS,
                    default=ObservationSimulatorConfig.psf_warp_center,
                    help="Let the PSF warp move the sources, or keep their core "
                         "in place; 'core' needs --psf-warp-alpha-max of at "
                         "most 20. Default %(default)s.")
    ap.add_argument("--psf-negative-pixels", choices=NEGATIVE_PIXELS,
                    default=ObservationSimulatorConfig.psf_negative_pixels,
                    help="What the roll and the warp do with negative pixels of a "
                         "kernel. Kernels with corrected wings always keep "
                         "them. Default %(default)s.")
    ap.add_argument("--saturation-mask-prob", type=float,
                    default=RECIPES["training"]["saturation_mask_prob"],
                    help="Only with --blank-pixels off: probability that an "
                         "above-well source receives a dark rectangular core "
                         "in generated train, validate, and test data. "
                         "Default 0.5, the largest value allowed, so that "
                         "intact bright cores remain common.")
    ap.add_argument("--blank-pixels", default=RECIPES["training"]["blank_pixels"],
                    choices=blank_pixel_releases() + ("off",),
                    help="Blank (zero) the pixels no exposure of the stack "
                         "measured in generated train, validate, and test "
                         "data — persistence masks, cosmic rays, bad pixels, "
                         "bright star cores — at this release's measured "
                         f"rates (default {RECIPES['training']['blank_pixels']}, as in "
                         "live training). 'off' keeps the rectangular "
                         "saturation blackout of the record sets made before "
                         "2026-11-22.")
    ap.add_argument("--bright-stars", default="off",
                    help="Bright-star recipe for generated train, validate "
                         "and test data (euclid_polish.sky.observation."
                         "bright_stars): 'off' (default, the record sets so "
                         "far), 'on' (far,nisp_taper,off_field,trails,infield=9) "
                         "or a comma list of far, nisp_taper, off_field "
                         "(needs far), trails (needs --blank-pixels), infield "
                         "or infield=<VIS cap>.")
    ap.add_argument("--star-positions", choices=STAR_POSITIONS, default=NEAREST_PIXEL,
                    help="Where the stars of the hr and dirty images are: on the "
                         "nearest HR pixel (default) or at their exact position "
                         "between the pixels. Not with the far field or the "
                         "trails of --bright-stars.")


def _add_size_options(ap: argparse.ArgumentParser) -> None:
    """Where the records go, how many there are and how large."""
    ap.add_argument("--records-dir",    default=Config.RECORDS_DIR_V2)
    ap.add_argument("--checkpoint-dir", default=Config.DEFAULT_CHECKPOINT_DIR)
    ap.add_argument("--ntrain",         type=int, default=6400)
    ap.add_argument("--nvalid",         type=int, default=100)
    ap.add_argument("--ntest",          type=int, default=100,
                    help="Held-out test images (default 100). Evals run on this "
                         "set, not validate (which the trainer keeps for "
                         "save-best). 0 disables the test split.")
    ap.add_argument("--image-size",     type=int, default=252,
                    help="HR field side (HR pixels). Must be divisible by 6 "
                         "(LCM of VIS rebin=2 and NISP rebin=6).")


def _add_network_options(ap: argparse.ArgumentParser) -> None:
    """The network of the training step."""
    # Generation starts without the training package (tests/test_run_pipeline_lazy_imports.py), so these flags
    # read Config's names, which are computed from euclid_polish._training_defaults.
    ap.add_argument("--steps",          type=int, default=Config.DEFAULT_TRAIN_STEPS)
    ap.add_argument("--batch-size",     type=int, default=Config.DEFAULT_BATCH_SIZE)
    ap.add_argument("--evaluate-every", type=int, default=Config.DEFAULT_EVALUATE_EVERY)
    ap.add_argument("--num-res-blocks", type=int, default=Config.DEFAULT_NUM_RES_BLOCKS)


def _add_worker_options(ap: argparse.ArgumentParser) -> None:
    """Whether every band needs a measured PSF, and the number of processes."""
    # Strict is the default (None → strict unless EUCLID_POLISH_ALLOW_PSF_FALLBACK=1):
    # a band without its ePSF file stops the run instead of becoming a Gaussian.
    ap.add_argument("--require-empirical-psf", dest="require_empirical_psf",
                    action="store_true", default=None,
                    help="Fail if any band lacks a real ePSF (the default; kept "
                         "so older job scripts parse).")
    ap.add_argument("--allow-gaussian-psf", dest="require_empirical_psf",
                    action="store_false",
                    help="Let a band with no ePSF file fall back to a Gaussian "
                         "at its nominal FWHM (recorded as 'gaussian' in the "
                         "records' psf_kinds).")
    ap.add_argument("--gen-workers", type=int, default=1,
                    help="Parallelise synthetic generation across this many "
                         "processes. >1 runs a COMBINED generate+forward pass "
                         "(the split is cut into whole waves of small shards, "
                         "each rendering clean → hr+dirty for a contiguous "
                         "index range into its own TFRecord parts; workers "
                         "take shards as they free up, then the parts are "
                         "concatenated in order). The worker count fixes the "
                         "shard plan, so a --seed replay needs the same value. "
                         "Requires both generate and convolve (i.e. neither "
                         "--skip-generate nor --skip-convolve); falls back to "
                         "the serial two-step path otherwise.")


def _add_galaxy_options(ap: argparse.ArgumentParser) -> None:
    """The galaxies of the scenes."""
    ap.add_argument("--galaxy-density-arcmin2", type=float,
                    default=None,
                    help=(
                        "TNG galaxies per arcmin². By default, use the "
                        "faint-truncated density of the activated Q1 prior."
                    ))
    ap.add_argument("--galaxy-thinning-max-density-arcmin2", type=float,
                    default=None,
                    help="Calibration-only master density. Shared seeds make "
                         "lower densities exact nested source thinnings.")
    ap.add_argument("--cosmos-prior", default=get_settings().path("cosmos_population_prior_path"),
                    help="Joint COSMOS2025 population-prior NPZ.")
    ap.add_argument("--tng-dir", default=get_settings().path("tng_skirt_dir"),
                    help="Downloaded TNG SKIRT atlas directory.")
    ap.add_argument("--tng-properties", default="",
                    help="TNG stellar-properties CSV (required for strict generation).")
    ap.add_argument("--tng-radius-manifest", default="",
                    help="Versioned measured TNG VIS-radius manifest.")
    ap.add_argument("--tng-halflight-radius", choices=HALFLIGHT_RADII, default=FROM_FIRST_RING,
                    help="How the half-light radius of a TNG galaxy is counted: from "
                         "the first ring of pixels (default), which makes every "
                         "rendered galaxy too large by one native pixel, or from "
                         "the center.")
    ap.add_argument("--vis-aperture", choices=VIS_APERTURES, default=GAUSSIAN_IN_STAMP,
                    help="The 2-FWHM aperture that turns a catalog magnitude into a "
                         "total flux: a Gaussian PSF in an aperture that ends at the "
                         "galaxy's stamp (default), or the measured growth of stars in "
                         "a whole aperture, which makes most galaxies about 23%% "
                         "brighter and the smallest ones much fainter.")
    ap.add_argument("--test-sources", choices=TEST_SOURCES, default=SHARED,
                    help="held_out keeps a tenth of the TNG galaxies and of the PSF "
                         "clusters for the test split and out of the others; shared "
                         "(default) draws all splits from all of them. Train with the "
                         "same value.")
    ap.add_argument("--cosmos-vis-offset-mag", type=float, default=None,
                    help="Embedded fitted VIS-F814W magnitude offset.")
    ap.add_argument("--cosmos-vis-magnitude-slope", type=float, default=None,
                    help="Embedded fitted F814W-to-VIS magnitude slope.")
    ap.add_argument("--cosmos-vis-scatter-mag", type=float, default=None,
                    help="Embedded fitted F814W-to-VIS scatter.")
    ap.add_argument("--cosmos-vis-transfer-source", default="",
                    help="Provenance label for the embedded brightness fit.")
    ap.add_argument("--cosmos-vis-transfer-artifact-json", default="",
                    help="Exact activated transfer artifact embedded by the web job.")
    ap.add_argument("--joint-galaxy-population-json", default="",
                    help="Compact activated galaxy-population draw artifact.")
    ap.add_argument(
        "--joint-galaxy-population-file",
        default="",
        help="Path to the activated galaxy-population JSON artifact.",
    )
    ap.add_argument(
        "--phz-galaxy-catalog",
        default=Config.EUCLID_POPULATION_CATALOG_PATH,
        help="Cached Euclid MER+PHZ population CSV used by the default prior.",
    )
    ap.add_argument(
        "--phz-pdf-cache",
        default=Config.EUCLID_PHZ_PDF_PATH,
        help="Aligned Euclid PHZ redshift-PDF NPZ used by the default prior.",
    )
    ap.add_argument(
        "--phz-population-meta",
        default=Config.EUCLID_POPULATION_META_PATH,
        help="Euclid population-cache metadata containing the sampled area.",
    )


def _add_star_and_lens_options(ap: argparse.ArgumentParser) -> None:
    """The stars and lenses of the scenes."""
    ap.add_argument("--star-density-arcmin2", type=float,
                    default=SkySimulatorConfig.star_density_arcmin2,
                    help="Stellar surface density (stars/arcmin²).")
    ap.add_argument("--star-prior-json", default="",
                    help="Activated versioned Euclid stellar-prior JSON.")
    ap.add_argument(
        "--star-prior-file",
        default="",
        help="Path to the activated Euclid stellar-prior JSON artifact.",
    )
    ap.add_argument("--lens-density-arcmin2", type=float,
                    default=SkySimulatorConfig.lens_density_arcmin2,
                    help="Strong-lens surface density (lenses/arcmin²).")
    ap.add_argument("--lens-sigma-v-min-kms", type=float,
                    default=SkySimulatorConfig.lens_sigma_v_min_kms,
                    help="No effect: the lens velocity dispersion comes from the "
                         "deflector's stellar mass. Kept so that recorded job "
                         "commands still parse.")
    ap.add_argument("--lens-sigma-v-max-kms", type=float,
                    default=SkySimulatorConfig.lens_sigma_v_max_kms,
                    help="No effect: the lens velocity dispersion comes from the "
                         "deflector's stellar mass. Kept so that recorded job "
                         "commands still parse.")


def _add_run_options(ap: argparse.ArgumentParser) -> None:
    """The seed, the steps and the splits of the run."""
    ap.add_argument("--seed", type=int, default=-1,
                    help="Master RNG seed for generation/forward-model. "
                         "-1 (default) draws a fresh entropy seed each run. The "
                         "seed actually used is recorded on the run's "
                         "Process.generation provenance record; passing it "
                         "back with the same split sizes (and the same "
                         "--gen-workers, which fixes the shard plan) "
                         "regenerates an uninterrupted run's images and "
                         "source rows exactly (the records get new "
                         "provenance ids).")
    ap.add_argument("--skip-generate",  action="store_true")
    ap.add_argument("--skip-convolve",  action="store_true")
    ap.add_argument("--skip-train",     action="store_true")
    ap.add_argument("--onthefly-train", action="store_true",
                    help="On-the-fly training mode: generate the TRAIN split "
                         "as clean_train ONLY — no hr_train, no dirty_train. "
                         "On-the-fly training reads clean_train and builds the "
                         "LR + target live (fresh PSF/noise/stars per visit), "
                         "so both would be dead weight (~13 GB + a forward per "
                         "field). validate/test still get the full clean + hr "
                         "+ dirty triple (training validation + evaluation read "
                         "them). Any stale hr_train/dirty_train (+ provenance "
                         "sidecars) left by an earlier record-mode run is "
                         "DELETED — they must not linger.")
    regeneration = ap.add_mutually_exclusive_group()
    regeneration.add_argument(
        "--force", action="store_true",
        help="Regenerate every subset from scratch, ignoring already-complete "
             "data on disk (default: resume — skip complete subsets).")
    regeneration.add_argument(
        "--regenerate-splits", type=_parse_regenerate_splits, default=(),
        metavar="SPLITS",
        help="Delete and rebuild only these comma-separated splits (train, "
             "validate, test). Unselected splits are left untouched even if "
             "incomplete.")
    ap.add_argument("--stages-csv", default="",
                    help="Path to per-stage timings CSV. "
                         "Default: <records-dir>/stages_${SLURM_JOB_ID}.csv "
                         "(or stages_local.csv outside SLURM).")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    for add_options in (_add_observation_options, _add_size_options, _add_network_options,
                        _add_worker_options, _add_galaxy_options, _add_star_and_lens_options,
                        _add_run_options):
        add_options(ap)
    return ap.parse_args(argv)


def _ineffective_flag_warnings(args: argparse.Namespace) -> list[str]:
    """One message per flag that was set but changes nothing in the output."""
    ineffective = (
        ("--lens-sigma-v-min-kms", args.lens_sigma_v_min_kms, SkySimulatorConfig.lens_sigma_v_min_kms),
        ("--lens-sigma-v-max-kms", args.lens_sigma_v_max_kms, SkySimulatorConfig.lens_sigma_v_max_kms),
    )
    return [
        f"WARNING: {flag} {value:g} has no effect; the lens velocity dispersion "
        "comes from the deflector's stellar mass."
        for flag, value, default in ineffective if value != default
    ]


# ---------------------------------------------------------------------------
# From the options to the settings of a run
# ---------------------------------------------------------------------------

def _scene_config(args: argparse.Namespace) -> SkySimulatorConfig:
    """Settings of the scenes. The galaxy density is ``None`` only in a run that makes no scenes."""
    return SkySimulatorConfig(
        image_size=args.image_size,
        pixel_scale=EUCLID.hr_scale_arcsec,
        galaxy_density_arcmin2=float(args.galaxy_density_arcmin2 or 0.0),
        galaxy_thinning_max_density_arcmin2=args.galaxy_thinning_max_density_arcmin2,
        tng_galaxy_dir=args.tng_dir,
        tng_properties_csv=args.tng_properties,
        tng_radius_manifest_path=args.tng_radius_manifest or default_radius_manifest_path(),
        tng=replace(TNGSettings.from_environment(), halflight_radius=args.tng_halflight_radius),
        vis_aperture=args.vis_aperture,
        strict_population_artifacts=True,
        star_density_arcmin2=args.star_density_arcmin2,
        star_prior_payload=json.loads(args.star_prior_json) if args.star_prior_json else None,
        lens_density_arcmin2=args.lens_density_arcmin2,
        lens_sigma_v_min_kms=args.lens_sigma_v_min_kms,
        lens_sigma_v_max_kms=args.lens_sigma_v_max_kms,
        **_infield_kwargs(args.bright_stars),
    )


def _record_run(args: argparse.Namespace) -> RecordRun:
    """The run of one step, with its own seed unless ``--seed`` gives one."""
    with_galaxies = not args.skip_generate and float(args.galaxy_density_arcmin2 or 0.0) > 0.0
    return RecordRun(
        records_dir=args.records_dir,
        splits=SplitRequest(
            sizes={"train": args.ntrain, "validate": args.nvalid, "test": args.ntest},
            anew=tuple(args.regenerate_splits), force=args.force, clean_train_only=args.onthefly_train),
        models=ModelSetup(
            scenes=_scene_config(args),
            observation=_observation_config_from_args(args),
            population=_population_payload(args) if with_galaxies else None,
            psf_dir=args.psf_dir,
            require_empirical_psf=args.require_empirical_psf,
            psf_wings=args.psf_wings,
            test_sources=args.test_sources),
        seed=resolve_seed(args.seed),
        log=_log,
    )


def _infield_kwargs(recipe: str | None) -> dict:
    """SkySimulatorConfig switches of a bright-star recipe (in-field stars)."""
    kw = bright_star_kwargs(recipe)
    return {"infield_bright_stars": kw["infield_bright_stars"],
            "infield_bright_mag_min": kw["infield_bright_mag_min"]}


def _population_payload(args: argparse.Namespace) -> dict[str, Any]:
    """The galaxy population given in the options, or the one of the local Euclid catalog."""
    if not args.joint_galaxy_population_json:
        return build_phz_galaxy_population_payload(
            args.phz_galaxy_catalog, args.phz_pdf_cache, args.phz_population_meta)
    return json.loads(args.joint_galaxy_population_json)


def _resolve_json_payload_file(
    inline_json: str,
    file_path: str,
    *,
    label: str,
) -> str:
    """Load one CLI JSON object while keeping large payloads out of argv."""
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
        return ""
    try:
        payload = json.loads(inline)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is malformed JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _resolve_population_payload_files(args: argparse.Namespace) -> None:
    """Replace the population files of the options by their contents."""
    args.joint_galaxy_population_json = _resolve_json_payload_file(
        args.joint_galaxy_population_json, args.joint_galaxy_population_file, label="joint galaxy population")
    args.star_prior_json = _resolve_json_payload_file(
        args.star_prior_json, args.star_prior_file, label="stellar prior")


def _args_for_log(args: argparse.Namespace) -> dict:
    """Return CLI arguments without dumping frozen artifacts into stdout."""
    values = dict(vars(args))
    for key in (
        "joint_galaxy_population_json",
        "star_prior_json",
    ):
        payload = str(values.get(key, "") or "")
        if payload:
            values[key] = f"<embedded JSON: {len(payload)} chars>"
    return values


def _freeze_generation_population(args: argparse.Namespace) -> None:
    """Put the galaxy population into the options, and its surface density unless the options give one."""
    density = args.galaxy_density_arcmin2
    if density is not None and float(density) <= 0.0:
        return
    payload = _population_payload(args)
    args.joint_galaxy_population_json = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    if density is not None:
        return
    try:
        density = float(payload["generation"]["surface_density_arcmin2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("galaxy population artifact has no finite surface density") from exc
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("galaxy population artifact has no finite surface density")
    args.galaxy_density_arcmin2 = density


def _observation_config_from_args(args: argparse.Namespace) -> ObservationSimulatorConfig:
    """Settings of the observation of every split: the recipe ``"training"`` with the options of the run."""
    if not 0.0 <= args.saturation_mask_prob <= TRAIN_SATURATION_MASK_PROB_MAX:
        raise ValueError(f"saturation_mask_prob must be in [0, {TRAIN_SATURATION_MASK_PROB_MAX:g}] "
                         "for training data")
    stars = bright_star_kwargs(args.bright_stars)
    if stars["bright_star_trails"] and args.blank_pixels == "off":
        raise ValueError("bright_stars trails need --blank-pixels (a release)")
    return observation_config(
        "training",
        psf_warp_prob=args.psf_warp_prob,
        psf_warp_alpha_max=args.psf_warp_alpha_max,
        psf_warp_sigma=args.psf_warp_sigma,
        saturation_mask_prob=args.saturation_mask_prob,
        blank_pixels=args.blank_pixels,
        lr_pixels=args.lr_pixels,
        source_noise=args.source_noise,
        defect_rates=args.defect_rates,
        psf_warp_center=args.psf_warp_center,
        psf_negative_pixels=args.psf_negative_pixels,
        bright_star_far_field=stars["bright_star_far_field"],
        nisp_psf_taper=stars["nisp_psf_taper"],
        off_field_stars=stars["off_field_stars"],
        bright_star_trails=stars["bright_star_trails"],
        star_positions=args.star_positions,
    )


# ---------------------------------------------------------------------------
# The galaxy atlas the scenes are rendered from
# ---------------------------------------------------------------------------

def _uses_tng(args: argparse.Namespace) -> bool:
    return float(args.galaxy_density_arcmin2 or 0.0) > 0.0 or float(args.lens_density_arcmin2 or 0.0) > 0.0


def _sync_tng_atlas_from_store(args: argparse.Namespace, *, workers: int) -> None:
    """Restore the galaxies the scratch atlas lacks from the compressed store
    (``EUCLID_POLISH_TNG_STORE_DIR``, lab storage) before the atlas is read."""
    store = Config.TNG_SKIRT_STORE_DIR
    if not store or not _uses_tng(args):
        return
    work = args.tng_dir or get_settings().path("tng_skirt_dir")
    result = sync_working_copy(store, work, workers=workers)
    if "note" in result:
        _log(f"  TNG atlas store: {result['note']}")
        return
    _log(f"  TNG atlas: {result['copied']} galaxies restored from {store} "
         f"({int(result['bytes']) / 1e9:.1f} GB), {result['in_sync']} already on scratch")


def _refresh_box_light_table(args: argparse.Namespace, *, workers: int) -> None:
    """Measure which galaxies carry SKIRT's dust box before the atlas is
    scanned: those are no donors (euclid_polish_lab/tng/box_light.py)."""
    if not _uses_tng(args):
        return
    work = args.tng_dir or get_settings().path("tng_skirt_dir")
    if not os.path.isdir(work):
        return
    result = box_light.refresh(work, workers=workers)
    _log(f"  TNG box light: {result['measured']} galaxies measured, {result['reused']} reused; "
         f"{len(result['left_out'])} left out as donors "
         f"(> {100 * Config.Tng.MAX_OUTSIDE_STAR_FRACTION:g}% of their light where no star is)")
    cut = sorted(box_face.cut_galaxies() & set(os.listdir(work)), key=int)
    _log(f"  TNG periodic box: {len(cut)} galaxies left out as donors (within "
         f"{Config.Tng.MIN_BOX_FACE_DISTANCE_KPC:g} kpc of a TNG50 box face, which cuts their stars): "
         f"{', '.join(cut)}")


def _ensure_generation_radius_manifest(
    args: argparse.Namespace,
    *,
    workers: int,
    reporter: Reporter,
) -> dict | None:
    """Check the measured radii of the atlas and repair them where they are missing or out of date."""
    if not _uses_tng(args):
        return None
    config = _scene_config(args)
    reporter.set_stage("prepare TNG radius manifest")
    result = ensure_manifest(
        config.tng_galaxy_dir,
        properties_path=config.tng_properties_csv or None,
        manifest_path_value=config.tng_radius_manifest_path,
        workers=workers,
        tng=config.tng,
    )
    if result.get("repaired"):
        _log(
            "  TNG radius manifest repaired: "
            f"{result.get('reused_count', 0)} reused, "
            f"{result.get('measured_count', 0)} measured"
        )
    else:
        _log("  TNG radius manifest validated")
    return result


# ---------------------------------------------------------------------------
# Steps 1 and 2: scenes and their observations
# ---------------------------------------------------------------------------

#: Processes that read the galaxy atlas before a run that makes its scenes in one process.
_ATLAS_WORKERS = 8


def step_generate(args: argparse.Namespace) -> None:
    _banner(f"STEP 1: Generate clean 4-band HR fields  "
            f"({args.ntrain} train + {args.nvalid} valid + {args.ntest} test, "
            f"{args.image_size}² @ {Config.DEFAULT_PIXEL_SCALE}\"/pix)")
    run = _record_run(args)
    prior = run.models.galaxy_prior()
    if prior is not None:
        _log(f"galaxy population prior: {type(prior).__name__} ({len(prior)} weighted cells/rows)")
    psf_sets = run.models.psf_sets()
    _sync_tng_atlas_from_store(args, workers=_ATLAS_WORKERS)
    _refresh_box_light_table(args, workers=_ATLAS_WORKERS)
    generate_scenes(run, run.models.scene_simulator(psf_sets, prior))


def step_convolve(args: argparse.Namespace) -> None:
    _banner("STEP 2: HR → LR  (per-band PSF + native detector/MER noise)")
    run = _record_run(args)
    if args.skip_generate:
        run.log_targets()
    observe_scenes(run)


def step_generate_and_convolve_parallel(args: argparse.Namespace) -> None:
    _banner(f"STEP 1+2 (parallel ×{args.gen_workers}): generate clean HR + "
            f"forward-model to dirty Euclid LR")
    run = _record_run(args)
    os.makedirs(args.records_dir, exist_ok=True)
    workers = max(1, int(args.gen_workers))
    # The priors and the atlas are checked here, before old records are deleted and before the workers start:
    # each of them would find the same fault on its own, and the run would end with a broken pool.
    run.models.galaxy_prior()
    if run.models.scenes.star_prior_payload:
        EmpiricalStellarPrior.from_payload(run.models.scenes.star_prior_payload)
    _sync_tng_atlas_from_store(args, workers=workers)
    _refresh_box_light_table(args, workers=workers)
    _ensure_generation_radius_manifest(args, workers=workers, reporter=Reporter.from_env())
    make_records(run, workers)


# ---------------------------------------------------------------------------
# Step 3: train WDSR (4-channel in, 4-channel out)
# ---------------------------------------------------------------------------

def step_train(args: argparse.Namespace) -> None:
    # Training is optional for generation jobs. Importing Model earlier pulls
    # in the complete training and visualization graph, so keep that graph
    # behind the only stage that actually needs it.
    from euclid_polish.model import Model

    _banner(f"STEP 3: Train WDSR  ({args.steps} steps, batch {args.batch_size}, "
            f"eval every {args.evaluate_every})")

    scale = Config.DEFAULT_REBIN_FACTOR

    print(f"  TFRecords:   {args.records_dir}")
    print(f"  Checkpoints: {args.checkpoint_dir}")

    # Same --seed knob as generation: a fixed value makes the run reproducible
    # (recorded on a Process.training); -1 keeps fresh entropy.
    run_seed = resolve_seed(args.seed)
    print(f"  run_seed={run_seed}  (replay with --seed {run_seed})")
    m = Model(args.checkpoint_dir, scale=scale,
              num_res_blocks=args.num_res_blocks, seed=run_seed)
    m.train(
        tfrecord_path(args.records_dir, "dirty_train"),
        tfrecord_path(args.records_dir, "clean_train"),
        steps=args.steps,
        batch_size=args.batch_size,
        evaluate_every=args.evaluate_every,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    # ``t_script_start`` brackets the "init" stage — everything that
    # happened between Python booting up and the first real stage
    # starting (module imports, dataset loaders ready, etc).
    t_script_start = time.time()
    t0_perf = time.perf_counter()
    args = parse_args()
    for message in _ineffective_flag_warnings(args):
        print(message)
    _resolve_population_payload_files(args)
    if not args.skip_generate:
        _freeze_generation_population(args)
    print(f"Pipeline started at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  args = {_args_for_log(args)}")

    # Per-stage timings CSV — defaults to ``<records-dir>/stages_<jobid>.csv``
    # (``stages_local.csv`` outside SLURM). The FASRC dashboard fetch of it
    # (``/api/fasrc/stages/<jobid>``) was removed in 0ad56d9; nothing in the
    # web console reads it now.
    slurm_jobid = os.environ.get("SLURM_JOB_ID", "local")
    stages_path = args.stages_csv or os.path.join(
        args.records_dir, f"stages_{slurm_jobid}.csv",
    )
    timer = StageTimer(
        csv_path=stages_path,
        jobid=slurm_jobid,
        params={
            "n_train": args.ntrain, "n_valid": args.nvalid,
            "n_test": args.ntest,
            "regenerate_splits": ",".join(args.regenerate_splits),
            "image_size": args.image_size, "batch_size": args.batch_size,
            "steps": args.steps,
        },
    )
    print(f"  stage timings → {stages_path}")

    # ``init`` is everything from ``t_script_start`` up to the first
    # stage. Mark it now so it's persisted even if a later stage fails.
    timer.mark("init", params_dependent=False,
               started_at=t_script_start, ended_at=time.time())

    # Parallel combined path: one process per index range does generate +
    # forward in a single pass, then shards are concatenated. Only when both
    # stages are wanted (the standalone re-convolve case stays serial).
    parallel_gen = (int(args.gen_workers or 1) > 1
                    and not args.skip_generate and not args.skip_convolve)
    if parallel_gen:
        with timer.stage("generate", params_dependent=True):
            step_generate_and_convolve_parallel(args)
    else:
        if not args.skip_generate:
            with timer.stage("generate", params_dependent=True):
                step_generate(args)
        else:
            print("STEP 1 skipped (--skip-generate)")

        if not args.skip_convolve:
            with timer.stage("convolve", params_dependent=True):
                step_convolve(args)
        else:
            print("STEP 2 skipped (--skip-convolve)")

    if not args.skip_train:
        with timer.stage("train", params_dependent=True):
            step_train(args)
    else:
        print("STEP 3 skipped (--skip-train)")

    dt = time.perf_counter() - t0_perf
    print(f"\nDone in {dt/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
