"""Each ``Config`` name that stands for a science default equals the default's home, in type and value.

The library reads the homes; ``Config`` keeps the names for the lab's scripts. A name is either computed
from its home or, where ``config.py`` cannot import the home, a copy of it. ``config.py`` is in the lowest
layer of the library, and the homes of the copies are in higher layers or in the lab, which the library
never imports. These rows keep both from drifting, and no module of the library reads a copy, because a
write to it would not reach the home.

The defaults of the training settings that ``Config`` names are written once, in
``euclid_polish/_training_defaults.py``: the fields of the settings, ``Config``, the training observation
recipe and the target blur name them there.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
from pathlib import Path
from typing import Any

import pytest

from euclid_polish import _training_defaults, instrument
from euclid_polish.config import Config
from euclid_polish.forward.recipes import RECIPES, TRAIN_SATURATION_MASK_PROB_MAX
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import core as psf_core
from euclid_polish.sky.generation import lens_population, profiles, tng_lenses
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.observation import bright_star_recipe, noise, saturation
from euclid_polish.sky.observation.artifacts import ArtifactConfig
from euclid_polish.tng import redshift, renderer
from euclid_polish.training import data, run_setup, settings, smooth_light, steps, target_blur, trainer
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.models import common
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.spike_guard import SpikeLimits
from euclid_polish.visualization import color
from euclid_polish_lab.psf import star_clusters
from euclid_polish_lab.psf.psf_extractor import PSFExtractionConfig
from tests._homes import same

REPOSITORY = Path(__file__).resolve().parent.parent

VIS = EUCLID["VIS"]
SATURATION_SHAPE = inspect.signature(saturation.StarSaturationModel.__init__).parameters
COSMOLOGY = inspect.signature(redshift.comoving_distance_mpc).parameters
COMPACTNESS = inspect.signature(redshift.compactness_factor).parameters
DRIFT = inspect.signature(redshift.band_drift_factors).parameters
FABER_JACKSON = inspect.signature(redshift.sigma_v_from_stellar_mass).parameters
TRAINING = RECIPES["training"]
LIVE_FORWARD = inspect.signature(OnTheFlyForward.__init__).parameters

#: The ``Config`` names of training settings, with the setting's name. ``euclid_polish._training_defaults``
#: holds their values under the setting's name in upper case. No program reads these ``Config`` names except
#: the readers that ``CONFIG_READERS`` and ``READ_BY_THE_LAB`` name; programs read the default with
#: ``setting_default``.
SETTING_NAMES: dict[str, str] = {
    "TRAIN_PSF_WARP_PROB": "psf_warp_prob",
    "TRAIN_PSF_WARP_ALPHA_MAX": "psf_warp_alpha_max",
    "TRAIN_PSF_WARP_SIGMA": "psf_warp_sigma",
    "TRAIN_SATURATION_MASK_PROB": "saturation_mask_prob",
    "TRAIN_BLANK_PIXELS": "blank_pixels",
    "TARGET_PSF_FWHM_ARCSEC": "target_psf_fwhm_arcsec",
    "TRAIN_NISP_ARTEFACTS": "nisp_artefacts",
    "TRAIN_GALAXY_BLUR_PROB": "galaxy_blur_prob",
    "TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC": "galaxy_blur_fwhm_max",
    "TRAIN_GALAXY_FLUX_SCALE_PROB": "galaxy_flux_scale_prob",
    "TRAIN_SMOOTH_LIGHT_PROB": "smooth_light_prob",
    "DEFAULT_NUM_RES_BLOCKS": "num_res_blocks",
    "DEFAULT_TRAIN_STEPS": "steps",
    "DEFAULT_BATCH_SIZE": "batch_size",
    "DEFAULT_EVALUATE_EVERY": "evaluate_every",
    "LR_PEAK": "lr_peak",
    "LR_FINAL": "lr_final",
    "LR_WARMUP_STEPS": "lr_warmup_steps",
    "PLATEAU_LR_ENABLED": "plateau_lr_enabled",
    "PLATEAU_LR_FACTOR": "plateau_lr_factor",
    "PLATEAU_LR_PATIENCE": "plateau_lr_patience",
    "PLATEAU_LR_MIN_DELTA": "plateau_lr_min_delta",
    "PLATEAU_LR_MIN_DELTA_REL": "plateau_lr_min_delta_rel",
    "PLATEAU_LR_COOLDOWN": "plateau_lr_cooldown",
    "PLATEAU_LR_MIN_LR": "plateau_lr_min_lr",
    "PLATEAU_LR_METRIC": "plateau_lr_metric",
    "PLATEAU_ROLLBACK_MIN_GAP": "plateau_rollback_min_gap",
    "PLATEAU_LR_RECOVERY": "plateau_lr_recovery",
    "TRAIN_STEPS_PER_CALL": "steps_per_call",
    "TRAIN_DEVICE_PREFETCH": "device_prefetch",
}

#: The names that config.py computes from their home, so a write to one is never a stale copy.
COMPUTED: dict[str, Any] = {
    # euclid_polish.instrument
    "AB_ZP_UJY": instrument.AB_ZP_UJY,
    "VIS_PIXEL_SCALE_ARCSEC": EUCLID.lr_scale_arcsec,
    "DEFAULT_PIXEL_SCALE": EUCLID.hr_scale_arcsec,
    "DEFAULT_REBIN_FACTOR": EUCLID.rebin,
    "BAND_VIS": EUCLID["VIS"],
    "BAND_Y_E": EUCLID["Y_E"],
    "BAND_J_E": EUCLID["J_E"],
    "BAND_H_E": EUCLID["H_E"],
    "BANDS": EUCLID.bands,
    "LR_INPUT_BAND_NAMES": EUCLID.band_names,
    "HR_TARGET_BAND_NAMES": EUCLID.band_names,
    "NUM_LR_CHANNELS": len(EUCLID.bands),
    "NUM_HR_CHANNELS": len(EUCLID.bands),
    "EXPOSURE_TIME_S": VIS.exposure_time_s,
    "N_EXPOSURES": VIS.n_exposures,
    "T_TOTAL_S": VIS.t_total_s,
    "READ_NOISE_E": VIS.read_noise_e,
    "DARK_E_PER_S_PER_PIX": VIS.dark_e_per_s_per_pix,
    "SKY_MAG_AB_ARCSEC2": VIS.sky_mag_ab_arcsec2,
    "VIS_AB_ZP_E_PER_S": VIS.zeropoint_ab_e_per_s,
    "SIM_VIS_ZEROPOINT_E": VIS.sim_zeropoint_e,
    "SKY_E_PER_S_PER_ARCSEC2": VIS.sky_e_per_s_per_arcsec2,
    "STRETCH_SCALE_E": VIS.asinh_stretch_scale_e,
    "JWST_PARTNER_FILTER": instrument.JWST_PARTNER_FILTER,
    "COSMOS2025_BAND_TO_CATALOG_COLUMN": instrument.COSMOS2025_BAND_TO_CATALOG_COLUMN,
    "NISP_RESAMPLE_KERNEL": instrument.NISP_RESAMPLE_KERNEL,
    "VIS_SATURATION_GAIN_E_PER_ADU": instrument.VIS_SATURATION_GAIN_E_PER_ADU,
    "VIS_SATURATION_BLOOMING_ADU": instrument.VIS_SATURATION_BLOOMING_ADU,
    "STAR_SATURATION_WELL_E": instrument.STAR_SATURATION_WELL_E,
    "PSNR_PEAK_MAG": instrument.PSNR_PEAK_MAG,
    "PSNR_PEAK_E": instrument.PSNR_PEAK_E,
    "PSNR_PEAK_STRETCHED": instrument.PSNR_PEAK_STRETCHED,
    # euclid_polish._training_defaults, which the fields of these settings read too
    **{name: settings.setting_default(setting) for name, setting in SETTING_NAMES.items()},
}

#: The names that config.py copies, because it cannot import their home.
COPIES: dict[str, Any] = {
    # euclid_polish.psf
    "PSF_FLOOR_PERCENTILE": psf_core.PSF_FLOOR_PERCENTILE,
    "PSF_TAPER_INNER_FRAC": psf_core.PSF_TAPER_INNER_FRAC,
    "PSF_TAPER_OUTER_FRAC": psf_core.PSF_TAPER_OUTER_FRAC,
    "PSF_HALF_SUPPORT_FWHM_FACTOR": psf_core.PSF_HALF_SUPPORT_FWHM_FACTOR,
    "PSF_MIN_HALF_PIXELS": psf_core.PSF_MIN_HALF_PIXELS,
    "DEFAULT_PSF_FITS_FILENAME": psf_core.DEFAULT_PSF_FITS_FILENAME,
    "PSF_STARS_PER_CLUSTER": star_clusters.PSF_STARS_PER_CLUSTER,
    "PSF_MIN_STARS_PER_CLUSTER": star_clusters.PSF_MIN_STARS_PER_CLUSTER,
    "DEFAULT_PSF_SIZE": PSFExtractionConfig.psf_size,
    "DEFAULT_PSF_FWHM": PSFExtractionConfig.fwhm,
    "DEFAULT_PSF_THRESHOLD": PSFExtractionConfig.threshold,
    "DEFAULT_PSF_MAX_ITERS": PSFExtractionConfig.max_iters,
    "DEFAULT_PSF_ACCURACY": PSFExtractionConfig.accuracy,
    "PSF_FAST_EPSF_BUILDER": PSFExtractionConfig.fast_builder,
    # euclid_polish.sky.observation.artifacts
    "CR_RATE_PER_S_PER_CM2": ArtifactConfig.cr_rate_per_s_per_cm2,
    "CR_CHARGE_MEDIAN_E": ArtifactConfig.cr_charge_median_e,
    "HOT_PIXEL_FRACTION": ArtifactConfig.hot_pixel_fraction,
    "HOT_PIXEL_CHARGE_MEAN_E": ArtifactConfig.hot_pixel_charge_mean_e,
    "DEAD_PIXEL_FRACTION": ArtifactConfig.dead_pixel_fraction,
    "DEAD_PIXEL_JITTER_SIGMA": ArtifactConfig.dead_pixel_jitter_sigma,
    "STREAK_RATE_PER_KPIX2": ArtifactConfig.streak_rate_per_kpix2,
    "STREAK_LENGTH_MEAN_PIX": ArtifactConfig.streak_length_mean_pix,
    "STREAK_LENGTH_MIN_PIX": ArtifactConfig.streak_length_min_pix,
    "STREAK_LENGTH_MAX_PIX": ArtifactConfig.streak_length_max_pix,
    "STREAK_WIDTH_PIX_MIN": ArtifactConfig.streak_width_pix_min,
    "STREAK_WIDTH_PIX_MAX": ArtifactConfig.streak_width_pix_max,
    "STREAK_AMP_SIGMA_MIN": ArtifactConfig.streak_amp_sigma_min,
    "STREAK_AMP_SIGMA_MAX": ArtifactConfig.streak_amp_sigma_max,
    # euclid_polish.sky.observation.noise
    "NOISE_MODEL": noise.NOISE_MODEL,
    "NOISE_TEXTURE_JITTER_EXPOSURES": noise.NoiseTextureJitter.exposures,
    "NOISE_TEXTURE_JITTER_WHITE_MAX": noise.NoiseTextureJitter.white_max,
    # euclid_polish.sky.observation.saturation
    "SATURATION_MASK_PROB_BRIGHT": saturation.SATURATION_MASK_PROB_BRIGHT,
    "SATURATION_MASK_RAMP_WELL_RATIOS": saturation.SATURATION_MASK_RAMP_WELL_RATIOS,
    "SATURATION_EXTENDED_WELL_FACTOR": saturation.SATURATION_EXTENDED_WELL_FACTOR,
    "STAR_SATURATION_RECT_MIN_PX": SATURATION_SHAPE["rect_min_px"].default,
    "STAR_SATURATION_RECT_MAX_PX": SATURATION_SHAPE["rect_max_px"].default,
    "STAR_SATURATION_MAX_RECTS": SATURATION_SHAPE["max_rects"].default,
    # euclid_polish.sky.observation.bright_star_recipe
    "TRAIN_INFIELD_BRIGHT_MAG_MIN": bright_star_recipe.TRAIN_INFIELD_BRIGHT_MAG_MIN,
    # euclid_polish.sky.generation.profiles
    "SERSIC_CORE_RADIUS_R_E": profiles.SERSIC_CORE_RADIUS_R_E,
    "SERSIC_CSUB_FAST_PATH_THRESHOLD": profiles.SERSIC_CSUB_FAST_PATH_THRESHOLD,
    "SERSIC_CSUB_BASE_BY_N": profiles.SERSIC_CSUB_BASE_BY_N,
    "SERSIC_CSUB_COMPACTNESS_BUMPS": profiles.SERSIC_CSUB_COMPACTNESS_BUMPS,
    "SERSIC_CSUB_MAX_CAP": profiles.SERSIC_CSUB_MAX_CAP,
    "SERSIC_STAMP_RADIUS_R_E_LOW_N": profiles.SERSIC_STAMP_RADIUS_R_E_LOW_N,
    "SERSIC_STAMP_RADIUS_R_E_MID_N": profiles.SERSIC_STAMP_RADIUS_R_E_MID_N,
    "SERSIC_STAMP_RADIUS_R_E_HIGH_N": profiles.SERSIC_STAMP_RADIUS_R_E_HIGH_N,
    "SERSIC_STAMP_RADIUS_MIN_PIX": profiles.SERSIC_STAMP_RADIUS_MIN_PIX,
    # euclid_polish.sky.generation.sky_config
    "DEFAULT_IMAGE_SIZE": SkySimulatorConfig.image_size,
    "GALAXY_DENSITY_ARCMIN2": SkySimulatorConfig.galaxy_density_arcmin2,
    "DEFAULT_STAR_DENSITY_ARCMIN2": SkySimulatorConfig.star_density_arcmin2,
    "LENS_DENSITY_ARCMIN2": SkySimulatorConfig.lens_density_arcmin2,
    "LENS_SIGMA_V_MIN_KMS": SkySimulatorConfig.lens_sigma_v_min_kms,
    "LENS_SIGMA_V_MAX_KMS": SkySimulatorConfig.lens_sigma_v_max_kms,
    "LENS_THETA_E_MIN_RE_RATIO": SkySimulatorConfig.lens_theta_e_min_re_ratio,
    # euclid_polish.sky.generation.lens_population and tng_lenses
    "LENS_Z_LENS_MIN": lens_population.LENS_Z_LENS_MIN,
    "LENS_Z_LENS_MAX": lens_population.LENS_Z_LENS_MAX,
    "LENS_Z_SOURCE_OFFSET": lens_population.LENS_Z_SOURCE_OFFSET,
    "LENS_Z_SOURCE_MAX": lens_population.LENS_Z_SOURCE_MAX,
    "LENS_AXIS_RATIO_MIN": lens_population.LENS_AXIS_RATIO_MIN,
    "LENS_AXIS_RATIO_MAX": lens_population.LENS_AXIS_RATIO_MAX,
    "LENS_EXT_SHEAR_SIGMA": lens_population.LENS_EXT_SHEAR_SIGMA,
    "LENS_SOURCE_OFFSET_FRAC": lens_population.LENS_SOURCE_OFFSET_FRAC,
    "LENS_SHOWABLE_THETA_E_FRAC": tng_lenses.LENS_SHOWABLE_THETA_E_FRAC,
    "LENS_SHOWABLE_MIN_SRC_VIS_E": tng_lenses.LENS_SHOWABLE_MIN_SRC_VIS_E,
    # euclid_polish.tng.redshift and renderer
    "LENS_COSMOLOGY_H0": COSMOLOGY["H0"].default,
    "LENS_COSMOLOGY_OMEGA_M": COSMOLOGY["Omega_m"].default,
    "LENS_COSMOLOGY_OMEGA_L": COSMOLOGY["Omega_L"].default,
    "TNG_COMPACT_C0": COMPACTNESS["c0"].default,
    "TNG_COMPACT_BETA": COMPACTNESS["beta"].default,
    "TNG_DRIFT_SIGMA0": DRIFT["sigma0"].default,
    "TNG_DRIFT_SIGMA_SLOPE": DRIFT["sigma_slope"].default,
    "TNG_DRIFT_PARAMETRIC_K": DRIFT["parametric_k"].default,
    "LENS_FJ_SIGMA_REF_KMS": FABER_JACKSON["sigma_ref_kms"].default,
    "LENS_FJ_MSTAR_REF_MSUN": FABER_JACKSON["mstar_ref_msun"].default,
    "LENS_FJ_SLOPE": FABER_JACKSON["slope"].default,
    "LENS_FJ_SCATTER_DEX": FABER_JACKSON["scatter_dex"].default,
    "LENS_SIGMA_V_CLIP_KMS": FABER_JACKSON["clip_kms"].default,
    "TNG_SB_TRUNCATE_MAG_ARCSEC2": renderer.TNG_SB_TRUNCATE_MAG_ARCSEC2,
    # euclid_polish.visualization.color
    "Color.SOLAR_AB_MAG": color.SOLAR_AB_MAG,
    "Color.RGB_SCHEMES": color.RGB_SCHEMES,
    "Color.PIVOT_WAVELENGTH_UM": color.PIVOT_WAVELENGTH_UM,
    # euclid_polish.forward.recipes: the bright-star switches of the training observation recipe
    "TRAIN_BRIGHT_STAR_FAR_FIELD": TRAINING["bright_star_far_field"],
    "TRAIN_NISP_PSF_TAPER": TRAINING["nisp_psf_taper"],
    "TRAIN_OFF_FIELD_STARS": TRAINING["off_field_stars"],
    "TRAIN_BRIGHT_STAR_TRAILS": TRAINING["bright_star_trails"],
    "TRAIN_SATURATION_MASK_PROB_MAX": TRAIN_SATURATION_MASK_PROB_MAX,
    # euclid_polish.training.settings
    "TRAIN_GALAXY_FLUX_SCALE_RANGE": settings.TRAIN_GALAXY_FLUX_SCALE_RANGE,
    # euclid_polish.training: the modules beside the settings
    "TARGET_PSF_FWHM_MAX_ARCSEC": target_blur.TARGET_PSF_FWHM_MAX_ARCSEC,
    "TRAIN_SMOOTH_LIGHT_RE_ARCSEC": smooth_light.TRAIN_SMOOTH_LIGHT_RE_ARCSEC,
    "TRAIN_SMOOTH_LIGHT_SERSIC_N": smooth_light.TRAIN_SMOOTH_LIGHT_SERSIC_N,
    "TRAIN_SMOOTH_LIGHT_AXIS_RATIO": smooth_light.TRAIN_SMOOTH_LIGHT_AXIS_RATIO,
    "TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA": smooth_light.TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA,
    "TRAIN_SMOOTH_LIGHT_COLOUR": smooth_light.TRAIN_SMOOTH_LIGHT_COLOUR,
    "TRAIN_SMOOTH_LIGHT_COLOUR_JITTER_MAG": smooth_light.TRAIN_SMOOTH_LIGHT_COLOUR_JITTER_MAG,
    "TRAIN_INFIELD_BRIGHT_STARS": LIVE_FORWARD["infield_bright_stars"].default,
    "DEFAULT_HR_CROP_SIZE": data.DEFAULT_HR_CROP_SIZE,
    "TRAIN_PREFETCH_BATCHES": data.TRAIN_PREFETCH_BATCHES,
    "DEFAULT_VALIDATE_IMAGES": trainer.DEFAULT_VALIDATE_IMAGES,
    "PLATEAU_ROLLBACK_MIN_EVALS": run_setup.PLATEAU_ROLLBACK_MIN_EVALS,
    "NONNEG_SR_WEIGHT": Penalties.nonneg_weight,
    "GRAD_CLIP_NORM": steps.GRAD_CLIP_NORM,
    "GRAD_SPIKE_SKIP_NORM": SpikeLimits.skip_norm,
    "GRAD_SPIKE_RELATIVE": SpikeLimits.relative,
    "GRAD_SPIKE_SKIP_WARMUP_STEPS": SpikeLimits.warmup_steps,
    "GRAD_SPIKE_BASELINE_WINDOWS": SpikeLimits.baseline_windows,
    "GRAD_SPIKE_MAX_ROLLBACKS": SpikeLimits.max_rollbacks,
    "GRAD_SPIKE_MAX_LR_HALVINGS": SpikeLimits.max_lr_halvings,
    "SINH_STRETCH_CLIP": common.SINH_STRETCH_CLIP,
}

HOMES: dict[str, Any] = COMPUTED | COPIES

@pytest.mark.parametrize("name", sorted(HOMES))
def test_config_name_equals_its_home(name):
    # A dotted name reaches into a nested group such as Config.Color.
    assert same(functools.reduce(getattr, name.split("."), Config), HOMES[name])


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(REPOSITORY).with_suffix("").parts).removesuffix(".__init__")


def _library_modules() -> list[Path]:
    """The source files of the library: euclid_polish without config.py. The lab may read the copies."""
    return [path for path in sorted((REPOSITORY / "euclid_polish").rglob("*.py"))
            if _module_name(path) != "euclid_polish.config"]


def test_no_library_module_reads_a_copy():
    # "Config.NAME" with NAME a copy, also as the head of a longer chain or with spaces around the dot.
    copy = re.compile(r"\bConfig\s*\.\s*(" + "|".join(re.escape(name).replace(r"\.", r"\s*\.\s*")
                                                     for name in sorted(COPIES, key=len, reverse=True))
                      + r")\b")
    readers = {f"{_module_name(path)}: {found[1]}" for path in _library_modules()
               for found in copy.finditer(path.read_text(encoding="utf-8"))}
    assert not sorted(readers)


@pytest.mark.parametrize("setting", sorted(SETTING_NAMES.values()))
def test_the_home_holds_the_default_of_a_setting(setting):
    assert same(getattr(_training_defaults, setting.upper()), settings.setting_default(setting))


def test_the_home_holds_only_defaults_of_settings():
    names = {name for name in vars(_training_defaults) if not name.startswith("_")}
    assert names == {setting.upper() for setting in SETTING_NAMES.values()}


def _parse(path: str) -> ast.Module:
    return ast.parse((REPOSITORY / path).read_text(encoding="utf-8"))


def _assigned(body: list[ast.stmt]) -> dict[str, ast.expr]:
    """Each name that the statements assign, with what it is set to."""
    found: dict[str, ast.expr] = {}
    for node in body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found[node.target.id] = node.value
    return found


def _class_bodies(tree: ast.Module) -> dict[str, list[ast.stmt]]:
    return {node.name: node.body for node in tree.body if isinstance(node, ast.ClassDef)}


def _names_the_home(value: ast.expr, alias: str, name: str) -> bool:
    return (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
            and value.value.id == alias and value.attr == name)


def test_each_training_default_is_written_once():
    # The value is a literal only in _training_defaults.py; the field and Config both name it there. The
    # ``absent`` of a field stays a literal of its own: what continuing an old member used.
    home = _assigned(_parse("euclid_polish/_training_defaults.py").body)
    fields = {name: value for body in _class_bodies(_parse("euclid_polish/training/settings.py")).values()
              for name, value in _assigned(body).items()}
    config = _assigned(_class_bodies(_parse("euclid_polish/config.py"))["Config"])
    wrong = [f"_training_defaults.py: {name} is not a literal" for name, value in home.items()
             if not isinstance(value, ast.Constant)]
    for name, setting in SETTING_NAMES.items():
        call = fields[setting]
        if not (isinstance(call, ast.Call) and call.args
                and _names_the_home(call.args[0], "defaults", setting.upper())):
            wrong.append(f"training/settings.py: the default of {setting}")
        absent = [keyword.value for keyword in getattr(call, "keywords", []) if keyword.arg == "absent"]
        if absent and not isinstance(absent[0], ast.Constant):
            wrong.append(f"training/settings.py: the absent value of {setting}")
        if not _names_the_home(config[name], "training_defaults", setting.upper()):
            wrong.append(f"config.py: Config.{name}")
    assert wrong == []


#: The settings whose defaults the training observation recipe, RECIPES["training"] of
#: euclid_polish/forward/recipes.py, holds under the setting's name, for generation.
RECIPE_SETTINGS = ("psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob", "blank_pixels")


def _training_recipe() -> dict[str, ast.expr]:
    """The entries of RECIPES["training"], key to value."""
    recipes = _assigned(_parse("euclid_polish/forward/recipes.py").body)["RECIPES"]
    named = next(node for node in ast.walk(recipes) if isinstance(node, ast.Dict))
    training = next(value for key, value in zip(named.keys, named.values, strict=True)
                    if isinstance(key, ast.Constant) and key.value == "training")
    assert isinstance(training, ast.Call) and isinstance(training.args[0], ast.Dict)
    return {key.value: value for key, value in zip(training.args[0].keys, training.args[0].values, strict=True)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)}


def test_the_recipe_and_the_target_blur_name_the_home():
    # They keep their names for generation and for the lab, and read the value in _training_defaults.py.
    recipe = _training_recipe()
    wrong = [f"forward/recipes.py: RECIPES['training'][{setting!r}]" for setting in RECIPE_SETTINGS
             if not _names_the_home(recipe[setting], "defaults", setting.upper())]
    blur = _assigned(_parse("euclid_polish/training/target_blur.py").body)["TARGET_PSF_FWHM_ARCSEC"]
    if not _names_the_home(blur, "defaults", "TARGET_PSF_FWHM_ARCSEC"):
        wrong.append("training/target_blur.py: TARGET_PSF_FWHM_ARCSEC")
    assert wrong == []


#: The files that may read these names. run_pipeline.py starts its generation stage without the training
#: package (tests/test_run_pipeline_lazy_imports.py), so its training flags take the Config names.
CONFIG_READERS = {"euclid_polish/config.py", "scripts/run_pipeline.py"}

#: The names that the lab reads from Config, so that a write to one reaches it: the lab's menu, console
#: helpers and evaluations blur their targets with Config.TARGET_PSF_FWHM_ARCSEC.
READ_BY_THE_LAB = {"TARGET_PSF_FWHM_ARCSEC"}


def test_no_program_reads_a_config_name_of_a_training_setting():
    def names(folder: str) -> re.Pattern[str]:
        read = sorted(set(SETTING_NAMES) - (READ_BY_THE_LAB if folder == "euclid_polish_lab" else set()),
                      key=len, reverse=True)
        return re.compile(r"\bConfig\s*\.\s*(" + "|".join(read) + r")\b")

    readers = {f"{path.relative_to(REPOSITORY)}: Config.{found[1]}, use setting_default({SETTING_NAMES[found[1]]!r})"
               for folder in ("euclid_polish", "euclid_polish_lab", "scripts")
               for path in sorted((REPOSITORY / folder).rglob("*.py"))
               if str(path.relative_to(REPOSITORY)) not in CONFIG_READERS
               for found in names(folder).finditer(path.read_text(encoding="utf-8"))}
    assert not sorted(readers)
