"""Each ``Config`` name that stands for a science default equals the default's home, in type and value.

The library reads the homes; ``Config`` keeps the names for the lab's scripts. A name is either computed
from its home or, where ``config.py`` cannot import the home, a copy of it. These rows keep both from
drifting.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

import pytest

from euclid_polish import instrument
from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import core as psf_core
from euclid_polish.psf import star_clusters
from euclid_polish.psf.psf_extractor import PSFExtractionConfig
from euclid_polish.sky.generation import lens_population, profiles, tng_lenses
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.observation import bright_star_recipe, noise, saturation
from euclid_polish.sky.observation.artifacts import ArtifactConfig
from euclid_polish.tng import redshift, renderer
from euclid_polish.visualization import color
from tests._homes import same

VIS = EUCLID["VIS"]
SATURATION_SHAPE = inspect.signature(saturation.StarSaturationModel.__init__).parameters
COSMOLOGY = inspect.signature(redshift.comoving_distance_mpc).parameters
COMPACTNESS = inspect.signature(redshift.compactness_factor).parameters
DRIFT = inspect.signature(redshift.band_drift_factors).parameters
FABER_JACKSON = inspect.signature(redshift.sigma_v_from_stellar_mass).parameters

HOMES: dict[str, Any] = {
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
}


@pytest.mark.parametrize("name", sorted(HOMES))
def test_config_name_equals_its_home(name):
    # A dotted name reaches into a nested group such as Config.Color.
    assert same(functools.reduce(getattr, name.split("."), Config), HOMES[name])
