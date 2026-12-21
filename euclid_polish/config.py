"""
Central configuration for EuclidPolish.

:class:`Config` holds the constants that several modules share: paths, defaults, instrument values and
training settings. Each constant carries a short reason, its unit and, for a measured number, its source.
How the values came about is in ``docs/decisions/config.md``, under headings with the same topics.
"""

import os
from dataclasses import dataclass
from typing import ClassVar, Self, TypeGuard

from euclid_polish import _training_defaults as training_defaults
from euclid_polish import instrument
from euclid_polish.instrument import EUCLID, Band
from euclid_polish.settings import (
    DATA_PATHS,
    DataPath,
    Settings,
    _clear_process_value,
    _set_process_value,
    _settings_for,
    read_flag,
)

#: Name of :class:`~euclid_polish.instrument.Band` in code that predates ``instrument.py``.
BandConfig = Band


class _FromSettings(str):
    """A machine name of :class:`Config`. Read on the class, it is its setting now (:func:`get_settings`).

    The text itself is what the environment gave at import, or the value last written. Only tools that read
    the class namespace see it: ``vars(Config)``, and monkeypatch and mock, which put it back on undo. So
    ``vars(Config)`` can differ from what a read gives: after a write to ``DATA_DIR`` it keeps the old text
    of the data paths that follow it. Read names on the class.
    """

    setting: str
    written: bool

    def __new__(cls, text: str, setting: str, *, written: bool) -> Self:
        name = super().__new__(cls, text)
        name.setting, name.written = setting, written
        return name

    def __get__(self, instance: object, owner: type | None = None) -> str:
        return _setting_text(self.setting, _settings_for(self.setting))


def _is_data_path(setting: str) -> TypeGuard[DataPath]:
    return setting in DATA_PATHS


def _setting_text(setting: str, settings: Settings) -> str:
    """A folder field or a data path of ``settings``."""
    value = settings.path(setting) if _is_data_path(setting) else getattr(settings, setting)
    if not isinstance(value, str):
        raise TypeError(f"setting {setting} is not a folder")
    return value


def _machine(setting: str) -> _FromSettings:
    """A machine name of :class:`Config` for ``setting``, with the text that the environment gives now."""
    text = _setting_text(setting, _settings_for(setting, explicit=False))
    return _FromSettings(text, setting, written=False)


def _write(current: _FromSettings, value: object) -> _FromSettings:
    """Set the setting of ``current`` to ``value`` for the whole process.

    A machine name that monkeypatch or mock puts back restores the state it stands for: the written value, or
    no explicit value at all.
    """
    if isinstance(value, _FromSettings) and value.setting == current.setting:
        if value.written:
            _set_process_value(value.setting, str(value))
        else:
            _clear_process_value(value.setting)
        return value
    stored = _set_process_value(current.setting, value)
    return _FromSettings(str(stored), current.setting, written=True)


class _ConfigType(type):
    """The class of :class:`Config`: a write to a machine name sets its setting, and a delete forgets it."""

    def __setattr__(cls, name: str, value: object) -> None:
        current = cls.__dict__.get(name)
        super().__setattr__(name, _write(current, value) if isinstance(current, _FromSettings) else value)

    def __delattr__(cls, name: str) -> None:
        current = cls.__dict__.get(name)
        if not isinstance(current, _FromSettings):
            super().__delattr__(name)
            return
        _clear_process_value(current.setting)
        super().__setattr__(name, _machine(current.setting))


def _folder_name(path: DataPath) -> str:
    """The name of the folder of a data path, which ``euclid_polish.settings`` declares."""
    return DATA_PATHS[path][-1]


class Config(metaclass=_ConfigType):
    """Configuration constants for EuclidPolish.

    Names ending in ``_E`` are electrons, summed over the exposure stack unless the comment says
    otherwise. "LR" pixels are 0.10" and "HR" pixels 0.05" on a side.

    The folders and data paths are machine settings (:mod:`euclid_polish.settings`): reading one gives
    ``get_settings()`` now, writing one sets it for the whole process, and deleting one forgets the written
    value. A data path that was not written follows ``DATA_DIR``. New code uses :func:`get_settings`.

    A science default has one home, the module that uses it. A name here is computed from its home where
    this module may import it, and is otherwise a literal copy: this module sits in the lowest layer, so it
    imports no higher library module and never the lab. ``tests/test_config_homes.py`` keeps each copy equal
    to its home, and no library module reads a copy.

    The defaults of 24 training settings (the depth, the NISP artefacts, the scene augmentations, the schedule
    and two execution settings) are computed from :mod:`euclid_polish._training_defaults`, which the settings
    fields read too. Both bind the value at import, so a write to such a name changes only ``Config``, and the
    flag defaults of ``scripts/run_pipeline.py`` for the four names it reads: the training reads its settings.
    The defaults of the observation recipe (PSF warp, saturation mask, blank pixels) and of the target PSF
    stay in ``RECIPES["training"]`` and ``training.target_blur``, and the names here are copies of them.
    """

    # =====================================================================
    # Data paths
    # =====================================================================

    # Root of every data folder (cutouts, PSFs, TFRecords, figures). Jobs point it at scratch storage
    # through the environment.
    DATA_DIR: str = _machine("data_dir")
    COSMOS_POPULATION_PRIOR_PATH: str = _machine("cosmos_population_prior_path")
    JOINT_GALAXY_POPULATION_FIT_PATH: str = _machine("joint_galaxy_population_fit_path")
    EUCLID_POPULATION_CATALOG_PATH: str = _machine("euclid_population_catalog_path")
    EUCLID_POPULATION_META_PATH: str = _machine("euclid_population_meta_path")
    EUCLID_PHZ_PDF_PATH: str = _machine("euclid_phz_pdf_path")

    COSMOS2025_CATALOG_PATH: str = _machine("cosmos2025_catalog_path")
    COSMOS2025_HDU_PHOTOMETRY = 1       # PHOTOMETRY HOTCOLD AND SE++
    COSMOS2025_HDU_LEPHARE    = 2       # LEPHARE photo-z + physical params
    COSMOS2025_HDU_BD         = 6       # B+D bulge+disk decomposition
    DEFAULT_OUTPUT_DIR: str = _machine("default_output_dir")
    EUCLID_PSF_DIR: str = _machine("euclid_psf_dir")
    CATALOG_FILE = "stars.csv"
    CUTOUTS_SUBDIR = "cutouts"

    # Visualization output
    VIS_DIR: str = _machine("vis_dir")
    VIS_CUTOUTS_DIR: str = _machine("vis_cutouts_dir")
    VIS_PSF_DIR: str = _machine("vis_psf_dir")
    VIS_CLEAN_DIR: str = _machine("vis_clean_dir")
    VIS_DIRTY_DIR: str = _machine("vis_dirty_dir")
    VIS_STAR_POSITIONS: str = _machine("vis_star_positions")

    # Folder of the older, unversioned TFRecords. Current records are in RECORDS_DIR_V2.
    RECORDS_DIR: str = _machine("records_dir")

    # =====================================================================
    # Command-line defaults and text output
    # =====================================================================

    DEFAULT_CUTOUT_SIZE = 512           # VIS pixels
    DEFAULT_MAGNITUDE_LIMIT = 20.0      # AB mag

    SUCCESS_PREFIX = "✓"
    ERROR_PREFIX = "✗"
    HEADER_WIDTH = 60                   # characters

    # =====================================================================
    # Sky generation
    # =====================================================================

    # Copies of the defaults of SkySimulatorConfig (euclid_polish/sky/generation/sky_config.py):
    # DEFAULT_IMAGE_SIZE, GALAXY_DENSITY_ARCMIN2 and DEFAULT_STAR_DENSITY_ARCMIN2, and of the largest target
    # blur, TARGET_PSF_FWHM_MAX_ARCSEC of euclid_polish/training/target_blur.py. The library reads those
    # homes. TARGET_PSF_FWHM_ARCSEC is computed from euclid_polish._training_defaults.
    DEFAULT_IMAGE_SIZE           = 256      # HR pixels
    DEFAULT_PIXEL_SCALE          = EUCLID.hr_scale_arcsec     # arcsec / HR pixel
    TARGET_PSF_FWHM_ARCSEC      = training_defaults.TARGET_PSF_FWHM_ARCSEC
    TARGET_PSF_FWHM_MAX_ARCSEC  = 2.0
    GALAXY_DENSITY_ARCMIN2 = 100.0
    DEFAULT_STAR_DENSITY_ARCMIN2 = 5.0e3 / 3600.0   # ≈ 1.389/arcmin²
    DEFAULT_NIMAGES              = 100

    # =====================================================================
    # Empirical PSFs: cleaning and extraction
    # =====================================================================

    # Copies of the cleaning defaults in euclid_polish.psf.core; the library reads psf.core.
    PSF_FLOOR_PERCENTILE = 0.0
    PSF_TAPER_INNER_FRAC = 0.82
    PSF_TAPER_OUTER_FRAC = 0.98

    # Copies of the region sizes in euclid_polish_lab.psf.star_clusters; the lab reads star_clusters.
    PSF_STARS_PER_CLUSTER = 400
    PSF_MIN_STARS_PER_CLUSTER = 200

    # =====================================================================
    # Observation settings of live training
    # =====================================================================

    # The defaults of ObservationSettings and SceneSettings are computed from
    # euclid_polish._training_defaults: the PSF warp, the saturation blackout and the blank pixels, which
    # the training observation recipe RECIPES["training"] of euclid_polish/forward/recipes.py reads too,
    # and TRAIN_NISP_ARTEFACTS, TRAIN_GALAXY_BLUR_*, TRAIN_GALAXY_FLUX_SCALE_PROB and
    # TRAIN_SMOOTH_LIGHT_PROB. The others are copies: of the bright-star switches of that recipe and the
    # TRAIN_SATURATION_MASK_PROB_MAX beside it, of TRAIN_GALAXY_FLUX_SCALE_RANGE of
    # euclid_polish/training/settings.py, the smooth-light draw of euclid_polish/training/smooth_light.py,
    # the in-field switch of OnTheFlyForward (euclid_polish/training/forward_onthefly.py) and the cap of
    # sky/observation/bright_star_recipe.py. The library reads those homes, where the values are explained.
    TRAIN_PSF_WARP_PROB      = training_defaults.PSF_WARP_PROB
    TRAIN_PSF_WARP_ALPHA_MAX = training_defaults.PSF_WARP_ALPHA_MAX
    TRAIN_PSF_WARP_SIGMA     = training_defaults.PSF_WARP_SIGMA
    TRAIN_SATURATION_MASK_PROB = training_defaults.SATURATION_MASK_PROB
    TRAIN_SATURATION_MASK_PROB_MAX = 0.5
    TRAIN_BLANK_PIXELS = training_defaults.BLANK_PIXELS
    TRAIN_BRIGHT_STAR_FAR_FIELD = False
    TRAIN_NISP_PSF_TAPER = False
    TRAIN_OFF_FIELD_STARS = False
    TRAIN_INFIELD_BRIGHT_STARS = False
    TRAIN_INFIELD_BRIGHT_MAG_MIN = 9.0  # AB mag
    TRAIN_BRIGHT_STAR_TRAILS = False
    TRAIN_GALAXY_BLUR_PROB = training_defaults.GALAXY_BLUR_PROB
    TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC = training_defaults.GALAXY_BLUR_FWHM_MAX
    TRAIN_GALAXY_FLUX_SCALE_PROB = training_defaults.GALAXY_FLUX_SCALE_PROB
    TRAIN_GALAXY_FLUX_SCALE_RANGE = (10.0, 100.0)
    TRAIN_SMOOTH_LIGHT_PROB = training_defaults.SMOOTH_LIGHT_PROB
    TRAIN_SMOOTH_LIGHT_RE_ARCSEC = (2.0, 100.0)
    TRAIN_SMOOTH_LIGHT_SERSIC_N = (0.5, 4.0)
    TRAIN_SMOOTH_LIGHT_AXIS_RATIO = (0.2, 1.0)
    TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA = (0.3, 30.0)
    TRAIN_SMOOTH_LIGHT_COLOUR = (1.0, 0.105, 0.145, 0.146)
    TRAIN_SMOOTH_LIGHT_COLOUR_JITTER_MAG = 0.25
    TRAIN_NISP_ARTEFACTS = training_defaults.NISP_ARTEFACTS

    # =====================================================================
    # Saturation: which sources are blacked out
    # =====================================================================

    # Copies of the blackout ramp and the galaxy-light well in euclid_polish/sky/observation/saturation.py,
    # where they are explained; the library reads saturation.py.
    SATURATION_MASK_PROB_BRIGHT = 0.9
    SATURATION_MASK_RAMP_WELL_RATIOS = (5.0, 20.0)
    SATURATION_EXTENDED_WELL_FACTOR = 5.0

    # =====================================================================
    # Instrument and photometry
    # =====================================================================

    # The instrument facts and their sources are in ``euclid_polish/instrument.py``. These names are
    # computed from it, so each fact is written once.
    AB_ZP_UJY                    = instrument.AB_ZP_UJY
    VIS_PIXEL_SCALE_ARCSEC       = EUCLID.lr_scale_arcsec     # arcsec / LR pixel

    BAND_VIS = EUCLID["VIS"]
    BAND_Y_E = EUCLID["Y_E"]
    BAND_J_E = EUCLID["J_E"]
    BAND_H_E = EUCLID["H_E"]

    # The VIS detector and photometry: the scalars of BAND_VIS.
    EXPOSURE_TIME_S              = BAND_VIS.exposure_time_s          # s per nominal frame
    N_EXPOSURES                  = BAND_VIS.n_exposures              # Wide Survey dithers per stack
    T_TOTAL_S                    = BAND_VIS.t_total_s                # s
    READ_NOISE_E                 = BAND_VIS.read_noise_e             # e⁻ RMS per exposure
    DARK_E_PER_S_PER_PIX         = BAND_VIS.dark_e_per_s_per_pix     # e⁻/s/pixel
    SKY_MAG_AB_ARCSEC2           = BAND_VIS.sky_mag_ab_arcsec2       # AB mag/arcsec²
    VIS_AB_ZP_E_PER_S            = BAND_VIS.zeropoint_ab_e_per_s     # AB mag of 1 e⁻/s
    SIM_VIS_ZEROPOINT_E          = BAND_VIS.sim_zeropoint_e          # AB mag of 1 e⁻ over the stack
    SKY_E_PER_S_PER_ARCSEC2      = BAND_VIS.sky_e_per_s_per_arcsec2  # e⁻/s/arcsec²

    # Copy of euclid_polish.sky.observation.noise.NOISE_MODEL, the name of the mosaic noise model; the
    # library reads noise.py.
    NOISE_MODEL = "euclid-q1-mer-noise-levels-dithered-bilinear-median-v6"

    # Band order of the network input and of the target: the model maps band k to band k.
    BANDS = EUCLID.bands
    LR_INPUT_BAND_NAMES = EUCLID.band_names
    HR_TARGET_BAND_NAMES = EUCLID.band_names
    JWST_PARTNER_FILTER = instrument.JWST_PARTNER_FILTER
    NUM_LR_CHANNELS = len(EUCLID.bands)
    NUM_HR_CHANNELS = len(EUCLID.bands)
    COSMOS2025_BAND_TO_CATALOG_COLUMN = instrument.COSMOS2025_BAND_TO_CATALOG_COLUMN
    NISP_RESAMPLE_KERNEL    = instrument.NISP_RESAMPLE_KERNEL

    # =====================================================================
    # Saturation: detector wells (sky/observation/saturation.py)
    # =====================================================================

    # The wells, in electrons of the whole LR stack, and the VIS values they come from.
    VIS_SATURATION_GAIN_E_PER_ADU = instrument.VIS_SATURATION_GAIN_E_PER_ADU   # e⁻/ADU
    VIS_SATURATION_BLOOMING_ADU   = instrument.VIS_SATURATION_BLOOMING_ADU     # ADU per readout
    STAR_SATURATION_WELL_E = instrument.STAR_SATURATION_WELL_E
    # Copies of the keyword defaults of StarSaturationModel (sky/observation/saturation.py): side of a
    # masked rectangle, LR pixels, and how many may overlap. The library reads the keywords.
    STAR_SATURATION_RECT_MIN_PX  = 3
    STAR_SATURATION_RECT_MAX_PX  = 6
    STAR_SATURATION_MAX_RECTS    = 3        # 1..3 overlapping rectangles

    # =====================================================================
    # Network scaling and PSNR
    # =====================================================================

    DEFAULT_REBIN_FACTOR         = EUCLID.rebin   # HR pixels per LR pixel, per side
    # Knee of the asinh stretch, asinh(x / STRETCH_SCALE_E): linear for faint pixels, logarithmic for
    # bright ones. A few times the noise floor, so that the loss weighs faint extended light and not
    # only bright cores.
    STRETCH_SCALE_E              = BAND_VIS.asinh_stretch_scale_e   # e⁻
    # Copy of SINH_STRETCH_CLIP of euclid_polish/training/models/common.py, which the library reads.
    SINH_STRETCH_CLIP            = 20.0

    # Peak of the PSNR: the electrons of a star of this magnitude over the stack.
    PSNR_PEAK_MAG                = instrument.PSNR_PEAK_MAG     # AB mag
    PSNR_PEAK_E                  = instrument.PSNR_PEAK_E
    PSNR_PEAK_STRETCHED          = instrument.PSNR_PEAK_STRETCHED

    # Magnitudes queried to calibrate the star counts (AB). Generation uses the law in the activated
    # stellar artifact, not these limits.
    STAR_MAG_BRIGHT              = 12.0
    STAR_MAG_FAINT               = 25.0

    # =====================================================================
    # Sersic rendering (euclid_polish.sky.generation.profiles)
    # =====================================================================

    # Copies of the sub-pixel and stamp tables in euclid_polish/sky/generation/profiles.py, where they are
    # explained; the library reads profiles.
    SERSIC_CORE_RADIUS_R_E  = 3.0           # units of R_e
    SERSIC_CSUB_FAST_PATH_THRESHOLD = 3
    SERSIC_CSUB_BASE_BY_N = (
        (1.2,  1),
        (2.0,  3),
        (3.5,  9),
        (5.0, 15),
        (1e9, 21),
    )
    SERSIC_CSUB_COMPACTNESS_BUMPS = (
        (2.0, 1.2, "x2_plus_1"),
        (6.0, 3.0, 6),
        (10.0, 2.0, 2),
    )
    SERSIC_CSUB_MAX_CAP = 41
    SERSIC_STAMP_RADIUS_R_E_LOW_N    = 8.0    # n ≤ 1.5
    SERSIC_STAMP_RADIUS_R_E_MID_N    = 12.0   # 1.5 < n ≤ 3
    SERSIC_STAMP_RADIUS_R_E_HIGH_N   = 18.0   # n > 3
    SERSIC_STAMP_RADIUS_MIN_PIX      = 8.0    # pixels, whatever R_e is

    # =====================================================================
    # Training: gradient guards
    # =====================================================================

    # Copies of GRAD_CLIP_NORM of euclid_polish/training/steps.py and of the fields of SpikeLimits
    # (euclid_polish/training/spike_guard.py), which the library reads.
    GRAD_CLIP_NORM               = 5.0
    GRAD_SPIKE_SKIP_NORM         = 50.0
    GRAD_SPIKE_RELATIVE          = 10.0
    GRAD_SPIKE_BASELINE_WINDOWS  = 5
    GRAD_SPIKE_SKIP_WARMUP_STEPS = 2000
    GRAD_SPIKE_MAX_ROLLBACKS     = 2
    GRAD_SPIKE_MAX_LR_HALVINGS   = 8

    # =====================================================================
    # Training: learning rate
    # =====================================================================

    # The defaults of ScheduleSettings, computed from euclid_polish._training_defaults, and a copy of
    # PLATEAU_ROLLBACK_MIN_EVALS of euclid_polish/training/run_setup.py, which the library reads.
    LR_PEAK                      = training_defaults.LR_PEAK
    LR_FINAL                     = training_defaults.LR_FINAL
    LR_WARMUP_STEPS              = training_defaults.LR_WARMUP_STEPS
    PLATEAU_LR_ENABLED           = training_defaults.PLATEAU_LR_ENABLED
    PLATEAU_LR_FACTOR            = training_defaults.PLATEAU_LR_FACTOR
    PLATEAU_LR_PATIENCE          = training_defaults.PLATEAU_LR_PATIENCE
    PLATEAU_LR_MIN_DELTA_REL     = training_defaults.PLATEAU_LR_MIN_DELTA_REL
    PLATEAU_LR_MIN_DELTA         = training_defaults.PLATEAU_LR_MIN_DELTA
    PLATEAU_LR_COOLDOWN          = training_defaults.PLATEAU_LR_COOLDOWN
    PLATEAU_LR_MIN_LR            = training_defaults.PLATEAU_LR_MIN_LR
    PLATEAU_ROLLBACK_MIN_GAP     = training_defaults.PLATEAU_ROLLBACK_MIN_GAP
    PLATEAU_ROLLBACK_MIN_EVALS   = 2
    PLATEAU_LR_RECOVERY          = training_defaults.PLATEAU_LR_RECOVERY
    PLATEAU_LR_METRIC            = training_defaults.PLATEAU_LR_METRIC

    # =====================================================================
    # Training: loss, batches and pipeline
    # =====================================================================

    # The schedule and execution defaults of ScheduleSettings and ExecutionSettings and the depth of
    # NetworkSettings are computed from euclid_polish._training_defaults. The others are copies of the
    # non-negativity weight of Penalties (training/penalties.py), DEFAULT_VALIDATE_IMAGES of
    # training/trainer.py and TRAIN_PREFETCH_BATCHES of training/data.py; the library reads those homes.
    NONNEG_SR_WEIGHT             = 0.0
    DEFAULT_TRAIN_STEPS          = training_defaults.STEPS
    DEFAULT_BATCH_SIZE           = training_defaults.BATCH_SIZE
    DEFAULT_EVALUATE_EVERY       = training_defaults.EVALUATE_EVERY
    DEFAULT_VALIDATE_IMAGES      = 100
    TRAIN_PREFETCH_BATCHES       = 2
    TRAIN_STEPS_PER_CALL         = training_defaults.STEPS_PER_CALL
    TRAIN_DEVICE_PREFETCH        = training_defaults.DEVICE_PREFETCH
    DEFAULT_NUM_RES_BLOCKS       = training_defaults.NUM_RES_BLOCKS

    # =====================================================================
    # Checkpoints, tracking and evaluation folders
    # =====================================================================

    # Only its parent folder matters: it holds ``ensemble/`` (the members) and
    # ``ensemble_registry.json``. Nothing loads a model from this folder itself.
    DEFAULT_CHECKPOINT_DIR: str = _machine("checkpoint_dir")
    # The lab notebook (euclid_polish_lab.tracking). It is not in git; a copy is kept in lab storage.
    TRACKING_DIR: str = _machine("tracking_dir")
    # Git worktrees at the commit of a backup, with their own data and checkpoint folders, where old code
    # runs without touching live work (euclid_polish_lab.tracking.timetravel). Not in git.
    TIMETRAVEL_DIR: str = _machine("timetravel_dir")
    # Copy of DEFAULT_HR_CROP_SIZE of euclid_polish/training/data.py, which the library reads.
    DEFAULT_HR_CROP_SIZE         = 96

    VIS_RECONSTRUCTION_DIR: str = _machine("vis_reconstruction_dir")
    # Real-sky products per position: ``adhoc/`` (CLI and scripts/infer_euclid_cutout.py),
    # ``real_fields/`` (eval/real_tiles/cached_fields.py) and others, with band FITS and SR FITS. They are
    # kept, so that a position can be shown again without a download; the console serves them.
    EUCLID_INFERENCE_DIR: str = _machine("euclid_inference_dir")

    # Catalogs of evaluation targets: CSV files with columns ``id,ra,dec[,grade]``.
    EVAL_CATALOG_DIR: str = _machine("eval_catalog_dir")
    # One folder per evaluation run, with one folder per object and a ``manifest.csv``.
    EVAL_RESULTS_DIR: str = _machine("eval_results_dir")

    # =====================================================================
    # PSF extraction and the Euclid archive
    # =====================================================================

    # Copies of the defaults of PSFExtractionConfig (euclid_polish_lab.psf.psf_extractor), which the lab
    # reads, and of the file name of PSF.save (euclid_polish.psf.core), which the library reads.
    DEFAULT_PSF_SIZE = 255
    DEFAULT_PSF_FWHM = 3.0
    DEFAULT_PSF_THRESHOLD = 50.0
    DEFAULT_PSF_MAX_ITERS = 10
    DEFAULT_PSF_ACCURACY = 0.001
    DEFAULT_PSF_FITS_FILENAME = "euclid_psf.fits"
    PSF_FAST_EPSF_BUILDER = True

    DEFAULT_CREDENTIALS_FILE = "~/.euclid_credentials"   # two lines: username, password
    DEFAULT_BRIGHTEST_N       = 1000                     # stars queried

    # =====================================================================
    # Strong lenses (Collett 2015, arXiv:1507.02657)
    # =====================================================================

    # Copies of the lens defaults: the cosmology of tng.redshift.comoving_distance_mpc, the density and
    # velocity dispersions of SkySimulatorConfig, and the geometry priors of
    # sky.generation.lens_population. The library reads those homes.

    LENS_COSMOLOGY_H0       = 70.0      # km/s/Mpc
    LENS_COSMOLOGY_OMEGA_M  = 0.3
    LENS_COSMOLOGY_OMEGA_L  = 0.7

    LENS_DENSITY_ARCMIN2    = 16.5
    LENS_Z_LENS_MIN         = 0.20
    LENS_Z_LENS_MAX         = 1.20
    LENS_Z_SOURCE_OFFSET    = 0.30      # minimum z_s - z_l
    LENS_Z_SOURCE_MAX       = 3.50
    LENS_SIGMA_V_MIN_KMS    = 150.0     # velocity-dispersion truncation
    LENS_SIGMA_V_MAX_KMS    = 350.0
    LENS_AXIS_RATIO_MIN     = 0.50      # lens-galaxy axis ratio q
    LENS_AXIS_RATIO_MAX     = 0.95
    LENS_EXT_SHEAR_SIGMA    = 0.05      # 1-D Gaussian on each γ component
    LENS_SOURCE_OFFSET_FRAC = 0.7       # source impact parameter in units of θ_E

    # =====================================================================
    # TNG galaxies at their redshift (euclid_polish.tng.redshift)
    # =====================================================================

    # Copies of the defaults of the TNG redshift model: the keyword defaults of compactness_factor,
    # band_drift_factors and sigma_v_from_stellar_mass (euclid_polish/tng/redshift.py), the surface-
    # brightness cut of tng.renderer, the smallest lens Einstein radius of SkySimulatorConfig and the
    # showable-lens limits of sky.generation.tng_lenses. The library reads those homes.
    TNG_COMPACT_C0   = 1.3
    TNG_COMPACT_BETA = 1.0
    TNG_SB_TRUNCATE_MAG_ARCSEC2 = 28.0  # AB mag/arcsec²

    # Copies of the defaults of NoiseTextureJitter (euclid_polish/sky/observation/noise.py); the library
    # reads NoiseTextureJitter.
    NOISE_TEXTURE_JITTER_EXPOSURES = (2, 6)
    NOISE_TEXTURE_JITTER_WHITE_MAX = 0.0
    # More copies of the TNG redshift and lens defaults named above.
    TNG_DRIFT_SIGMA0       = 0.15
    TNG_DRIFT_SIGMA_SLOPE  = 0.35
    TNG_DRIFT_PARAMETRIC_K = 1.0
    LENS_FJ_SIGMA_REF_KMS  = 200.0
    LENS_FJ_MSTAR_REF_MSUN = 1.0e11
    LENS_FJ_SLOPE          = 0.30
    LENS_FJ_SCATTER_DEX    = 0.07
    LENS_SIGMA_V_CLIP_KMS  = (100.0, 400.0)
    LENS_THETA_E_MIN_RE_RATIO = 1.2
    LENS_SHOWABLE_THETA_E_FRAC  = 0.5
    LENS_SHOWABLE_MIN_SRC_VIS_E = 1000.0

    # =====================================================================
    # Detector artifacts
    # =====================================================================

    # Copies of the defaults of ArtifactConfig (euclid_polish/sky/observation/artifacts.py), where they are
    # explained; the library reads ArtifactConfig.
    CR_RATE_PER_S_PER_CM2  = 5.0        # hits/cm²/s
    CR_CHARGE_MEDIAN_E     = 1500.0     # e⁻
    HOT_PIXEL_FRACTION     = 5.0e-6
    HOT_PIXEL_CHARGE_MEAN_E = 10000.0   # e⁻
    DEAD_PIXEL_FRACTION     = 3.0e-4
    DEAD_PIXEL_JITTER_SIGMA = 0.3       # dead-pixel value ~ N(0, this·σ_floor)
    STREAK_RATE_PER_KPIX2     = 4.0     # streaks per (1000×1000) LR-pixel area
    STREAK_LENGTH_MEAN_PIX    = 250.0   # exponentially distributed
    STREAK_LENGTH_MIN_PIX     = 40
    STREAK_LENGTH_MAX_PIX     = 2000
    STREAK_WIDTH_PIX_MIN      = 1
    STREAK_WIDTH_PIX_MAX      = 3
    STREAK_AMP_SIGMA_MIN      = 0.3
    STREAK_AMP_SIGMA_MAX      = 0.8

    # =====================================================================
    # Records, provenance, PSF kernels and star cutouts
    # =====================================================================

    # Multi-band TFRecords: (H, W, C) tensors with channel metadata and a schema version.
    RECORDS_DIR_V2: str = _machine("records_dir_v2")

    # Index of the provenance records. It can be rebuilt: the records themselves are sidecars next to the
    # data.
    PROV_DIR: str = _machine("prov_dir")

    # Copies of the kernel support in euclid_polish.psf.core; the library reads psf.core.
    PSF_HALF_SUPPORT_FWHM_FACTOR = 10.0
    PSF_MIN_HALF_PIXELS          = 16

    # Star cutouts: ``<root>/<band>/star_<id>_<size>.fits``. An id is the same star in every band, and
    # ``stars.csv`` tracks which (band, size) files are valid.
    STAR_CUTOUTS_ROOT: str = _machine("star_cutouts_root")

    # =====================================================================
    # Groups of constants
    # =====================================================================

    # Frozen dataclasses used as namespaces, for example ``Config.Matching.CATALOG_POSITION_TOL_ARCSEC``.
    # The full paths that join their folder names onto DATA_DIR follow them.

    @dataclass(frozen=True)
    class Matching:
        """Position and size tolerances.

        A catalog entry is a duplicate within a much smaller distance than a cutout on disk may differ
        from its request and still be reused.
        """
        CATALOG_POSITION_TOL_ARCSEC: float  = 0.05  # catalog/catalog_object.py dedup
        DOWNLOAD_POSITION_TOL_ARCSEC: float = 0.5   # catalog/downloader.py reuse
        DOWNLOAD_SIZE_TOL_PIXELS: int       = 10

    @dataclass(frozen=True)
    class GalaxySelection:
        """Window of the real field galaxies for evaluation (``eval.galaxy_catalog``): clean, resolved
        galaxies that are surely not lenses.

        The diameters on the sky become a ``segmentation_area`` range through the VIS pixel scale.
        """
        DIAM_LO_ARCSEC: float = 2.0
        DIAM_HI_ARCSEC: float = 5.0     # must fit the LR stamp
        MAG_FLOOR: float      = 23.0    # faintest AB magnitude, VIS PSF flux
        MAX_RESULTS: int      = 100000  # ADQL TOP-N row cap per cone query

    @dataclass(frozen=True)
    class WebFetch:
        """Cache of files pulled from FASRC, and smoothing of job progress (euclid_polish_lab/web)."""
        CACHE_SUBDIR: str          = _folder_name("fasrc_cache_dir")
        MAX_PULL_BYTES: int        = 50 * 1024 * 1024        # per-file pull cap
        # An ePSF file holds the mean and every regional kernel: tens to hundreds of MB.
        MAX_PSF_PULL_BYTES: int    = 512 * 1024 * 1024       # ePSF stack pull cap
        CACHE_TTL_SECONDS: int     = 300                     # re-pull after this
        # Budget of the pulls that may be evicted: ePSF stacks (~1.5 GB for four bands), inspected FITS and
        # archive staging. Synced records and stars.csv are never evicted and do not count.
        MAX_CACHE_BYTES: int       = 4 * 1024 * 1024 * 1024  # 4 GB LRU budget
        STEP_RATE_EMA_ALPHA: float = 0.1                     # job step-rate EMA

    @dataclass(frozen=True)
    class EuclidSky:
        """Folders of downloaded sky cutouts: noise sampling and archive fields."""
        SKY_SUBDIR: str               = _folder_name("euclid_sky_dir")
        CUTOUTS_SUBDIR: str           = "cutouts"
        SKY_CATALOG_FILENAME: str     = "sky_positions.csv"
        ARCHIVE_FIELDS_SUBDIR: str    = _folder_name("euclid_archive_fields_dir")
        ARCHIVE_FIELDS_MANIFEST_FILENAME: str = "archive_fields_manifest.json"

    @dataclass(frozen=True)
    class Tng:
        """The TNG50-1 SKIRT atlas: files, donor selection and star mask.

        The atlas shows each subhalo in VIS, Y, J and H from five directions (``O1`` to ``O5``). Each
        galaxy has a folder ``<SKIRT_SUBDIR>/<subhalo_id>/`` with the dusty frames
        (``TNG<id>_O<k>_Euclid_<band>.fits``) and their dust-free ``_nodust`` twins.
        """
        SKIRT_SUBDIR: str  = _folder_name("tng_skirt_dir")
        # One line with the personal TNG API token. It stays in this file and never passes through a
        # console form or database.
        API_KEY_FILE: str  = "~/.tng_api_key"
        # Written into a galaxy's folder after a complete extraction; a new run skips such galaxies.
        DONE_MARKER: str   = ".done"
        # Word in that file when the dust-free twins are there too; only such galaxies go into the store.
        DUST_FREE_TAG: str = "with-nodust"
        # The two TNG switches as their variables gave them when this module was imported. The library
        # reads them from TNGSettings (euclid_polish/tng/settings.py), which reads the variables when a
        # scene configuration is made, so writing these names changes nothing in the library.
        REQUIRE_DUST_FREE: bool = read_flag("EUCLID_POLISH_TNG_REQUIRE_DUST_FREE")
        STAR_MASK: bool = read_flag("EUCLID_POLISH_TNG_STAR_MASK")
        # Largest share of a donor's VIS light where no star is, in any direction: more means that SKIRT's
        # octree dust box shows (tng/box_light.py). The shares are bimodal, most below 0.5%.
        MAX_OUTSIDE_STAR_FRACTION: float = 0.01
        # Table of those shares at the root of the atlas.
        BOX_LIGHT_TABLE: str = "tng_box_light.json"
        # Smallest distance of a donor to a face of TNG's periodic box. The atlas does not wrap particles,
        # so a nearer galaxy loses the stars beyond the face, with a straight edge. The value is the
        # half-diagonal of the 160 kpc frame; distances are in tng/box_face_galaxies.json.
        MIN_BOX_FACE_DISTANCE_KPC: float = 113.0
        # Glow kept off the stars with STAR_MASK (tng/_image.py, star_light_with_glow): the light blurred by
        # a Gaussian sigma of BLUR and faded as exp(-d / FADE), with d the distance from the galaxy's
        # outline, the star mask smoothed by STAR_BODY_SMOOTH_PC and cut at one half. Chosen by eye.
        SCATTER_GLOW_BLUR_PC: float = 3000.0
        SCATTER_GLOW_FADE_PC: float = 500.0
        STAR_BODY_SMOOTH_PC: float = 1000.0

    @dataclass(frozen=True)
    class Color:
        """Copies of the constants of the color images in euclid_polish/visualization/color.py, where they
        are explained; the library reads color.py.
        """
        SOLAR_AB_MAG: ClassVar[dict[str, float]] = {
            "VIS": 4.52,   # HST F814W proxy
            "Y_E": 4.92,   # 2MASS Y proxy
            "J_E": 5.10,   # 2MASS J
            "H_E": 5.12,   # 2MASS H
        }
        RGB_SCHEMES: ClassVar[dict[str, tuple[str, str, str]]] = {
            "vis_nisp":  ("H_E", "J_E", "VIS"),   # spans full Euclid range
            "nisp_only": ("H_E", "J_E", "Y_E"),   # NIR-only, VIS-free
            "h_y_vis":   ("H_E", "Y_E", "VIS"),   # wider green-channel spacing
        }
        PIVOT_WAVELENGTH_UM: ClassVar[dict[str, float]] = {
            "VIS": 0.715,
            "Y_E": 1.081,
            "J_E": 1.367,
            "H_E": 1.771,
        }

    # --- Full paths of the folders named in these groups ---
    EUCLID_SKY_DIR: str = _machine("euclid_sky_dir")
    EUCLID_ARCHIVE_FIELDS_DIR: str = _machine("euclid_archive_fields_dir")
    TNG_SKIRT_DIR: str = _machine("tng_skirt_dir")
    # Permanent gzip copy of the SKIRT atlas in lab storage, or "" when the atlas is only in
    # TNG_SKIRT_DIR. Generation first restores what that folder lacks; ``python -m
    # euclid_polish_lab.tng.atlas_store archive`` fills the copy (euclid_polish_lab/tng/atlas_store.py).
    TNG_SKIRT_STORE_DIR: str = _machine("tng_store_dir")
    FASRC_CACHE_DIR: str = _machine("fasrc_cache_dir")

    @classmethod
    def get_band(cls, name: str) -> "BandConfig":
        """Return the band called ``name`` (e.g. ``"VIS"``)."""
        for b in cls.BANDS:
            if b.name == name:
                return b
        raise ValueError(f"Unknown band {name!r}. Known: {[b.name for b in cls.BANDS]}")

    @classmethod
    def cutout_dir_for_band(cls, band_name: str,
                            root: str | None = None) -> str:
        """Folder of one band's star cutouts, ``<root>/<band_name>``.

        ``root`` defaults to :attr:`STAR_CUTOUTS_ROOT`.
        """
        root = root or cls.STAR_CUTOUTS_ROOT
        return os.path.join(root, band_name)
