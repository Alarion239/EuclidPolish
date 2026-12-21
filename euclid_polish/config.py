"""
Central configuration for EuclidPolish.

:class:`Config` holds the constants that several modules share: paths, defaults, instrument values and
training settings. Each constant carries a short reason, its unit and, for a measured number, its source.
How the values came about is in ``docs/decisions/config.md``, under headings with the same topics.
"""

import math
import os
from dataclasses import dataclass
from typing import ClassVar, Self, TypeGuard

from euclid_polish.instrument import EUCLID, Band
from euclid_polish.settings import (
    DATA_PATHS,
    DataPath,
    Settings,
    _clear_process_value,
    _set_process_value,
    _settings_for,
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

    DEFAULT_IMAGE_SIZE           = 256      # HR pixels
    DEFAULT_PIXEL_SCALE          = 0.05     # arcsec / HR pixel
    # FWHM of the Gaussian PSF that blurs the training and evaluation target. It never changes the
    # PSF of the observed image.
    TARGET_PSF_FWHM_ARCSEC      = 0.066
    TARGET_PSF_FWHM_MAX_ARCSEC  = 2.0
    # Galaxies per arcmin², used only when no activated population calibration gives its own integral.
    GALAXY_DENSITY_ARCMIN2 = 100.0
    # Stellar density of the Wide Survey: 5000 stars per square degree.
    DEFAULT_STAR_DENSITY_ARCMIN2 = 5.0e3 / 3600.0   # ≈ 1.389/arcmin²
    DEFAULT_NIMAGES              = 100

    # =====================================================================
    # Empirical PSFs: cleaning and extraction
    # =====================================================================

    # Percentile of the kernel below which psf.core.PSF.background_cleaned cuts pixels. It is 0: a cut
    # also removes real stellar wings.
    PSF_FLOOR_PERCENTILE = 0.0
    # A radial cosine taper removes the square edge of the stamp. It falls from 1 to 0 between these
    # fractions of the half-side (210 to 250 px on a 511 px stamp); the kernel is then renormalized.
    PSF_TAPER_INNER_FRAC = 0.82
    PSF_TAPER_OUTER_FRAC = 0.98

    # Stars stacked into one regional kernel. Elastic warps supply PSF diversity, so few regions with
    # low stacking noise are better than many noisy ones.
    PSF_STARS_PER_CLUSTER = 400
    PSF_MIN_STARS_PER_CLUSTER = 200

    # =====================================================================
    # Observation settings of live training
    # =====================================================================

    # Elastic warp of the PSF: displacement amplitude ~ Uniform(0, ALPHA_MAX), smoothed over SIGMA. One
    # warped PSF serves all sources of an exposure, and the target is never deformed. Generated
    # train/validate/test pairs use the same values.
    TRAIN_PSF_WARP_PROB      = 1.0
    TRAIN_PSF_WARP_ALPHA_MAX = 20.0   # maximum displacement-field amplitude
    TRAIN_PSF_WARP_SIGMA     = 3.0    # Gaussian smoothing, HR pixels

    # Probability that a source just above the detector well is blacked out. Real fields keep most of
    # these cores, so training shows both cases.
    TRAIN_SATURATION_MASK_PROB = 0.2
    # Largest value that training accepts.
    TRAIN_SATURATION_MASK_PROB_MAX = 0.5
    # Blank (exactly zero) pixels: those no exposure of the stack measured, at the rates of the named
    # release (sky/observation/blank_pixels.py). They replace the rectangular blackout above.
    #   "off"         none
    #   "q1", "dr1"   persistence masks, cosmic rays, bad pixels and bright-star cores; Q1 has about
    #                 a quarter of DR1's blanks
    #   "dr1_light"   also the unmasked persistence light beside the blanks, and the detector shift
    #                 between J, H and Y
    #   "dr1_light2"  the same with the light refitted: a tenth of the faint halo, a quarter more
    #                 bright neighbors
    # A continued member keeps the release its origin.json names.
    TRAIN_BLANK_PIXELS = "dr1_light2"

    # --- Bright stars (sky/observation/bright_star_recipe.py) ---
    # Halo and spike ridges beyond the ePSF stamp, as measured in DR1.
    TRAIN_BRIGHT_STAR_FAR_FIELD = False
    # Taper the NISP ePSFs where the far field starts: this removes their 7-9% outer pedestal and moves
    # that light into the core of every NISP source. Needs the far field.
    TRAIN_NISP_PSF_TAPER = False
    # Bright stars outside the field whose light falls into it. Needs the far field; replaces the
    # distant-star wings.
    TRAIN_OFF_FIELD_STARS = False
    # Stars in the field brighter than the stellar law's bright end (VIS 12), at the DR1 Wide counts.
    # The target shows them as huge point sources, hence the limit at VIS 9 (about one brighter star
    # per 700 fields).
    TRAIN_INFIELD_BRIGHT_STARS = False
    TRAIN_INFIELD_BRIGHT_MAG_MIN = 9.0  # AB mag
    # Blank VIS bleed and NISP persistence trails of bright stars. Needs TRAIN_BLANK_PIXELS.
    TRAIN_BRIGHT_STAR_TRAILS = False

    # --- Changes of the clean scene, drawn per visit before the stars are added ---
    # Smooth the galaxies with a Gaussian of FWHM ~ Uniform(0, max), so that the truth also holds fainter,
    # smoother light than the TNG stamps. Stars stay points.
    TRAIN_GALAXY_BLUR_PROB = 0.0
    TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC = 0.4
    # Multiply the galaxies by s ~ LogUniform(range). Their cores then saturate and blank like real
    # bright nuclei, so the network sees bright extended cores beside blank pixels.
    TRAIN_GALAXY_FLUX_SCALE_PROB = 0.0
    TRAIN_GALAXY_FLUX_SCALE_RANGE = (10.0, 100.0)
    # Add a piece of a large, smooth Sersic galaxy to truth and input alike. Generated scenes have no
    # smooth light on scales beyond a few arcsec, so without this the network treats such light as not
    # real and digs holes in large disks. Effective radius and level are log-uniform, index and axis
    # ratio uniform, and the center lies within one effective radius of the field.
    TRAIN_SMOOTH_LIGHT_PROB = 0.0
    TRAIN_SMOOTH_LIGHT_RE_ARCSEC = (2.0, 100.0)
    TRAIN_SMOOTH_LIGHT_SERSIC_N = (0.5, 4.0)
    TRAIN_SMOOTH_LIGHT_AXIS_RATIO = (0.2, 1.0)
    # VIS level at the field center, in units of the VIS LR pixel noise.
    TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA = (0.3, 30.0)
    # NISP follows the color of the scene's own galaxies, or these electron ratios to VIS if there are
    # none, shifted by N(0, jitter) in common and per band.
    TRAIN_SMOOTH_LIGHT_COLOUR = (1.0, 0.105, 0.145, 0.146)
    TRAIN_SMOOTH_LIGHT_COLOUR_JITTER_MAG = 0.25

    # Single-band NISP artifacts (sky/observation/nisp_artefacts.py): persistence arcs and cosmic-ray
    # remnants. The viewer blanks every pixel above 5 sigma in one NISP band with nothing in the others.
    #   "real"  pastes artifacts cut from 255 DR1 windows into the input, at a real window's density
    #           (median 88 per Mpx), then applies that mask
    #   "mask"  only masks
    #   "off"   does neither
    # The target is never touched.
    TRAIN_NISP_ARTEFACTS = "off"

    # =====================================================================
    # Saturation: which sources are blacked out
    # =====================================================================

    # The blackout probability rises in log(peak/well) from TRAIN_SATURATION_MASK_PROB at the first
    # ratio to this value at the second. In 172 real archive fields, sources up to ~6x the well are
    # masked ~23% of the time, brighter ones 6 times out of 7.
    SATURATION_MASK_PROB_BRIGHT = 0.9
    SATURATION_MASK_RAMP_WELL_RATIOS = (5.0, 20.0)
    # The wells (STAR_SATURATION_WELL_E) hold for star cores. Smooth galaxy light is recorded far above
    # them, so a source whose peak is less than half starlight saturates at this multiple of the well,
    # and loses only the pixels above it. Measured on the mosaic of one bright galaxy nucleus.
    SATURATION_EXTENDED_WELL_FACTOR = 5.0

    # =====================================================================
    # Instrument and photometry
    # =====================================================================

    # AB zeropoint of fluxes in microJansky, the unit of the MER catalog: 8.90 + 2.5·log10(1e6).
    AB_ZP_UJY                    = 23.90
    VIS_PIXEL_SCALE_ARCSEC       = 0.10     # arcsec / LR pixel

    # VIS detector, in-flight values: Cropper+ 2024 (arXiv:2405.13492) and the Q1 VIS processing paper,
    # McCracken+ 2025 (arXiv:2503.15303). Only the four nominal frames are modeled; the two 89.52 s
    # short frames would change the depth by 0.04 mag.
    EXPOSURE_TIME_S              = 560.52   # s per nominal frame: 566 s commanded minus shutter motion
    N_EXPOSURES                  = 4        # Wide Survey dithers per stack
    T_TOTAL_S                    = N_EXPOSURES * EXPOSURE_TIME_S  # 2242.08 s
    READ_NOISE_E                 = 3.6      # e⁻ RMS per exposure; flight chains measure 2.17-4.06 e⁻
    DARK_E_PER_S_PER_PIX         = 0.001    # e⁻/s/pixel
    SKY_MAG_AB_ARCSEC2           = 22.35    # AB mag/arcsec², typical Wide Survey sky
    # AB magnitude of a source giving 1 e⁻/s: the Q1 zeropoint 24.57 (1 ADU/s) plus 2.5·log10 of the
    # gain, 3.48 e⁻/ADU (McCracken+ 2025). The saturation well uses the same gain.
    VIS_AB_ZP_E_PER_S            = 25.92

    # AB magnitude of a source giving 1 e⁻ over the whole stack; equals BAND_VIS.sim_zeropoint_e.
    SIM_VIS_ZEROPOINT_E          = VIS_AB_ZP_E_PER_S + 2.5 * math.log10(T_TOTAL_S)

    # Sky surface brightness, e⁻/s/arcsec².
    SKY_E_PER_S_PER_ARCSEC2      = 10 ** (-0.4 * (SKY_MAG_AB_ARCSEC2 - VIS_AB_ZP_E_PER_S))

    # Per-band values of the forward model. They are defined, with their sources, in
    # ``euclid_polish/instrument.py``. The scalar VIS constants above must agree with BAND_VIS, so that
    # synthetic and real electron scales stay the same; tests/test_config.py checks it.
    BAND_VIS = EUCLID["VIS"]
    BAND_Y_E = EUCLID["Y_E"]
    BAND_J_E = EUCLID["J_E"]
    BAND_H_E = EUCLID["H_E"]

    # Name of the mosaic noise model, euclid_polish.sky.observation.noise.apply_archive_noise. It is
    # stamped into records and training runs, and records of another model are refused: change it
    # whenever that function changes its output.
    NOISE_MODEL = "euclid-q1-mer-noise-levels-dithered-bilinear-median-v6"

    # Band order of the network input and of the target: the model maps band k to band k.
    BANDS = EUCLID.bands
    LR_INPUT_BAND_NAMES = ("VIS", "Y_E", "J_E", "H_E")
    HR_TARGET_BAND_NAMES = ("VIS", "Y_E", "J_E", "H_E")
    # Nearest JWST/NIRCam bandpass of each band: the resolution metric and the NEXUS panels use it.
    JWST_PARTNER_FILTER = {"VIS": "F090W", "Y_E": "F115W", "J_E": "F150W", "H_E": "F200W"}
    NUM_LR_CHANNELS = 4
    NUM_HR_CHANNELS = 4

    # COSMOS2025 bandpasses that stand in for the Euclid bands: HST F814W and UltraVISTA Y/J/H.
    COSMOS2025_BAND_TO_CATALOG_COLUMN = {
        "VIS": "hst-f814w",
        "Y_E": "uvista-y",
        "J_E": "uvista-j",
        "H_E": "uvista-h",
    }

    # Resampling of NISP onto the 0.10" grid. MER mosaics use SWarp's bilinear kernel.
    NISP_RESAMPLE_KERNEL    = "bilinear"        # one of {"bilinear", "cubic"}

    # =====================================================================
    # Saturation: detector wells (sky/observation/saturation.py)
    # =====================================================================

    # Pixels at or above the well are masked to ~0 with blocky patches, for stars and galaxy nuclei
    # alike. A well is in electrons of the whole LR stack, because the model thresholds the stack:
    #   VIS   bleeding starts at 40-61 kADU per readout, mean 51 kADU (McCracken+ 2025). Each exposure
    #         saturates on its own, so the well is n_exposures x 51 kADU x gain ≈ 710 ke⁻, which gives
    #         the known VIS saturation magnitude of about 17.8 AB.
    #   NISP  clip levels of the 4 x 87.2 s stack, measured by scripts/measure_star_saturation.py
    #         with stars of Y 17.0, J 17.5 and H 16.5 AB. The physical H2RG well is larger.
    VIS_SATURATION_GAIN_E_PER_ADU = 3.48          # e⁻/ADU
    VIS_SATURATION_BLOOMING_ADU   = 51_000.0      # ADU per readout
    STAR_SATURATION_WELL_E = {
        "VIS": (BAND_VIS.n_exposures * VIS_SATURATION_BLOOMING_ADU
                * VIS_SATURATION_GAIN_E_PER_ADU),
        "Y_E": 7798.0, "J_E": 4571.0, "H_E": 9550.0,
    }
    # Side of a masked rectangle, LR pixels, and how many may overlap.
    STAR_SATURATION_RECT_MIN_PX  = 3
    STAR_SATURATION_RECT_MAX_PX  = 6
    STAR_SATURATION_MAX_RECTS    = 3        # 1..3 overlapping rectangles

    # =====================================================================
    # Network scaling and PSNR
    # =====================================================================

    DEFAULT_REBIN_FACTOR         = 2        # HR pixels per LR pixel, per side
    # Knee of the asinh stretch, asinh(x / STRETCH_SCALE_E): linear for faint pixels, logarithmic for
    # bright ones. A few times the noise floor, so that the loss weighs faint extended light and not
    # only bright cores.
    STRETCH_SCALE_E              = 100.0   # e⁻
    # Limit of the stretched value before the inverse, so that a runaway output cannot overflow:
    # sinh(20)·STRETCH_SCALE_E ≈ 2.4e10 e⁻.
    SINH_STRETCH_CLIP            = 20.0

    # Peak of the PSNR: the electrons of a star of this magnitude over the stack.
    PSNR_PEAK_MAG                = 17.0     # AB mag
    PSNR_PEAK_E                  = 10 ** (-0.4 * (PSNR_PEAK_MAG - SIM_VIS_ZEROPOINT_E))
    PSNR_PEAK_STRETCHED          = math.asinh(PSNR_PEAK_E / STRETCH_SCALE_E)

    # Magnitudes queried to calibrate the star counts (AB). Generation uses the law in the activated
    # stellar artifact, not these limits.
    STAR_MAG_BRIGHT              = 12.0
    STAR_MAG_FAINT               = 25.0

    # =====================================================================
    # Sersic rendering (euclid_polish.sky.profiles)
    # =====================================================================

    # A pixel is integrated with csub x csub sub-pixels. The full stamp uses csub = 1, accurate to 1% in
    # the wings; a core stamp of this radius uses the csub of the tables below. 3 R_e hold ~95% of the
    # flux of an n = 4 profile; a smaller core is faster and less accurate.
    SERSIC_CORE_RADIUS_R_E  = 3.0           # units of R_e

    # At or below this csub one pass over the stamp is cheap enough. Must be odd.
    SERSIC_CSUB_FAST_PATH_THRESHOLD = 3

    # (n_max, csub): the first row with n <= n_max applies. Values must be odd.
    SERSIC_CSUB_BASE_BY_N = (
        (1.2,  1),   # disks
        (2.0,  3),
        (3.5,  9),
        (5.0, 15),
        (1e9, 21),   # n > 5: extreme outliers
    )
    # (r_e_pix_max, n_min, increment) for compact sources steeper than n_min, after the base value.
    SERSIC_CSUB_COMPACTNESS_BUMPS = (
        (2.0, 1.2, "x2_plus_1"),  # very compact + non-disk → double base + 1
        (6.0, 3.0, 6),             # compact-ish bulge → +6
        (10.0, 2.0, 2),            # moderately compact → +2
    )
    # Upper bound of csub, against memory blow-ups.
    SERSIC_CSUB_MAX_CAP = 41

    # Radius of the stamp: beyond it the profile counts as zero. Steeper profiles have longer wings.
    SERSIC_STAMP_RADIUS_R_E_LOW_N    = 8.0    # n ≤ 1.5
    SERSIC_STAMP_RADIUS_R_E_MID_N    = 12.0   # 1.5 < n ≤ 3
    SERSIC_STAMP_RADIUS_R_E_HIGH_N   = 18.0   # n > 3
    SERSIC_STAMP_RADIUS_MIN_PIX      = 8.0    # pixels, whatever R_e is

    # =====================================================================
    # Training: gradient guards
    # =====================================================================

    # Gradient clipping by global L2 norm; math.inf disables it.
    GRAD_CLIP_NORM               = 5.0
    # A step counts as a spike when the norm before clipping is not finite or exceeds this. Ordinary
    # steps are near 0.5; one bad batch can reach 4e4 and throw the model out of its minimum, even
    # though clipping limits the step. 0 disables the guard.
    GRAD_SPIKE_SKIP_NORM         = 50.0
    # The limit is also at least RELATIVE times the median of the peaks of the last BASELINE_WINDOWS
    # evaluation windows, because members with low asinh knees have ordinary peaks of 15-40.
    GRAD_SPIKE_RELATIVE          = 10.0
    GRAD_SPIKE_BASELINE_WINDOWS  = 5
    # No guard during the first steps, when gradients are large for good reasons.
    GRAD_SPIKE_SKIP_WARMUP_STEPS = 2000
    # A spike restores the last checkpoint, model and optimizer. From this many restores on, each one
    # also halves the learning rate: it is too high.
    GRAD_SPIKE_MAX_ROLLBACKS     = 2
    # More halvings than this stop the run.
    GRAD_SPIKE_MAX_LR_HALVINGS   = 8

    # =====================================================================
    # Training: learning rate
    # =====================================================================

    # Linear warmup to the peak, then a cosine to the final value at the last step. A long flat start at
    # the peak keeps members on the skip-only plateau.
    LR_PEAK                      = 5e-4
    LR_FINAL                     = 2e-5
    LR_WARMUP_STEPS              = 2000

    # Plateau guard: cut the learning rate when a validation metric stops improving. It exists to leave
    # the skip-only solution of the L1 loss, so model.train() applies it to L1 members only
    # (training.run_setup.gate_plateau_guard). Off: with PSNR above ~60 dB it fires on validation noise.
    PLATEAU_LR_ENABLED           = False
    PLATEAU_LR_FACTOR            = 0.5      # the cut multiplies the learning rate by this
    PLATEAU_LR_PATIENCE          = 5000     # steps without progress before a cut
    # Progress is a change of at least max(MIN_DELTA, MIN_DELTA_REL x |best|). The relative term suits a
    # loss; for PLATEAU_LR_METRIC = "psnr_stretched" use MIN_DELTA ~0.05 dB and MIN_DELTA_REL = 0.
    PLATEAU_LR_MIN_DELTA_REL     = 0.01
    PLATEAU_LR_MIN_DELTA         = 0.0
    PLATEAU_LR_COOLDOWN          = 2000     # steps after a cut before the next one
    PLATEAU_LR_MIN_LR            = 1e-6     # learning-rate floor of both guards
    # Collapse detector: no new best PSNR for PATIENCE steps, and at least MIN_GAP below the best in
    # MIN_EVALS evaluations in a row. It restores the best checkpoint, because a cut in place would only
    # polish the collapsed solution. Two evaluations filter out single noisy ones.
    PLATEAU_ROLLBACK_MIN_GAP     = 0.2      # dB
    PLATEAU_ROLLBACK_MIN_EVALS   = 2
    # A new best PSNR undoes one cut, never above the schedule.
    PLATEAU_LR_RECOVERY          = True
    # "combined_loss" (lower is better) or "psnr_stretched" (higher is better).
    PLATEAU_LR_METRIC            = "combined_loss"

    # =====================================================================
    # Training: loss, batches and pipeline
    # =====================================================================

    # Weight of mean(relu(-SR)) in the stretched loss. 0: a penalty also forbids the small negative
    # ringing of a sharp deconvolution, which steers the network to a blurrier solution. It is set
    # here or with Penalties(nonneg_weight=...).
    NONNEG_SR_WEIGHT             = 0.0

    # Steps and crops per step of a training run that names neither: those of the lab's latest runs
    # (members 290-293). Every way of starting a run takes them from here.
    DEFAULT_TRAIN_STEPS          = 1_000_000
    DEFAULT_BATCH_SIZE           = 4
    DEFAULT_EVALUATE_EVERY       = 1000     # steps
    DEFAULT_VALIDATE_IMAGES      = 100
    # Batches the input pipelines prefetch. Fixed, because prefetch(AUTOTUNE) doubles its buffer each
    # time an input-bound run drains it and never shrinks it, until the host runs out of memory.
    TRAIN_PREFETCH_BATCHES       = 2
    # Steps per compiled call (Trainer's steps_per_call), and whether upcoming batches are copied to the
    # GPU in the background. A Python loop per step leaves the GPU ~25% idle; 50 steps gain nothing over 25.
    TRAIN_STEPS_PER_CALL         = 25
    TRAIN_DEVICE_PREFETCH        = True
    DEFAULT_NUM_RES_BLOCKS       = 32

    # =====================================================================
    # Checkpoints, tracking and evaluation folders
    # =====================================================================

    # Only its parent folder matters: it holds ``ensemble/`` (the members) and
    # ``ensemble_registry.json``. Nothing loads a model from this folder itself.
    DEFAULT_CHECKPOINT_DIR: str = _machine("checkpoint_dir")
    # The lab notebook (euclid_polish.tracking). It is not in git; a copy is kept in lab storage.
    TRACKING_DIR: str = _machine("tracking_dir")
    # Git worktrees at the commit of a backup, with their own data and checkpoint folders, where old code
    # runs without touching live work (euclid_polish.tracking.timetravel). Not in git.
    TIMETRAVEL_DIR: str = _machine("timetravel_dir")
    # Side of a training crop of stored record pairs, HR pixels (48 LR pixels). Smaller than the receptive
    # field of the default network, ~69 LR pixels. Crops of the live forward model take their side from the
    # setting hr_crop_size of the training recipe.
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

    DEFAULT_PSF_SIZE = 255              # pixels
    DEFAULT_PSF_FWHM = 3.0              # without effect on the PSF
    DEFAULT_PSF_THRESHOLD = 50.0        # without effect on the PSF
    DEFAULT_PSF_MAX_ITERS = 10
    DEFAULT_PSF_ACCURACY = 0.001
    DEFAULT_PSF_FITS_FILENAME = "euclid_psf.fits"
    # True: FastEPSFBuilder, 2-3x faster than photutils' EPSFBuilder with the same numbers. False: photutils.
    PSF_FAST_EPSF_BUILDER = True

    DEFAULT_CREDENTIALS_FILE = "~/.euclid_credentials"   # two lines: username, password
    DEFAULT_BRIGHTEST_N       = 1000                     # stars queried

    # =====================================================================
    # Strong lenses (Collett 2015, arXiv:1507.02657)
    # =====================================================================

    # Galaxy-galaxy lenses are drawn from Collett's priors, truncated to these ranges, in a flat ΛCDM
    # cosmology with his parameters.

    LENS_COSMOLOGY_H0       = 70.0      # km/s/Mpc
    LENS_COSMOLOGY_OMEGA_M  = 0.3
    LENS_COSMOLOGY_OMEGA_L  = 0.7

    # About 3 lenses per 512 x 512 HR field. This is a training choice: the sky has ~1e-2 per arcmin² at
    # Euclid's VIS depth.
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

    # The redshift assigned by the population sets angular size, Tolman dimming and spectral drift.

    # Galaxies shrink by C(z) = C0·(1+z)^BETA on top of the geometry, keeping their flux.
    #   BETA: z = 0 morphologies follow the size evolution at fixed mass, R_e ∝ (1+z)^-0.75 for late
    #         types to (1+z)^-1.48 for early types (van der Wel+ 2014).
    #   C0:   atlas half-light radii are 1.24-1.41x the observed z ≈ 0.1 late-type relation
    #         (Shen+ 2003), the known size excess of TNG.
    TNG_COMPACT_C0   = 1.3
    TNG_COMPACT_BETA = 1.0
    # Light of a redshifted stamp fainter than this is cut, with a soft edge, in all bands by one
    # VIS-driven weight; otherwise each stamp would fill its whole 160 kpc box in the target. 28.0 is
    # about the VIS stack's 1 sigma per arcsec² (deep stacks reach ~29.5, Borlaff+ 2022). <= 0 disables.
    TNG_SB_TRUNCATE_MAG_ARCSEC2 = 28.0  # AB mag/arcsec²

    # Noise texture of live training with ``noise_texture_jitter``: every scene and band draws the number
    # of stacked exposures from this range, so that a member cannot fit one texture, plus a white part of
    # up to WHITE_MAX of the noise variance. The range is centered on real Q1 sky: NISP lag-1 correlation
    # 0.74-0.86 against 0.80 on the sky, VIS 0.17-0.29 against 0.205.
    NOISE_TEXTURE_JITTER_EXPOSURES = (2, 6)
    NOISE_TEXTURE_JITTER_WHITE_MAX = 0.0
    # Random tilt of a stamp's spectrum, exp(ε·ln(λ_b/λ_H)) with ε ~ N(0, SIGMA0 + SIGMA_SLOPE·ln(1+z)):
    # color scatter at z = 0, and the growing uncertainty of the rest-frame UV. PARAMETRIC_K is the mean
    # red tilt when the stamp's own spectrum is unusable.
    TNG_DRIFT_SIGMA0       = 0.15
    TNG_DRIFT_SIGMA_SLOPE  = 0.35
    TNG_DRIFT_PARAMETRIC_K = 1.0
    # Faber-Jackson relation of the deflectors: σ_v = REF·(M*/M_REF)^SLOPE with lognormal scatter,
    # clipped. It follows the observed early-type relation (e.g. Zahid+ 2016).
    LENS_FJ_SIGMA_REF_KMS  = 200.0
    LENS_FJ_MSTAR_REF_MSUN = 1.0e11
    LENS_FJ_SLOPE          = 0.30
    LENS_FJ_SCATTER_DEX    = 0.07
    LENS_SIGMA_V_CLIP_KMS  = (100.0, 400.0)
    # Smallest Einstein radius of a TNG lens, in apparent half-light radii of the lens: smaller ones hide
    # the arcs in the lens light. A stamp cannot be shrunk, so such draws are rejected.
    LENS_THETA_E_MIN_RE_RATIO = 1.2
    # Lenses for posters and figures, not for training: the smallest Einstein radius as a fraction of the
    # visible radius of the deflector, and the smallest VIS flux of the lensed source (e⁻). TNGRenderer
    # predicts both before rendering and checks them afterwards.
    LENS_SHOWABLE_THETA_E_FRAC  = 0.5
    LENS_SHOWABLE_MIN_SRC_VIS_E = 1000.0

    # =====================================================================
    # Detector artifacts
    # =====================================================================

    # Cosmic rays at L2, over the whole spectrum (Holmes+ 1989 and 2012; Euclid noise budget). About 1.6%
    # of the pixels of one VIS frame are flagged (Romelli+ 2025, arXiv:2503.15305), and the median over
    # four dithers leaves ~0.1%, the fraction the simulated stack should show.
    CR_RATE_PER_S_PER_CM2  = 5.0        # hits/cm²/s
    # Scale, and so the mean, of the exponential distribution of the charge of one hit: a minimum-ionizing
    # particle through the 100 µm depleted layer.
    CR_CHARGE_MEDIAN_E     = 1500.0     # e⁻
    # Hot pixels left in a delivered mosaic, as a fraction and their mean charge. Real 256 x 256 tiles
    # show well below one per band.
    HOT_PIXEL_FRACTION     = 5.0e-6
    HOT_PIXEL_CHARGE_MEAN_E = 10000.0   # e⁻
    # Dead pixels lose their signal: they read ~0 with a scatter of this many local noise sigmas, so that
    # the network learns the spatial anomaly and not a constant.
    DEAD_PIXEL_FRACTION     = 3.0e-4
    DEAD_PIXEL_JITTER_SIGMA = 0.3       # dead-pixel value ~ N(0, this·σ_floor)

    # Long, faint, oblique streaks, seen in ~30-50% of Q1 VIS cutouts: ridges with little noise where
    # MER interpolates over a masked trail. They are modeled as additive lines below 1 sigma, which show
    # only under a tight stretch.
    STREAK_RATE_PER_KPIX2     = 4.0     # streaks per (1000×1000) LR-pixel area
    STREAK_LENGTH_MEAN_PIX    = 250.0   # exponentially distributed
    STREAK_LENGTH_MIN_PIX     = 40
    STREAK_LENGTH_MAX_PIX     = 2000
    STREAK_WIDTH_PIX_MIN      = 1
    STREAK_WIDTH_PIX_MAX      = 3
    # Amplitude ~ Uniform(min, max) in units of the local noise sigma, with a random sign.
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

    # A PSF kernel on the HR grid reaches ceil(FACTOR x FWHM / pixel scale) pixels from its center, at
    # least MIN_HALF_PIXELS. The support grows with the FWHM of the band; a factor of 10 also holds the
    # VIS diffraction spikes, which reach ~6 FWHM.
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
        """Cache of files pulled from FASRC, and smoothing of job progress (euclid_polish/web)."""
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
        # True: a galaxy without dust-free twins is an error and not part of the atlas (generation jobs set
        # it). False: its frames are used unmasked (local atlases, tests). The twins measure the dust box
        # below and, with STAR_MASK, mask the frames.
        REQUIRE_DUST_FREE: bool = _settings_for("tng_require_dust_free", explicit=False).tng_require_dust_free
        # True: keep the dusty light only where a dust-free twin has light, plus a smooth glow around it
        # (SCATTER_GLOW_*). False: use the dusty frames whole. Read at import; the renderer fingerprint and
        # the version of the radius manifest follow it.
        STAR_MASK: bool = _settings_for("tng_star_mask", explicit=False).tng_star_mask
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
        """Constants of the color images (euclid_polish/visualization/color.py).

        Solar absolute AB magnitudes are from Willmer 2018 (ApJS 236:47), in the nearest bandpass. An RGB
        scheme names the bands ``(R, G, B)``.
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
        # Wavelengths (µm) where the "eye" colors sample a Planck spectrum. Despite the name they are not
        # pivots: NISP values are band centers, midway between the 50% cut-on and cut-off (Schirmer+ 2022),
        # and VIS is from Cropper+ 2024. The pivots (SVO total-system curves) are 3-6 nm bluer: 0.710,
        # 1.079, 1.362 and 1.765.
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
    # euclid_polish.tng.atlas_store archive`` fills the copy (euclid_polish/tng/atlas_store.py).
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
