"""The default of every training setting that ``Config`` also names: 30 settings.

They are the depth, the PSF warp, saturation mask, blank pixels and NISP artefacts of the observation, the
target PSF, galaxy blur, flux scale and smooth light of the scenes, the schedule except its milestones, and
``steps_per_call`` and ``device_prefetch`` of the execution. Each name is the name of its setting in upper
case: ``LR_PEAK`` is the default of ``lr_peak``. The fields of :mod:`euclid_polish.training.settings`, which
declare each setting with its check and its facts, read these values, and so do the training observation
recipe ``RECIPES["training"]`` of :mod:`euclid_polish.forward.recipes`, which generation uses, and
``TARGET_PSF_FWHM_ARCSEC`` of :mod:`euclid_polish.training.target_blur`. :class:`~euclid_polish.config.Config`
computes its names from them. Programs read ``setting_default("<name>")``.

The bright-star switches of that recipe, which ``Config`` also names, are fields of the forward model, not
settings: the setting ``bright_stars``, ``"off"`` by default, sets them.

This module imports nothing, so that every layer may import it. A value binds when the importing module
runs, so a write here at run time changes neither the settings, the recipe, the target blur nor ``Config``.
"""

# ---------------------------------------------------------------------------------------------------------
# NetworkSettings
# ---------------------------------------------------------------------------------------------------------

NUM_RES_BLOCKS = 32

# ---------------------------------------------------------------------------------------------------------
# ObservationSettings: the observation of live training, also the recipe "training" of generation
# (RECIPES in euclid_polish/forward/recipes.py)
# ---------------------------------------------------------------------------------------------------------

# Elastic warp of the PSF: displacement amplitude ~ Uniform(0, alpha_max) HR pixels, smoothed over
# sigma HR pixels. One warped PSF serves all sources of an exposure; the target is never deformed.
# Up to 5, it moves the core of the VIS kernel by 8 mas and squeezes it by 5%; up to 20, as in the original
# POLISH, by 28 mas and 17% (docs/decisions/config.md#psf-warp).
PSF_WARP_PROB = 1.0
PSF_WARP_ALPHA_MAX = 5.0
PSF_WARP_SIGMA = 3.0
# Training shows intact and dark cores of stars just above the well equally often. It acts only without
# blank pixels, which have their own model of the cores.
SATURATION_MASK_PROB = 0.5
# The blank pixels of the DR1 mosaics with the refitted persistence light (a tenth of the faint
# halo, a quarter more bright neighbors), see sky/observation/blank_pixels.py. A continued member
# keeps the release its origin.json names.
BLANK_PIXELS = "dr1_light2"

# ---------------------------------------------------------------------------------------------------------
# SceneSettings: the target
# ---------------------------------------------------------------------------------------------------------

# FWHM (arcsec) of the Gaussian that blurs the training and evaluation target. It never changes the PSF of
# the observed image.
TARGET_PSF_FWHM_ARCSEC = 0.066

# ---------------------------------------------------------------------------------------------------------
# ObservationSettings and SceneSettings: the augmentations a new run starts without
# ---------------------------------------------------------------------------------------------------------

NISP_ARTEFACTS = "off"
GALAXY_BLUR_PROB = 0.0
#: Arcseconds.
GALAXY_BLUR_FWHM_MAX = 0.4
GALAXY_FLUX_SCALE_PROB = 0.0
SMOOTH_LIGHT_PROB = 0.0

# ---------------------------------------------------------------------------------------------------------
# ScheduleSettings
# ---------------------------------------------------------------------------------------------------------

# The run length and batch of members 290-293.
STEPS = 1_000_000
BATCH_SIZE = 4

EVALUATE_EVERY = 1000
LR_PEAK = 5e-4
LR_FINAL = 2e-5
# A short warmup: a long flat start at the peak keeps members on the skip-only plateau.
LR_WARMUP_STEPS = 2000
# Off: with PSNR above ~60 dB the guard fires on validation noise.
PLATEAU_LR_ENABLED = False
PLATEAU_LR_FACTOR = 0.5
PLATEAU_LR_PATIENCE = 5000
PLATEAU_LR_MIN_DELTA = 0.0
# The relative term suits a loss; for "psnr_stretched" use min_delta ~0.05 dB and min_delta_rel 0.
PLATEAU_LR_MIN_DELTA_REL = 0.01
PLATEAU_LR_COOLDOWN = 2000
PLATEAU_LR_MIN_LR = 1e-6
PLATEAU_LR_METRIC = "combined_loss"
#: dB.
PLATEAU_ROLLBACK_MIN_GAP = 0.2
PLATEAU_LR_RECOVERY = True

# ---------------------------------------------------------------------------------------------------------
# ExecutionSettings
# ---------------------------------------------------------------------------------------------------------

# A Python loop per step leaves the GPU ~25% idle; 50 steps gain nothing over 25.
STEPS_PER_CALL = 25
DEVICE_PREFETCH = True
