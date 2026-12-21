"""The defaults of the 24 training settings whose values ``Config`` also names.

They are the depth, the NISP artefacts, the galaxy blur, flux scale and smooth light of the scenes, the
schedule except its milestones, and ``steps_per_call`` and ``device_prefetch`` of the execution. Each name is
the name of its setting in upper case: ``LR_PEAK`` is the default of ``lr_peak``. The fields of
:mod:`euclid_polish.training.settings`, which declare each setting with its check and its facts, read these
values, and :class:`~euclid_polish.config.Config` computes its names from them. Programs read
``setting_default("<name>")``.

``Config`` names a few other training defaults and keeps literal copies of them, which
``tests/test_config_homes.py`` keeps equal to their homes: the observation recipe (the PSF warp, the
saturation mask, the blank pixels) lives in ``RECIPES["training"]`` of :mod:`euclid_polish.forward.recipes`,
and the target PSF in :mod:`euclid_polish.training.target_blur`. Change those values there.

This module imports nothing, so that every layer may import it. A value binds when the importing module
runs, so a write here at run time changes neither the settings nor ``Config``.
"""

# ---------------------------------------------------------------------------------------------------------
# NetworkSettings
# ---------------------------------------------------------------------------------------------------------

NUM_RES_BLOCKS = 32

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

# Those of the lab's latest runs (members 290-293).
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
