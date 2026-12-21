"""The named recipes of the Euclid forward model.

The recipes are plain values, so the training settings and the console read them without loading the
forward model and its dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from euclid_polish import _training_defaults as defaults

#: Named settings of the Euclid model: field of
#: :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulatorConfig` to value. Fields
#: that a recipe does not name keep the class default.
#:
#: ``"training"``
#:     What generation and live training use: one elastically warped PSF per scene, and the blank pixels of
#:     the DR1 mosaics, star cores included.
#: ``"legacy"``
#:     The class defaults: no warp, and a rectangular blackout over every saturated source. The oldest
#:     record sets were made with it.
#: ``"clean"``
#:     PSF and pixels only: no noise, no artifacts, no saturation.
RECIPES: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "training": MappingProxyType({
        # The PSF warp, the saturation blackout and the blank pixels are the defaults of the training
        # settings of these names, which euclid_polish/_training_defaults.py explains.
        "psf_warp_prob": defaults.PSF_WARP_PROB,
        "psf_warp_alpha_max": defaults.PSF_WARP_ALPHA_MAX,
        "psf_warp_sigma": defaults.PSF_WARP_SIGMA,
        "saturation_mask_prob": defaults.SATURATION_MASK_PROB,
        "blank_pixels": defaults.BLANK_PIXELS,
        # The bright-star model is off (sky/observation/bright_star_recipe.py).
        "bright_star_far_field": False,
        "nisp_psf_taper": False,
        "off_field_stars": False,
        "bright_star_trails": False,
    }),
    "legacy": MappingProxyType({}),
    "clean": MappingProxyType({"add_noise": False, "add_artifacts": False, "add_saturation": False}),
})

#: Largest ``saturation_mask_prob`` that training and its record sets accept: real fields keep most
#: saturated cores, so intact bright cores must stay common.
TRAIN_SATURATION_MASK_PROB_MAX = 0.5
