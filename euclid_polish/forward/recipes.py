"""The named recipes of the Euclid forward model.

The recipes are plain values, so the training settings and the console read them without loading the
forward model and its dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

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
        # Elastic warp of the PSF: displacement amplitude ~ Uniform(0, alpha_max) HR pixels, smoothed over
        # sigma HR pixels. One warped PSF serves all sources of an exposure; the target is never deformed.
        "psf_warp_prob": 1.0,
        "psf_warp_alpha_max": 20.0,
        "psf_warp_sigma": 3.0,
        # Real fields keep most cores just above the well, so training shows both cases.
        "saturation_mask_prob": 0.2,
        # The blank pixels of the DR1 mosaics with the refitted persistence light (a tenth of the faint
        # halo, a quarter more bright neighbors), see sky/observation/blank_pixels.py. A continued member
        # keeps the release its origin.json names.
        "blank_pixels": "dr1_light2",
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
