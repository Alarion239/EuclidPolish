"""The calibrated Euclid forward model, with named recipes."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from difflib import get_close_matches
from types import MappingProxyType
from typing import Any

import numpy as np

from euclid_polish.forward.base import Observation, ObservationModel, check_scene
from euclid_polish.image import Image, Role
from euclid_polish.psf.model import PSFModel
from euclid_polish.psf.psf_library import load_all_band_psf_sets
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.settings import get_settings
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.sky.observation.parts import Artifact, NoiseModel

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

_FIELDS = tuple(field.name for field in dataclasses.fields(ObservationSimulatorConfig))


def observation_config(recipe: str = "training", **overrides: Any) -> ObservationSimulatorConfig:
    """Settings of the simulator for a named recipe.

    Parameters
    ----------
    recipe : str, optional
        A name in :data:`RECIPES`.
    **overrides
        Fields of :class:`ObservationSimulatorConfig` to change.

    Returns
    -------
    ObservationSimulatorConfig

    Raises
    ------
    ValueError
        If the recipe is unknown, or a value is not allowed.
    TypeError
        If an override is not a field. The message names similar fields.
    """
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}; choose from {', '.join(map(repr, RECIPES))}")
    for name in overrides:
        if name not in _FIELDS:
            near = get_close_matches(name, _FIELDS, n=3, cutoff=0.5)
            raise TypeError(f"unknown setting {name!r}; " + (
                f"did you mean {' or '.join(near)}?" if near
                else "see ObservationSimulatorConfig for the names"))
    return ObservationSimulatorConfig(**{**RECIPES[recipe], **overrides})


def _measured_psf_sets(hr_scale_arcsec: float) -> dict[str, PSFSet]:
    folder = os.path.abspath(get_settings().path("euclid_psf_dir"))
    try:
        return load_all_band_psf_sets(
            psf_dir=folder, target_pixel_scale=hr_scale_arcsec, require_empirical=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"the measured Euclid PSFs are not in {folder}. Put the euclid_psf_<band>.fits files there, "
            "pass psf= with your own, or pass psf=PSFModel.gaussian() for a Gaussian stand-in") from error


class EuclidForwardModel(ObservationModel):
    """What Euclid's merged mosaics show of a clean scene.

    This is the model behind the training data:
    :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulator` with a named recipe.

    Parameters
    ----------
    psf : dict, PSF, PSFSet, path, callable or PSFModel, optional
        Anything :func:`~euclid_polish.psf.as_psf_model` takes. None loads the measured PSFs from the
        folder ``euclid_psf_dir`` of the settings, read when the model is made. A
        :class:`~euclid_polish.psf.PSFModel` brings its own roll and warp; every other form is warped as the
        recipe says.
    recipe : str, optional
        A name in :data:`RECIPES`.
    noise : NoiseModel, optional
        Replaces the noise of the mosaics, also in the recipe ``"clean"``.
    extra_artifacts : sequence of Artifact, optional
        Applied after everything else, in list order. They do not change the random draws of the rest.
    **overrides
        Fields of
        :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulatorConfig` that
        differ from the recipe.

    Attributes
    ----------
    simulator : ObservationSimulator
        The simulator that does the work.
    recipe : str
        Name of the recipe.

    Raises
    ------
    FileNotFoundError
        If ``psf`` is None and the measured PSFs are not there.
    TypeError
        If an override is not a setting.
    ValueError
        If the recipe is unknown, a value is not allowed, or ``psf_*`` settings are given next to a
        PSFModel.

    Examples
    --------
    >>> from euclid_polish.psf import PSFModel
    >>> forward = EuclidForwardModel(PSFModel.gaussian(), recipe="clean")
    >>> scene = Image(np.ones((64, 64, 4), np.float32), 0.05, forward.instrument.band_names, is_clean=True)
    >>> forward.observe(scene, rng=1).lr.shape
    (32, 32, 4)
    """

    def __init__(
        self,
        psf: Any = None,
        *,
        recipe: str = "training",
        noise: NoiseModel | None = None,
        extra_artifacts: Sequence[Artifact] = (),
        **overrides: Any,
    ) -> None:
        config = observation_config(recipe, **overrides)
        clash = [name for name in overrides if name.startswith("psf_")]
        if clash and isinstance(psf, PSFModel):
            raise ValueError(f"{type(psf).__name__} brings its own roll and warp, so {', '.join(clash)} "
                             "has no effect; set them on the PSF model")
        self.recipe = recipe
        self.simulator = ObservationSimulator(
            config=config, psf=_measured_psf_sets(config.hr_pixel_scale) if psf is None else psf,
            noise_model=noise, extra_artifacts=extra_artifacts)
        self.instrument = self.simulator.instrument
        self._overrides = tuple(overrides)
        self._noise = noise
        self._extra_artifacts = tuple(extra_artifacts)

    @property
    def config(self) -> ObservationSimulatorConfig:
        """The settings in use."""
        return self.simulator.config

    def __repr__(self) -> str:
        parts = [f"recipe={self.recipe!r}", f"psf={self.simulator.psf!r}"]
        if self._noise is not None:
            parts.append(f"noise={self._noise!r}")
        if self._extra_artifacts:
            parts.append(f"extra_artifacts={list(self._extra_artifacts)!r}")
        parts += [f"{name}={getattr(self.config, name)!r}" for name in self._overrides]
        return f"EuclidForwardModel({', '.join(parts)})"

    def observe(
        self,
        scene: Image,
        *,
        stars: np.ndarray | None = None,
        rng: int | np.random.Generator | None = None,
    ) -> Observation:
        """Observe one scene. See :meth:`ObservationModel.observe`."""
        stars = check_scene(scene, stars, self.instrument)
        lr, truth = self.simulator.process(scene, np.random.default_rng(rng), star_hr_4ch=stars)
        return Observation(lr=lr.with_role(Role.LR), truth=truth.with_role(Role.HR))
