"""Golden cases of the rarer branches of the observation model.

Rewrite the reference with ``python -m tests.golden.make_forward_branches_golden``,
and only when a change of the numbers is intended, as for ``make_forward_golden``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.forward.artifacts import CosmicRays, HotPixels
from euclid_polish.forward.noise import GaussianNoise
from euclid_polish.image import Image
from euclid_polish.psf.model import ElasticWarp, EnsemblePSF, PSFModel
from euclid_polish.sky.observation.blank_pixels import BlankPixelModel, draw_coverage_map
from euclid_polish.sky.observation.detector_grid import bilinear_to_mosaic, stencil_to_mosaic
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from tests.golden.make_forward_golden import FIELD_SIDE, TRAINING_RECIPE, psf_sets, scene, stars
from tests.golden.store import Golden, main

SUITE = "forward_branches"


def observe(seed: int, *, star_plane: np.ndarray | None = None, parts: Callable[[], dict[str, Any]] | None = None,
            **settings: Any) -> Golden:
    """One :meth:`ObservationSimulator.process` call on the fixed scene.

    Parameters
    ----------
    parts
        Makes the arguments of the simulator; by default the two kernels per band.
    """
    made = {"psf_sets_by_band": psf_sets()} if parts is None else parts()
    simulator = ObservationSimulator(config=ObservationSimulatorConfig(**settings), **made)
    rng = np.random.default_rng(seed)
    image = Image(data=scene(), pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
                  band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True)
    lr, hr = simulator.process(image, rng, star_hr_4ch=star_plane)
    return Golden({"lr": np.asarray(lr.data), "hr": np.asarray(hr.data)}, rng.bit_generator.state)


def custom_parts() -> dict[str, Any]:
    """Another noise model and two more artifacts.

    Photon counts would not do: where rounding differs, one draw more or less moves a pixel by electrons.
    """
    return {"psf_sets_by_band": psf_sets(), "noise_model": GaussianNoise(sigma_e=7.0),
            "extra_artifacts": (CosmicRays(rate=1e-3), HotPixels(fraction=1e-3))}


def one_kernel_per_band() -> dict[str, Any]:
    """Single kernels, and a set that wins over one of them."""
    sets = psf_sets()
    return {"psfs_by_band": {name: pset.psfs[1] for name, pset in sets.items()},
            "psf_sets_by_band": {"J_E": sets["J_E"]}}


def two_bands_of_kernels() -> dict[str, Any]:
    """Kernels for two bands; the others take a Gaussian."""
    sets = psf_sets()
    return {"psf_sets_by_band": {name: sets[name] for name in ("VIS", "H_E")}, "gaussian_fallback": True}


def rolled_ensemble() -> dict[str, Any]:
    """A PSF model that brings its own roll and warp."""
    return {"psf": EnsemblePSF(psf_sets(), unrotated_prob=0.0,
                               warp=ElasticWarp(prob=1.0, alpha_max=10.0, sigma=4.0))}


def gaussian_model() -> dict[str, Any]:
    """A PSF model without measured kernels."""
    return {"psf": PSFModel.gaussian()}


def blank_draws(seed: int, release: str, *, light_of_stars: bool = True) -> Golden:
    """Scenes of :class:`BlankPixelModel` from the shallowest to the deepest, and its single exposures."""
    model = BlankPixelModel(release)
    rng = np.random.default_rng(seed)
    star_light = stars(1e7)[::2, ::2]
    trigger = scene()[::2, ::2] * 40.0 + star_light
    arrays = {}
    for depth in (0.0, 0.5, 0.99):
        blank, light, count = model.draw_with_light(
            trigger.shape[:2], depth, rng, trigger=trigger, star_trigger=star_light if light_of_stars else None)
        arrays[f"blank_at_{depth}"] = blank.astype(np.float32) * count
        if light is not None:
            arrays[f"light_at_{depth}"] = light
    arrays["without_cores"] = model.draw((90, 127), 0.2, rng).astype(np.float32)
    coverage = draw_coverage_map((300, 310), 2, rng, theta_deg=21.0)
    arrays["coverage"] = coverage[..., None].astype(np.float32)
    arrays["mask"] = model.blank_mask(coverage, rng).astype(np.float32)
    arrays["exposure"] = model.exposure_bits(
        (100, 80), rng, theta_deg=33.0, activity=3.0, anchors=[(5.0, -9.0, 9.0)],
        shifts=model.band_shifts(rng))[..., None].astype(np.float32)
    return Golden(arrays, rng.bit_generator.state)


def detector_planes(seed: int) -> Golden:
    """A detector mask and its light on the mosaic grid."""
    rng = np.random.default_rng(seed)
    mask = rng.integers(0, 16, size=(40, 40), dtype=np.uint8) * (rng.random((40, 40)) < 0.1)
    light = rng.random((4, 40, 40)).astype(np.float32)
    position = {"theta_deg": 25.0, "offset": (0.3, -0.6)}
    planes = {
        "mask": stencil_to_mosaic(mask, (60, 72), **position)[..., None].astype(np.float32),
        "light": np.moveaxis(bilinear_to_mosaic(light, (60, 72), **position), 0, -1),
        "one_plane": bilinear_to_mosaic(light[0], (60, 72), **position)[..., None],
    }
    return Golden(planes, rng.bit_generator.state)


FAR = {"bright_star_far_field": True}
CASES: dict[str, Callable[[], Golden]] = {
    "custom_noise_and_artifacts": partial(
        observe, 1, star_plane=stars(), parts=custom_parts, blank_pixels="dr1_light2", **TRAINING_RECIPE),
    "custom_noise_alone": partial(observe, 2, parts=custom_parts, add_artifacts=False, add_noise=False),
    "one_kernel_per_band": partial(observe, 3, star_plane=stars(), parts=one_kernel_per_band),
    "gaussian_fallback": partial(observe, 4, parts=two_bands_of_kernels),
    "ensemble_model": partial(observe, 5, star_plane=stars(), parts=rolled_ensemble),
    "gaussian_model": partial(observe, 6, star_plane=stars(), parts=gaussian_model),
    "nisp_taper_alone": partial(observe, 7, star_plane=stars(), nisp_psf_taper=True, **TRAINING_RECIPE),
    "far_field_without_stars": partial(
        observe, 8, star_plane=np.zeros((FIELD_SIDE, FIELD_SIDE, 4), np.float32), **FAR),
    "far_field_without_star_plane": partial(observe, 9, off_field_stars=True, **FAR),
    "far_field_of_the_mean_kernel": partial(
        observe, 10, star_plane=stars(1e9), randomize_psf=False, bright_star_join_arcsec=(2.0, 3.0), **FAR),
    "trails_alone": partial(
        observe, 11, star_plane=stars(6e9), blank_pixels="dr1", bright_star_trails=True, **TRAINING_RECIPE),
    "trails_rolled": partial(observe, 12, star_plane=stars(6e9), blank_pixels="q1", bright_star_trails=True,
                             psf_unrotated_prob=0.0),
    "trails_of_the_mean_kernel": partial(
        observe, 13, star_plane=stars(6e9), blank_pixels="q1", bright_star_trails=True, randomize_psf=False),
    "trails_without_star_plane": partial(observe, 14, blank_pixels="q1", bright_star_trails=True),
    "trails_of_faint_stars": partial(
        observe, 15, star_plane=stars(1e4), blank_pixels="q1", bright_star_trails=True),
    "blanks_without_cores": partial(
        observe, 16, star_plane=stars(), blank_pixels="dr1_light", add_saturation=False),
    "median_noise_levels": partial(observe, 17, star_plane=stars(), draw_mer_noise_levels=False,
                                   add_noise_variation=False, add_distant_star_wings=False),
    **{f"blank_draws_{release}": partial(blank_draws, 20 + k, release)
       for k, release in enumerate(("dr1", "q1", "dr1_light", "dr1_light2"))},
    "blank_draws_all_light_is_stars": partial(blank_draws, 30, "dr1", light_of_stars=False),
    "detector_planes": partial(detector_planes, 31),
}


if __name__ == "__main__":
    main(SUITE, CASES, "tests.golden.make_forward_branches_golden")
