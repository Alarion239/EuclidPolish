"""Golden cases of the observation model and of live training.

Rewrite the reference with ``python -m tests.golden.make_forward_golden``, and
only when a change of the numbers is intended: every record set, checkpoint and
resumed run relies on them.

The cases need no files outside the repository. Seeds are chosen so that the
random parts a case is about really occur in it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache, partial
from typing import Any
from unittest import mock

import numpy as np

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish.sky.generation.sky_simulator import inject_bright_stars
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior
from euclid_polish.sky.observation.artifacts import ArtifactConfig
from euclid_polish.sky.observation.bright_star_recipe import bright_star_kwargs
from euclid_polish.sky.observation.bright_stars import (
    draw_trail_masks,
    load_off_field_prior,
    load_trail_params,
    parse_bright_star_recipe,
)
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from tests._star_fixtures import fixture_star_color_model
from tests.golden.store import Golden, main

SUITE = "forward"

#: Field side in HR pixels. Half of it is no multiple of 3, so the noise and the
#: blank pixels also go through the padding of the 0.30" detector grid.
FIELD_SIDE = 254
SMALL_FIELD_SIDE = 130
KERNEL_SIDE = 151

#: What generation and live training ask of the PSF and of the saturation step.
TRAINING_RECIPE: dict[str, Any] = {
    "psf_warp_prob": 1.0,
    "psf_warp_alpha_max": 20.0,
    "psf_warp_sigma": 3.0,
    "saturation_mask_prob": 0.2,
}


def _kernel(fwhm_arcsec: float, axis_ratio: float, spike_angle: float) -> PSF:
    """A tilted elliptical Gaussian with faint six-fold spikes: no symmetry hides
    a flip or a swapped axis, and the spikes give the far field its angles."""
    scale = Config.DEFAULT_PIXEL_SCALE
    y, x = (np.mgrid[:KERNEL_SIDE, :KERNEL_SIDE] - KERNEL_SIDE // 2) * scale
    sigma = fwhm_arcsec / 2.3548
    u = x * np.cos(0.4) + y * np.sin(0.4)
    v = (y * np.cos(0.4) - x * np.sin(0.4)) / axis_ratio
    core = np.exp(-0.5 * (u * u + v * v) / sigma ** 2)
    theta = np.arctan2(y, x) - spike_angle
    spikes = 1e-3 * np.exp(-np.hypot(x, y)) * np.cos(3.0 * theta) ** 8 * (1.0 + 0.1 * np.cos(theta))
    data = core + spikes
    return PSF(data=(data / data.sum()).astype(np.float32), pixel_scale=scale)


@lru_cache(maxsize=1)
def psf_sets() -> dict[str, PSFSet]:
    """Two kernels per band, drawn with the weights 1:3 of their star counts."""
    return {
        band.name: PSFSet.from_psfs(
            [_kernel(band.psf_fwhm_arcsec, 0.9, 0.2), _kernel(1.2 * band.psf_fwhm_arcsec, 0.8, 0.5)],
            n_stars=[10, 30])
        for band in Config.BANDS
    }


def scene(side: int = FIELD_SIDE, *, bright_core: bool = True) -> np.ndarray:
    """Smooth galaxies on an empty sky.

    Parameters
    ----------
    side : int
        Field side in pixels.
    bright_core : bool
        Add a galaxy that passes the NISP wells. Left out of live training, where
        the flux scaling would raise it until the rounding of the float32
        convolution shows above the tolerance.

    Returns
    -------
    ndarray, shape (side, side, 4), electrons per 0.05" pixel
    """
    y, x = np.mgrid[:side, :side].astype(np.float64)
    field = np.zeros((side, side, 4))
    galaxies = [
        (0.30, 0.62, 900.0, 5.0, 0.6, 0.3, (1.0, 0.11, 0.15, 0.16)),
        (0.55, 0.30, 300.0, 9.0, 0.8, 1.2, (1.0, 0.20, 0.28, 0.30)),
        (0.47, 0.52, 60.0, 14.0, 0.4, 2.1, (1.0, 0.08, 0.09, 0.09)),
    ]
    if bright_core:
        galaxies.append((0.80, 0.75, 1.2e5, 3.0, 0.7, 0.8, (1.0, 0.25, 0.30, 0.30)))
    for row, column, peak, radius, axis_ratio, angle, colour in galaxies:
        dy, dx = y - row * side, x - column * side
        u = dx * np.cos(angle) + dy * np.sin(angle)
        v = (dy * np.cos(angle) - dx * np.sin(angle)) / axis_ratio
        field += peak * np.exp(-np.hypot(u, v) / radius)[..., None] * np.asarray(colour)
    return field.astype(np.float32)


def stars(brightest_vis_e: float = 1e8) -> np.ndarray:
    """The fixed star plane: one star past every well, one near the NISP wells
    and two faint ones.

    Returns
    -------
    ndarray, shape (254, 254, 4), electrons, one non-zero pixel per star
    """
    plane = np.zeros((FIELD_SIDE, FIELD_SIDE, 4), np.float32)
    for row, column, vis_e in ((101, 104, brightest_vis_e), (190, 41, 2e6), (37, 210, 4e4), (126, 121, 9e3)):
        plane[row, column] = vis_e * np.array([1.0, 0.075, 0.09, 0.08])
    return plane


def observe(seed: int, *, star_plane: np.ndarray | None = None,
            shape: tuple[int, int] = (FIELD_SIDE, FIELD_SIDE), **settings: Any) -> Golden:
    """One :meth:`ObservationSimulator.process` call on the fixed scene, cut to ``shape``."""
    simulator = ObservationSimulator(
        psf_sets_by_band=psf_sets(), config=ObservationSimulatorConfig(**settings))
    rng = np.random.default_rng(seed)
    cut = np.s_[:shape[0], :shape[1]]
    image = Image(data=scene()[cut], pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
                  band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True)
    lr, hr = simulator.process(image, rng, star_hr_4ch=None if star_plane is None else star_plane[cut])
    return Golden({"lr": np.asarray(lr.data), "hr": np.asarray(hr.data)}, rng.bit_generator.state)


def observe_bright_stars(seed: int, recipe: str, vis_e: float, **settings: Any) -> Golden:
    """:func:`observe` with the simulator's share of a ``bright_stars`` recipe."""
    parts = {name: value for name, value in parse_bright_star_recipe(recipe).items()
             if not name.startswith("infield")}
    return observe(seed, star_plane=stars(vis_e), **parts, **settings)


def trail_masks(seed: int) -> Golden:
    """The blank trails of three bright stars on 2" pixels. The trails are longer
    than any field here, so only a coarse grid shows their ends."""
    rng = np.random.default_rng(seed)
    masks = draw_trail_masks(
        rng, load_trail_params(), (200, 180), np.array([60.0, 110.0, 150.0]), np.array([50.0, 90.0, 140.0]),
        np.array([9.5, 7.0, 13.0]), 0.7, band_names=Config.LR_INPUT_BAND_NAMES, pixel_scale_arcsec=2.0)
    return Golden({"masks": masks.astype(np.float32)}, rng.bit_generator.state)


def star_prior() -> dict[str, Any]:
    """A small empirical stellar prior, steep enough to put stars in a tiny field."""
    law = StraightMagnitudeLaw(
        slope=0.15, intercept=-3.5, mag_bright=12.0, mag_faint=25.0, fit_bright=15.0, fit_faint=22.0,
        covariance=((1e-4, 0.0), (0.0, 1e-3)), r_squared=1.0, rms_log10_density=0.0, source="fixture")
    return {"population": {"magnitude_distribution": law.to_payload()},
            "color_model": fixture_star_color_model()}


def infield_bright_stars(seed: int) -> Golden:
    """The deposited stars brighter than the stellar law. Their real counts give
    none in a small field, so the counts are raised."""
    prior = load_off_field_prior()
    crowded = replace(prior, density_deg2=prior.density_deg2 * 1e5)
    canvas = np.zeros((FIELD_SIDE, FIELD_SIDE, 4), np.float32)
    rng = np.random.default_rng(seed)
    inject_bright_stars(canvas, rng, prior=crowded, mag_min=Config.TRAIN_INFIELD_BRIGHT_MAG_MIN,
                        stellar_prior=EmpiricalStellarPrior.from_payload(star_prior()),
                        pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE)
    return Golden({"stars": canvas}, rng.bit_generator.state)


def live_crops(seed: int, *, side: int = SMALL_FIELD_SIDE, crop: int = 64, visits: int = 1,
               inject_stars: bool = False, **knobs: Any) -> Golden:
    """Crops of the last of ``visits`` calls of :meth:`OnTheFlyForward.crops`.

    Each call makes its own generator from a child of the seed; its state after
    the call is the one stored.
    """
    # The warp and the blackout of these references, which no change of the training defaults moves.
    knobs = {"psf_warp_alpha_max": 20.0, "saturation_mask_prob": 0.2, **knobs}
    if inject_stars:
        knobs = {"star_prior_payload": star_prior(), "star_density_arcmin2": 1200.0, **knobs}
    forward = OnTheFlyForward(psf_sets(), seed=seed, crops_per_field=2, hr_crop_size=crop,
                              inject_stars=inject_stars, **knobs)
    made: list[np.random.Generator] = []
    default_rng = np.random.default_rng

    def recording(source: Any = None) -> np.random.Generator:
        rng = default_rng(source)
        if isinstance(source, np.random.SeedSequence):
            made.append(rng)
        return rng

    with mock.patch.object(np.random, "default_rng", recording):
        for _ in range(visits):
            lr, hr = forward.crops(scene(side, bright_core=False))
    if len(made) != visits:
        raise RuntimeError(f"expected one generator per visit, got {len(made)} for {visits}")
    return Golden({"lr": lr, "hr": hr}, made[-1].bit_generator.state)


#: Named here so that a changed training default cannot turn the artefacts on.
PLAIN = {"nisp_artefacts_mode": "off"}

CASES: dict[str, Callable[[], Golden]] = {
    # ObservationSimulator.process
    "defaults": partial(observe, 1, star_plane=stars()),
    "defaults_without_star_plane": partial(observe, 2),
    "field_mean_psf_without_noise": partial(
        observe, 3, star_plane=stars(), add_noise=False, randomize_psf=False),
    "rare_parts_always": partial(
        observe, 4, star_plane=stars(), distant_star_wing_probability=1.0, noise_region_probability=1.0,
        artifact_config=ArtifactConfig(
            hot_pixel_fraction=1e-3, dead_pixel_fraction=1e-2, streak_rate_per_kpix2=200.0),
        **TRAINING_RECIPE),
    "training_recipe": partial(
        observe, 5, star_plane=stars(), blank_pixels=Config.TRAIN_BLANK_PIXELS, **TRAINING_RECIPE),
    "dr1_light2_without_star_plane": partial(
        observe, 6, blank_pixels="dr1_light2", **TRAINING_RECIPE),
    "q1_blanks_random_roll": partial(
        observe, 7, star_plane=stars(), blank_pixels="q1", psf_unrotated_prob=0.0),
    "bright_stars_on": partial(
        observe_bright_stars, 8, "on", 6e9, blank_pixels="dr1_light2", **TRAINING_RECIPE),
    "off_field_stars": partial(observe_bright_stars, 9, "far,off_field", 1e8, **TRAINING_RECIPE),
    "noise_texture_jitter": partial(
        observe, 10, star_plane=stars(), noise_texture_exposures=(2, 6), noise_texture_white_max=0.5,
        **TRAINING_RECIPE),
    "noise_off": partial(
        observe, 11, star_plane=stars(), add_noise=False, blank_pixels="dr1_light2", **TRAINING_RECIPE),
    "trail_masks": partial(trail_masks, 13),
    "odd_field_dr1_light": partial(
        observe, 12, star_plane=stars(), shape=(253, 200), blank_pixels="dr1_light", **TRAINING_RECIPE),
    # OnTheFlyForward.crops and its star injection
    "infield_bright_stars": partial(infield_bright_stars, 20),
    "live_all_off": partial(live_crops, 21, **PLAIN),
    "live_second_visit": partial(live_crops, 21, visits=2, **PLAIN),
    "live_galaxy_blur": partial(live_crops, 22, galaxy_blur_prob=1.0, **PLAIN),
    "live_flux_scale": partial(live_crops, 23, galaxy_flux_scale_prob=1.0, **PLAIN),
    "live_smooth_light": partial(live_crops, 24, smooth_light_prob=1.0, **PLAIN),
    "live_every_scene_change": partial(
        live_crops, 25, galaxy_blur_prob=1.0, galaxy_flux_scale_prob=1.0, smooth_light_prob=1.0,
        noise_texture_jitter=True, inject_stars=True, **PLAIN),
    "live_stars": partial(live_crops, 26, inject_stars=True, **PLAIN),
    "live_bright_stars_on": partial(
        live_crops, 35, inject_stars=True, **bright_star_kwargs("on"), **PLAIN),
    "live_artefacts_mask": partial(live_crops, 52, side=FIELD_SIDE, crop=252, nisp_artefacts_mode="mask"),
    "live_artefacts_real": partial(live_crops, 52, side=FIELD_SIDE, crop=252, nisp_artefacts_mode="real"),
}


if __name__ == "__main__":
    main(SUITE, CASES, "tests.golden.make_forward_golden")
