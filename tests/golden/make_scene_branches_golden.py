"""Golden cases of the rarer branches of the clean-scene generator.

Rewrite the reference with ``python -m tests.golden.make_scene_branches_golden``,
and only when a change of the numbers is intended, as for ``make_scene_golden``.

Every case pins the pixels, the whole metadata of the field and the generator
state. The galaxies come from the small synthetic TNG atlas of that suite.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from typing import Any
from unittest import mock

import numpy as np

from euclid_polish.config import Config
from euclid_polish.psf.psf_library import make_gaussian_psf
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.generation import tng_lenses
from euclid_polish.sky.generation.cosmos_tng_prior import (
    RANDOM_DONORS,
    CosmosTngDraw,
    GalaxyPrior,
    JointGalaxyPopulationPrior,
)
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.generation.tng_donors import UnusableStampError
from euclid_polish.sky.observation.bright_stars import load_off_field_prior
from euclid_polish.tng import TNGAtlas, TNGPropertyCatalog
from tests.golden.make_forward_golden import star_prior
from tests.golden.make_scene_golden import DONORS, IMAGE_SIDE, LOCATION_FIELD, _atlas
from tests.golden.store import Golden, main
from tests.test_euclid_galaxy_prior import active_payload

SUITE = "scene_branches"


class CatalogPrior(GalaxyPrior):
    """Galaxies with the mass, star-formation rank and redshift of a catalog.

    Parameters
    ----------
    redshift : bool
        Give a redshift. Without one the stamp keeps the colors of the TNG galaxy.
    oversized : float
        Share of radii that no donor reaches, so that the draw is repeated.
    """

    def __init__(self, *, redshift: bool = True, oversized: float = 0.0) -> None:
        self.redshift = redshift
        self.oversized = oversized
        self.calls = 0

    def sample(self, rng: np.random.Generator) -> CosmosTngDraw:
        self.calls += 1
        radius = 30.0 if rng.random() < self.oversized else float(rng.uniform(0.05, 0.6))
        return CosmosTngDraw(
            catalog_id=f"catalog:{self.calls}", mag_hst_f814w=23.0, target_vis_mag=23.1,
            target_vis_flux_e=float(rng.uniform(500.0, 5000.0)),
            z=float(rng.uniform(0.2, 2.0)) if self.redshift else float("nan"), logmass=10.0,
            re_arcsec=radius, imputed_size=False, brightness_transfer="fixture",
            mass_quantile=float(rng.random()), ssfr_quantile=float(rng.random()),
            activity_class="quenched" if rng.random() < 0.3 else "star_forming", logssfr=-10.0)

    def proxy_logmass(self, quantile: float, activity_class: str) -> float:
        return 8.0 + quantile + (1.0 if activity_class == "quenched" else 0.0)


class RandomDonorPrior(CatalogPrior):
    """The same draws, with donors picked whatever their mass."""

    morphology_mode = RANDOM_DONORS
    surface_density_arcmin2 = 400.0
    population_label = "fixture_random_donors"


@contextmanager
def _one_donor_without_a_mass() -> Iterator[None]:
    """Let the atlas open without the properties of its first donor. A real manifest
    needs every mass, so only an atlas that is made by hand can lack one."""
    open_atlas = TNGAtlas.open

    def incomplete(*args: Any, **kwargs: Any) -> TNGAtlas:
        atlas = open_atlas(*args, **kwargs)
        rows = {gid: row for gid, row in atlas.properties.items() if gid != DONORS[0][0]}
        return replace(atlas, properties=TNGPropertyCatalog(rows, atlas.properties.source_identity))

    with mock.patch.object(TNGAtlas, "open", incomplete):
        yield


def _without_location(value: Any) -> Any:
    """``value`` without the fields that name the temporary atlas, at any depth."""
    if isinstance(value, dict):
        return {key: _without_location(item) for key, item in value.items() if key != LOCATION_FIELD}
    if isinstance(value, list):
        return [_without_location(item) for item in value]
    return value


def _simulator(prior: Any, *, vis_psf_set: PSFSet | None = None, **settings: Any) -> SkySimulator:
    return SkySimulator(prior, SkySimulatorConfig(**{
        "image_size": IMAGE_SIDE, "star_density_arcmin2": 0.0, "lens_density_arcmin2": 0.0,
        "star_prior_payload": star_prior(), **_atlas()[1], **settings}), vis_psf_set=vis_psf_set)


def _fields(simulator: SkySimulator, seed: int, fields: int = 1, **counts: Any) -> Golden:
    """``fields`` scenes in a row; a scene that fails ends the case with its message."""
    rng = np.random.default_rng(seed)
    arrays, text = {}, []
    for index in range(fields):
        try:
            image, meta = simulator.simulate_field(rng, **counts)
        except RuntimeError as exc:
            text.append(f"{type(exc).__name__}: {exc}")
            break
        arrays[f"sky{index}"] = np.asarray(image.data)
        text.append(repr(_without_location(meta)))
    return Golden(arrays, rng.bit_generator.state, text="\n".join(text))


def _wide_psfs() -> PSFSet:
    """Two VIS kernels wider than the nominal one."""
    return PSFSet.from_psfs([
        make_gaussian_psf(fwhm, Config.DEFAULT_PIXEL_SCALE, size=81) for fwhm in (0.2, 0.4)])


def catalog_galaxies(seed: int, prior: Callable[[], CatalogPrior], *, wide_psfs: bool = False,
                     **settings: Any) -> Golden:
    """Two fields with the donors that follow mass and star-formation rank."""
    if wide_psfs:
        settings["vis_psf_set"] = _wide_psfs()
    return _fields(_simulator(prior(), galaxy_density_arcmin2=250.0, **settings), seed, 2)


def joint_galaxies(seed: int, *, n_galaxies: int | None = None, **settings: Any) -> Golden:
    """Two fields of the joint Euclid population."""
    prior = JointGalaxyPopulationPrior(active_payload())
    settings.setdefault("galaxy_density_arcmin2", prior.surface_density_arcmin2)
    return _fields(_simulator(prior, **settings), seed, 2, n_galaxies=n_galaxies)


def rejected_stamps(seed: int, step: str, rejections: int, **counts: int) -> Golden:
    """A field where the first calls of one step of the renderer fail."""
    simulator = _simulator(JointGalaxyPopulationPrior(active_payload()), galaxy_density_arcmin2=0.0,
                           lens_density_arcmin2=0.0)
    working, calls = getattr(simulator.tng_renderer, step), iter(range(10**9))

    def failing(*args: Any, **kwargs: Any) -> Any:
        if next(calls) < rejections:
            raise UnusableStampError("the stamp has no light")
        return working(*args, **kwargs)

    with mock.patch.object(simulator.tng_renderer, step, failing):
        return _fields(simulator, seed, **counts)


@contextmanager
def _crowded_sky(factor: float) -> Iterator[None]:
    """Raise the counts of bright stars, which put none in a small field."""
    density = load_off_field_prior().density_deg2
    density *= factor
    try:
        yield
    finally:
        density /= factor


def stars(seed: int, *, deposit_stars: bool) -> Golden:
    """Faint and bright stars from their densities, recorded or also drawn."""
    simulator = _simulator(None, galaxy_density_arcmin2=0.0, star_density_arcmin2=200.0,
                           infield_bright_stars=True, infield_bright_mag_min=9.0)
    with _crowded_sky(2.0**17):
        return _fields(simulator, seed, 2, deposit_stars=deposit_stars)


def lenses(seed: int, *, prior: Any = None, joint: bool = False, all_masses: bool = True,
           **settings: Any) -> Golden:
    """Lens systems alone."""
    if joint:
        prior = JointGalaxyPopulationPrior(active_payload())
    with nullcontext() if all_masses else _one_donor_without_a_mass():
        simulator = _simulator(prior, galaxy_density_arcmin2=0.0, **{"lens_density_arcmin2": 120.0, **settings})
    return _fields(simulator, seed, 2)


def lenses_with_bright_sources(seed: int) -> Golden:
    """Lens systems whose sources must be brighter than most are."""
    with mock.patch.object(tng_lenses, "LENS_SHOWABLE_MIN_SRC_VIS_E", 3e5):
        return lenses(seed, lens_require_showable=True, lens_density_arcmin2=400.0)


CASES: dict[str, Callable[[], Golden]] = {
    "catalog_with_redshift": partial(catalog_galaxies, 1, CatalogPrior),
    "catalog_without_redshift": partial(catalog_galaxies, 2, partial(CatalogPrior, redshift=False)),
    "catalog_measured_psf": partial(catalog_galaxies, 3, CatalogPrior, wide_psfs=True),
    "oversized_galaxies_are_redrawn": partial(catalog_galaxies, 4, partial(CatalogPrior, oversized=0.4)),
    "only_oversized_galaxies": partial(catalog_galaxies, 5, partial(CatalogPrior, oversized=1.0)),
    "random_donors": partial(catalog_galaxies, 6, RandomDonorPrior),
    "joint_strict": partial(joint_galaxies, 7, strict_population_artifacts=True),
    "joint_thinned": partial(joint_galaxies, 8, galaxy_density_arcmin2=100.0,
                             galaxy_thinning_max_density_arcmin2=200.0),
    "joint_no_off_field": partial(joint_galaxies, 9, galaxy_off_field_padding_hr_pix=0),
    "joint_wide_frame": partial(joint_galaxies, 10, galaxy_off_field_padding_hr_pix=150),
    "joint_fixed_count": partial(joint_galaxies, 11, n_galaxies=2),
    "two_rejected_stamps": partial(rejected_stamps, 12, "normalize_vis_2fwhm", 2, n_galaxies=3),
    "off_field_stamp_misses_the_field": partial(
        catalog_galaxies, 17, CatalogPrior, galaxy_off_field_padding_hr_pix=150, image_size=32),
    "only_rejected_stamps": partial(rejected_stamps, 13, "normalize_vis_2fwhm", 10**6, n_galaxies=3),
    "stars_recorded": partial(stars, 14, deposit_stars=False),
    "stars_deposited": partial(stars, 14, deposit_stars=True),
    "lenses_with_tng_colors": partial(lenses, 15),
    "lenses_with_tng_colors_strict": partial(lenses, 16, prior=CatalogPrior(), strict_population_artifacts=True),
    "lenses_with_drawn_colors": partial(lenses, 17, joint=True),
    "lenses_without_a_mass": partial(lenses, 18, all_masses=False,
                                     lens_sigma_v_min_kms=200.0, lens_sigma_v_max_kms=300.0),
    "lenses_showable": partial(lenses, 19, lens_require_showable=True, lens_density_arcmin2=400.0),
    "lenses_showable_drawn_colors": partial(lenses, 20, joint=True, lens_require_showable=True,
                                            lens_density_arcmin2=400.0),
    "lenses_with_bright_sources": partial(lenses_with_bright_sources, 26),
    "light_lenses_are_redrawn": partial(lenses, 6, all_masses=False, lens_sigma_v_min_kms=40.0,
                                        lens_sigma_v_max_kms=90.0),
    "lenses_larger_than_their_galaxy": partial(lenses, 21, lens_theta_e_min_re_ratio=2.0),
    "no_lens_is_large_enough": partial(lenses, 22, lens_theta_e_min_re_ratio=1e3),
    "rejected_lens_stamps": partial(
        rejected_stamps, 24, "render_physical_at_redshift", 2, n_galaxies=0, n_lenses=2),
    "rejected_lens_colors": partial(
        rejected_stamps, 25, "apply_empirical_colors", 1, n_galaxies=0, n_lenses=2),
    "everything": partial(joint_galaxies, 23, star_density_arcmin2=200.0, lens_density_arcmin2=100.0,
                          infield_bright_stars=True, strict_population_artifacts=True),
}


if __name__ == "__main__":
    main(SUITE, CASES, "tests.golden.make_scene_branches_golden")
