"""How the galaxies of each kind of population are drawn, matched with a TNG donor and brought to their light.

:func:`rules_for` chooses the rules once, when the simulator is built:

* :class:`JointGalaxies`: the joint Euclid population. The drawn star-formation rate picks the donor, and the
  stamp gets the drawn VIS flux in the MER aperture and the drawn colors.
* :class:`CatalogGalaxies`: a population with masses and star-formation rates, whose ranks pick the donor.
* :class:`RandomDonorGalaxies`: a population without them. Every donor of a fitting size is possible.

The galaxies of the last two keep the colors of their donor, shifted by the redshift if they have one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from euclid_polish.sky.generation.cosmos_tng_prior import (
    RANDOM_DONORS,
    CosmosTngDraw,
    GalaxyPrior,
    JointGalaxyPopulationPrior,
)
from euclid_polish.sky.generation.mer_aperture import GAUSSIAN_IN_STAMP, MerAperture
from euclid_polish.sky.generation.tng_donors import DonorPick, TNGDonors, UnusableStampError
from euclid_polish.tng import TNGRenderer
from euclid_polish.tng.types import RenderedTNG, TNGView


class GalaxyRules(ABC):
    """The rules for one kind of population.

    Parameters
    ----------
    donors : TNGDonors
        The donors. Every pick changes their balance.
    renderer : TNGRenderer
        Renders a donor on the pixels of the scene.

    Attributes
    ----------
    looks_ahead : bool
        Whether a donor can be picked without counting it, to read its files early.
    """

    looks_ahead = False

    def __init__(self, donors: TNGDonors, renderer: TNGRenderer) -> None:
        self._donors = donors
        self._renderer = renderer

    @abstractmethod
    def draw(self, rng: np.random.Generator, color_rng: np.random.Generator,
             is_wanted: Callable[[float], bool]) -> CosmosTngDraw | None:
        """Draw a galaxy, or None if ``is_wanted`` refuses its half-light radius in arcsec."""

    @abstractmethod
    def pick_donor(self, rng: np.random.Generator, draw: CosmosTngDraw, *, commit: bool) -> DonorPick:
        """Pick the donor of ``draw``. ``commit=False`` is for rules that look ahead only."""

    def render(self, view: TNGView, draw: CosmosTngDraw, rng: np.random.Generator) -> RenderedTNG:
        """The light of ``draw`` with the shape of ``view``.

        Raises
        ------
        UnusableStampError
            If the stamp cannot get its flux or its colors.
        """
        if np.isfinite(draw.z):
            return self._renderer.render_observed_radius_at_redshift(
                view, draw.re_arcsec, draw.z, rng=rng, target_vis_flux_e=draw.target_vis_flux_e)
        return self._renderer.render_observed_radius(
            view, draw.re_arcsec, rng=rng, target_vis_flux_e=draw.target_vis_flux_e)


class CatalogGalaxies(GalaxyRules):
    """Donors with a similar rank in mass and in specific star-formation rate."""

    def __init__(self, prior: GalaxyPrior, donors: TNGDonors, renderer: TNGRenderer) -> None:
        super().__init__(donors, renderer)
        self._prior = prior

    def draw(self, rng: np.random.Generator, color_rng: np.random.Generator,
             is_wanted: Callable[[float], bool]) -> CosmosTngDraw | None:
        draw = self._prior.sample(rng)
        return draw if is_wanted(draw.re_arcsec) else None

    def pick_donor(self, rng: np.random.Generator, draw: CosmosTngDraw, *, commit: bool) -> DonorPick:
        pick = self._donors.pick_by_quantiles(
            rng, mass_quantile=draw.mass_quantile, ssfr_quantile=draw.ssfr_quantile,
            activity_class=draw.activity_class, target_re_arcsec=draw.re_arcsec)
        return replace(pick, proxy_logmass=float(
            self._prior.proxy_logmass(pick.tng_mass_quantile, pick.activity_class)))


class RandomDonorGalaxies(CatalogGalaxies):
    """Donors whatever their mass and star-formation rate."""

    def pick_donor(self, rng: np.random.Generator, draw: CosmosTngDraw, *, commit: bool) -> DonorPick:
        return self._donors.pick_any(rng, target_re_arcsec=draw.re_arcsec)


class JointGalaxies(GalaxyRules):
    """The joint Euclid population, which has no redshift.

    The radius comes first, then the brightness at that radius, then the colors and the star-formation rate,
    whose rank picks the donor. After rendering, one scale sets the VIS flux in the MER aperture and three
    more set the colors.

    Parameters
    ----------
    pixel_scale : float
        Pixel scale of the scene in arcsec.
    vis_aperture : str
        How the MER aperture is modeled, see :mod:`~euclid_polish.sky.generation.mer_aperture`.
    """

    looks_ahead = True

    def __init__(self, prior: JointGalaxyPopulationPrior, donors: TNGDonors, renderer: TNGRenderer,
                 pixel_scale: float, vis_aperture: str = GAUSSIAN_IN_STAMP) -> None:
        super().__init__(donors, renderer)
        self._prior = prior
        self._pixel_scale = pixel_scale
        self._vis_aperture = vis_aperture

    def draw(self, rng: np.random.Generator, color_rng: np.random.Generator,
             is_wanted: Callable[[float], bool]) -> CosmosTngDraw | None:
        geometry = self._prior.sample_geometry(rng)
        if not is_wanted(geometry.re_arcsec):
            return None
        return self._prior.complete_draw(geometry, rng, color_rng=color_rng)

    def pick_donor(self, rng: np.random.Generator, draw: CosmosTngDraw, *, commit: bool) -> DonorPick:
        return self._donors.pick_by_sfr_rank(
            rng, sfr_rank=draw.sfr_rank, target_re_arcsec=draw.re_arcsec, commit=commit)

    def render(self, view: TNGView, draw: CosmosTngDraw, rng: np.random.Generator) -> RenderedTNG:
        rendered = self._renderer.render_observed_radius(view, draw.re_arcsec, rng=rng)
        aperture = MerAperture.of(
            self._prior.sample_aperture_fwhm(rng, magnitude=draw.target_vis_mag), self._pixel_scale,
            self._vis_aperture)
        try:
            normalized = self._renderer.normalize_vis_2fwhm(
                rendered,
                target_flux_e=draw.target_vis_flux_e,
                psf_kernel=aperture.kernel,
                psf_fwhm_arcsec=aperture.fwhm_arcsec,
                psf_identity=aperture.source,
                cut_at_stamp=aperture.cut_at_stamp,
            )
            return self._renderer.apply_empirical_colors(
                normalized,
                target_ratios=(draw.ratio_y, draw.ratio_j, draw.ratio_h),
                color_pooling=draw.color_pooling,
                neighborhood_rows=draw.color_neighborhood_rows,
                calibration_fingerprint=draw.physical_model_fingerprint,
            )
        except ValueError as exc:
            raise UnusableStampError(str(exc)) from exc


def rules_for(prior: GalaxyPrior, donors: TNGDonors, renderer: TNGRenderer,
              pixel_scale: float, vis_aperture: str = GAUSSIAN_IN_STAMP) -> GalaxyRules:
    """The rules for the kind of population that ``prior`` is. Only the joint one has an aperture."""
    if isinstance(prior, JointGalaxyPopulationPrior):
        return JointGalaxies(prior, donors, renderer, pixel_scale, vis_aperture)
    if prior.morphology_mode == RANDOM_DONORS:
        return RandomDonorGalaxies(prior, donors, renderer)
    return CatalogGalaxies(prior, donors, renderer)
