"""Single galaxies of a scene: a draw from the population and the light of a TNG donor that matches it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from euclid_polish.sky.generation.cosmos_tng_prior import CosmosTngDraw, JointGalaxyPopulationPrior
from euclid_polish.sky.generation.derived_streams import derived_stream
from euclid_polish.sky.generation.field_geometry import FieldGeometry
from euclid_polish.sky.generation.galaxy_record import GalaxyPrior
from euclid_polish.sky.generation.mer_aperture import MerAperture
from euclid_polish.sky.generation.tng_donors import DonorPick, NoRenderableTNGDonorError, TNGDonors
from euclid_polish.tng import TNGRenderer
from euclid_polish.tng.types import RenderedTNG, TNGView

#: A galaxy that cannot be rendered is drawn again this many times in all.
_ATTEMPTS = 32

# The colors have a stream of their own, because their number of draws varies. They can then never shift
# the donor, the rotation or the brightness.
_COLOR_SEED_TAG = 0x434F4C52  # ``COLR``


@dataclass(frozen=True)
class SceneGalaxy:
    """One galaxy: what was drawn for it, the donor of its shape, and its light."""

    draw: CosmosTngDraw
    pick: DonorPick
    rendered: RenderedTNG


@dataclass(frozen=True)
class _ChosenView:
    draw: CosmosTngDraw
    pick: DonorPick
    view: TNGView


class TNGGalaxies:
    """Draws galaxies from a population and renders them with TNG donors.

    The joint population has no redshift. Its radius comes first, then the brightness at that radius, then
    the colors and the star-formation rate, whose rank picks the donor. After rendering, one scale sets the
    VIS flux in the MER aperture and three more set the colors. The other populations give a redshift or a
    flux, and the renderer keeps the colors of the donor.

    Parameters
    ----------
    prior : GalaxyPrior
        The population.
    donors : TNGDonors
        The donors. Every galaxy changes their balance.
    renderer : TNGRenderer
        Renders the donor on the pixels of the scene.
    field : FieldGeometry
        Size of the scene.
    """

    def __init__(self, prior: GalaxyPrior, donors: TNGDonors, renderer: TNGRenderer,
                 field: FieldGeometry) -> None:
        self._prior = prior
        self._donors = donors
        self._renderer = renderer
        self._field = field

    def generate(self, rng: np.random.Generator, *, off_field_position: tuple[float, float] | None = None,
                 on_view_chosen: Callable[[], None] | None = None) -> SceneGalaxy | None:
        """Draw and render one galaxy.

        A radius that no donor can have, and a stamp that cannot get its flux or its colors, are drawn again.

        Parameters
        ----------
        rng : numpy Generator
            The stream of this galaxy.
        off_field_position : tuple of float, optional
            Position of a galaxy outside the field. If its light does not reach the field, the result is
            None.
        on_view_chosen : callable, optional
            Called once the donor is known, before it is rendered.

        Raises
        ------
        RuntimeError
            If no attempt gives a galaxy.
        """
        color_rng = derived_stream(rng, _COLOR_SEED_TAG)
        problem, cause = "", None
        for _ in range(_ATTEMPTS):
            try:
                chosen = self._choose_view(rng, color_rng, off_field_position, commit=True)
            except NoRenderableTNGDonorError as exc:
                problem, cause = "geometries outside the shrink-only donor support", exc
                continue
            if chosen is None:
                return None
            if on_view_chosen is not None:
                on_view_chosen()
            rendered = self._render(chosen, rng)
            if isinstance(self._prior, JointGalaxyPopulationPrior):
                fwhm = self._prior.sample_aperture_fwhm(rng, magnitude=chosen.draw.target_vis_mag)
                aperture = MerAperture.of(fwhm, self._field.pixel_scale)
                try:
                    rendered = self._calibrated(rendered, chosen.draw, aperture)
                except ValueError as exc:
                    problem, cause = "unusable 2FWHM stamps", exc
                    continue
            return SceneGalaxy(chosen.draw, chosen.pick, rendered)
        raise RuntimeError(f"TNG population produced {_ATTEMPTS} {problem}") from cause

    def peek_view(self, rng: np.random.Generator, *,
                  off_field_position: tuple[float, float] | None = None) -> TNGView | None:
        """The donor view that :meth:`generate` would choose first with this ``rng``.

        The donor balance stays as it is. The real draw takes another view only if a galaxy before it is
        drawn again. None means that nothing would be rendered, or that the population is not the joint one.
        """
        if not isinstance(self._prior, JointGalaxyPopulationPrior):
            return None
        color_rng = derived_stream(rng, _COLOR_SEED_TAG)
        for _ in range(_ATTEMPTS):
            try:
                chosen = self._choose_view(rng, color_rng, off_field_position, commit=False)
            except NoRenderableTNGDonorError:
                continue
            return None if chosen is None else chosen.view
        return None

    def _choose_view(self, rng: np.random.Generator, color_rng: np.random.Generator,
                     off_field_position: tuple[float, float] | None, *, commit: bool) -> _ChosenView | None:
        draw = self._draw(rng, color_rng, off_field_position)
        if draw is None:
            return None
        pick = self._pick_donor(rng, draw, commit=commit)
        views = self._donors.atlas.eligible_views(pick.galaxy, draw.re_arcsec, self._field.pixel_scale)
        if not views:
            raise RuntimeError("selected TNG donor has no shrink-only view")
        return _ChosenView(draw, pick, views[int(rng.integers(0, len(views)))])

    def _draw(self, rng: np.random.Generator, color_rng: np.random.Generator,
              off_field_position: tuple[float, float] | None) -> CosmosTngDraw | None:
        """A galaxy of the population, or None if its light cannot reach the field."""
        prior = self._prior
        if isinstance(prior, JointGalaxyPopulationPrior):
            geometry = prior.sample_geometry(rng)
            if not self._reaches_field(off_field_position, geometry.re_arcsec):
                return None
            return prior.complete_draw(geometry, rng, color_rng=color_rng)
        draw = prior.sample(rng)
        return draw if self._reaches_field(off_field_position, draw.re_arcsec) else None

    def _reaches_field(self, off_field_position: tuple[float, float] | None, re_arcsec: float) -> bool:
        return off_field_position is None or self._field.galaxy_reaches_field(off_field_position, re_arcsec)

    def _pick_donor(self, rng: np.random.Generator, draw: CosmosTngDraw, *, commit: bool) -> DonorPick:
        prior = self._prior
        if isinstance(prior, JointGalaxyPopulationPrior):
            return self._donors.pick_by_sfr_rank(
                rng, sfr_rank=draw.sfr_rank, target_re_arcsec=draw.re_arcsec, commit=commit)
        if getattr(prior, "morphology_mode", "") == "balanced_random_tng_atlas":
            return self._donors.pick_any(rng, target_re_arcsec=draw.re_arcsec)
        pick = self._donors.pick_by_quantiles(
            rng, mass_quantile=draw.mass_quantile, ssfr_quantile=draw.ssfr_quantile,
            activity_class=draw.activity_class, target_re_arcsec=draw.re_arcsec)
        proxy_logmass = getattr(prior, "proxy_logmass", None)
        if proxy_logmass is None:
            return pick
        return replace(pick, proxy_logmass=float(proxy_logmass(pick.tng_mass_quantile, pick.activity_class)))

    def _render(self, chosen: _ChosenView, rng: np.random.Generator) -> RenderedTNG:
        view, draw = chosen.view, chosen.draw
        if isinstance(self._prior, JointGalaxyPopulationPrior):
            return self._renderer.render_observed_radius(view, draw.re_arcsec, rng=rng)
        if np.isfinite(draw.z):
            return self._renderer.render_observed_radius_at_redshift(
                view, draw.re_arcsec, draw.z, rng=rng, target_vis_flux_e=draw.target_vis_flux_e)
        return self._renderer.render_observed_radius(
            view, draw.re_arcsec, rng=rng, target_vis_flux_e=draw.target_vis_flux_e)

    def _calibrated(self, rendered: RenderedTNG, draw: CosmosTngDraw, aperture: MerAperture) -> RenderedTNG:
        """``rendered`` with the drawn VIS flux in the aperture and the drawn colors.

        A stamp that cannot have them is a ValueError.
        """
        normalized = self._renderer.normalize_vis_2fwhm(
            rendered,
            target_flux_e=draw.target_vis_flux_e,
            psf_kernel=aperture.kernel,
            psf_fwhm_arcsec=aperture.fwhm_arcsec,
            psf_identity=aperture.source,
        )
        return self._renderer.apply_empirical_colors(
            normalized,
            target_ratios=(draw.ratio_y, draw.ratio_j, draw.ratio_h),
            color_pooling=draw.color_pooling,
            neighborhood_rows=draw.color_neighborhood_rows,
            calibration_fingerprint=draw.physical_model_fingerprint,
        )
