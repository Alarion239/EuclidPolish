"""Single galaxies of a scene: a draw from the population and the light of a TNG donor that matches it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from euclid_polish.sky.generation.cosmos_tng_prior import CosmosTngDraw, GalaxyPrior
from euclid_polish.sky.generation.derived_streams import derived_stream
from euclid_polish.sky.generation.field_geometry import FieldGeometry
from euclid_polish.sky.generation.galaxy_rules import rules_for
from euclid_polish.sky.generation.mer_aperture import GAUSSIAN_IN_STAMP
from euclid_polish.sky.generation.tng_donors import (
    DonorPick,
    NoRenderableTNGDonorError,
    TNGDonors,
    UnusableStampError,
)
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

    Parameters
    ----------
    prior : GalaxyPrior
        The population. Its kind decides how a donor is picked and scaled, see
        :mod:`~euclid_polish.sky.generation.galaxy_rules`.
    donors : TNGDonors
        The donors. Every galaxy changes their balance.
    renderer : TNGRenderer
        Renders the donor on the pixels of the scene.
    field : FieldGeometry
        Size of the scene.
    vis_aperture : str
        ``SkySimulatorConfig.vis_aperture``.
    """

    def __init__(self, prior: GalaxyPrior, donors: TNGDonors, renderer: TNGRenderer,
                 field: FieldGeometry, *, vis_aperture: str = GAUSSIAN_IN_STAMP) -> None:
        self._rules = rules_for(prior, donors, renderer, field.pixel_scale, vis_aperture)
        self._donors = donors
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
            try:
                rendered = self._rules.render(chosen.view, chosen.draw, rng)
            except UnusableStampError as exc:
                problem, cause = "unusable 2FWHM stamps", exc
                continue
            return SceneGalaxy(chosen.draw, chosen.pick, rendered)
        raise RuntimeError(f"TNG population produced {_ATTEMPTS} {problem}") from cause

    def peek_view(self, rng: np.random.Generator, *,
                  off_field_position: tuple[float, float] | None = None) -> TNGView | None:
        """The donor view that :meth:`generate` would choose first with this ``rng``.

        The donor balance stays as it is. The real draw takes another view only if a galaxy before it is
        drawn again. None means that nothing would be rendered, or that the rules of the population cannot
        look ahead.
        """
        if not self._rules.looks_ahead:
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
        draw = self._rules.draw(rng, color_rng, partial(self._reaches_field, off_field_position))
        if draw is None:
            return None
        pick = self._rules.pick_donor(rng, draw, commit=commit)
        views = self._donors.atlas.eligible_views(pick.galaxy, draw.re_arcsec, self._field.pixel_scale)
        if not views:
            raise RuntimeError("selected TNG donor has no shrink-only view")
        return _ChosenView(draw, pick, views[int(rng.integers(0, len(views)))])

    def _reaches_field(self, off_field_position: tuple[float, float] | None, re_arcsec: float) -> bool:
        return off_field_position is None or self._field.galaxy_reaches_field(off_field_position, re_arcsec)
