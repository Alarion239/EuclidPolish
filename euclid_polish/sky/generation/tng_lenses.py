"""Strong lenses of a scene: one TNG galaxy in front, another one behind it."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from euclid_polish.instrument import EUCLID
from euclid_polish.photometry import electrons_to_ab_mag
from euclid_polish.sky.generation.derived_streams import derived_stream
from euclid_polish.sky.generation.lens_population import (
    LensParams,
    render_lens_to_multiband_canvas,
    sample_lens_geometry,
)
from euclid_polish.sky.generation.priors.conditional_color_sfr import ColorSFRDraw, ConditionalColorSFRSampler
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.generation.tng_donors import UnusableStampError
from euclid_polish.tng import TNGAtlas, TNGGalaxy, TNGRenderer
from euclid_polish.tng.redshift import (
    compactness_factor,
    physical_pc_to_arcsec,
    sigma_v_from_stellar_mass,
)
from euclid_polish.tng.types import N_ORIENTATIONS, TNG_NATIVE_PC_PER_PIXEL, RenderedTNG, TNGView

log = logging.getLogger(__name__)

_NAN = float("nan")
_ATTEMPTS = 32
_COLOR_SEED_TAG = 0x4C434C52  # ``LCLR``
# Lenses for posters and figures, not for training: the smallest Einstein radius as a fraction of the
# visible radius of the deflector, and the smallest VIS flux of the lensed source (e⁻). A showable system
# passes both before it is rendered.
LENS_SHOWABLE_THETA_E_FRAC = 0.5
LENS_SHOWABLE_MIN_SRC_VIS_E = 1000.0


@dataclass(frozen=True)
class _Deflector:
    """The galaxy in front: its view, stellar mass, velocity dispersion and half-light radius on the sky."""

    view: TNGView
    stellar_mass_msun: float
    sigma_v_kms: float
    re_arcsec: float


@dataclass(frozen=True)
class _ComponentLight:
    """One rendered galaxy of a lens, and the drawn colors if it got new ones."""

    stamp: RenderedTNG
    sfr_class: str = ""
    colors: ColorSFRDraw | None = None

    def color_record(self, name: str) -> dict[str, Any]:
        colors = self.colors
        return {
            f"{name}_vis_minus_y_mag": _NAN if colors is None else float(colors.vis_minus_y),
            f"{name}_y_j_color_mag": _NAN if colors is None else float(colors.y_minus_j),
            f"{name}_j_h_color_mag": _NAN if colors is None else float(colors.j_minus_h),
            f"{name}_color_pooling": "" if colors is None else str(colors.pooling),
        }


@dataclass(frozen=True)
class SceneLens:
    """A rendered lens system. Its place on the scene is free."""

    params: LensParams
    deflector: _Deflector
    deflector_light: _ComponentLight
    source_light: _ComponentLight
    pixel_scale: float

    def paint(self, canvas: np.ndarray, position: tuple[float, float]) -> None:
        """Add the light of both galaxies to ``canvas``, with the deflector at ``position`` (HR pixels)."""
        placed = replace(self.params, centre_x_pix=position[0], centre_y_pix=position[1])
        render_lens_to_multiband_canvas(
            canvas, params=placed, pixel_scale=self.pixel_scale,
            lens_light_stamp=self.deflector_light.stamp, source_stamp=self.source_light.stamp)

    def record(self, position: tuple[float, float]) -> dict[str, Any]:
        """The record of the system at ``position`` in the source catalog."""
        params, deflector = self.params, self.deflector
        lens_stamp, source_stamp = self.deflector_light.stamp, self.source_light.stamp
        lens_trace, source_trace = lens_stamp.record_fields(), source_stamp.record_fields()
        return {
            "type": "lens",
            "x_pix": float(position[0]),
            "y_pix": float(position[1]),
            "z_lens": float(params.z_lens),
            "z_source": float(params.z_source),
            "theta_E_arcsec": float(params.theta_E_arcsec),
            "sie_axis_ratio": float(params.lens_q),
            "sigma_v_kms": float(deflector.sigma_v_kms),
            "lens_mstar_msun": float(deflector.stellar_mass_msun),
            "lens_apparent_re_arcsec": float(deflector.re_arcsec),
            "lens_light_render": "tng",
            "lens_light_re_arcsec": float(deflector.re_arcsec),
            "source_render": "tng",
            "lens_subhalo_id": str(deflector.view.subhalo_id),
            "lens_orientation": lens_trace["orientation"],
            "source_subhalo_id": source_trace["subhalo_id"],
            "source_orientation": source_trace["orientation"],
            "radius_manifest_fingerprint": deflector.view.radius_manifest_fingerprint,
            "lens_tng_trace": lens_trace,
            "source_tng_trace": source_trace,
            "lens_visible_r_arcsec": float(lens_stamp.shape[0] * self.pixel_scale / 2.0),
            "source_flux_vis_e": source_stamp.flux_e("VIS"),
            "lens_color_policy": (
                "legacy_band_drift" if self.deflector_light.colors is None
                else "achromatic_dimming_plus_empirical_class_colors"
            ),
            "lens_sfr_class": self.deflector_light.sfr_class,
            "source_sfr_class": self.source_light.sfr_class,
            **self.deflector_light.color_record("lens"),
            **self.source_light.color_record("source"),
        }


class TNGLenses:
    """Draws and renders lens systems from a TNG atlas, without a catalog.

    The mass of the deflector gives its velocity dispersion, and that the geometry. A system counts only if
    its Einstein radius is large enough for the size of the deflector.

    Parameters
    ----------
    atlas : TNGAtlas
        Galaxies for both roles.
    renderer : TNGRenderer
        Renders them at their redshifts.
    config : SkySimulatorConfig
        The ``lens_*`` settings, the pixel scale and the strictness of the scene.
    colors : ConditionalColorSFRSampler or None
        If given, the redshift only dims the light, and the colors are drawn: quenched ones for the
        deflector, star-forming ones for the source. Otherwise the renderer shifts the bands itself.
    """

    def __init__(self, atlas: TNGAtlas, renderer: TNGRenderer, config: SkySimulatorConfig,
                 colors: ConditionalColorSFRSampler | None) -> None:
        self._atlas = atlas
        self._renderer = renderer
        self._config = config
        self._colors = colors

    def generate(self, rng: np.random.Generator) -> SceneLens | None:
        """Draw systems until one can be used. None, with a logged warning, if 32 in a row cannot."""
        for _ in range(_ATTEMPTS):
            system = self._attempt(rng)
            if system is not None:
                return system
        log.warning("none of %d drawn lens systems can be used; the scene gets one lens less", _ATTEMPTS)
        return None

    def _attempt(self, rng: np.random.Generator) -> SceneLens | None:
        galaxy = self._random_galaxy(rng)
        orientation = int(rng.integers(1, N_ORIENTATIONS + 1))
        stellar_mass, sigma_v = self._stellar_mass_and_dispersion(galaxy, rng)
        params = sample_lens_geometry(rng, sigma_v)
        if params is None:
            return None
        view = self._atlas.view(galaxy, orientation)
        re_arcsec = physical_pc_to_arcsec(
            view.native_re_px * TNG_NATIVE_PC_PER_PIXEL, params.z_lens) / compactness_factor(params.z_lens)
        if params.theta_E_arcsec < self._config.lens_theta_e_min_re_ratio * re_arcsec:
            return None
        source_galaxy = self._random_galaxy(rng)
        source_view = self._atlas.view(source_galaxy, int(rng.integers(1, N_ORIENTATIONS + 1)))
        if self._config.lens_require_showable and not self._is_showable(params, view, source_view):
            return None
        try:
            deflector_light, source_light = self._render(params, view, source_view, rng)
        except UnusableStampError:
            return None
        return SceneLens(params, _Deflector(view, stellar_mass, sigma_v, re_arcsec),
                         deflector_light, source_light, self._config.pixel_scale)

    def _random_galaxy(self, rng: np.random.Generator) -> TNGGalaxy:
        return self._atlas.galaxies[int(rng.integers(0, len(self._atlas)))]

    def _stellar_mass_and_dispersion(self, galaxy: TNGGalaxy,
                                     rng: np.random.Generator) -> tuple[float, float]:
        """Stellar mass in solar masses and velocity dispersion in km/s.

        A galaxy without a mass gets a random dispersion, or is refused if the scene is strict.
        """
        row = self._atlas.properties.get(galaxy.subhalo_id)
        stellar_mass = _NAN if row is None else row.stellar_mass_msun
        sigma_v = sigma_v_from_stellar_mass(stellar_mass, rng)
        if not math.isfinite(sigma_v):
            if self._config.strict_population_artifacts:
                raise ValueError(f"TNG stellar mass is invalid for strict lens {galaxy.subhalo_id}")
            sigma_v = float(rng.uniform(self._config.lens_sigma_v_min_kms, self._config.lens_sigma_v_max_kms))
        return stellar_mass, sigma_v

    def _is_showable(self, params: LensParams, view: TNGView, source_view: TNGView) -> bool:
        """Whether the ring is outside the visible light of the deflector, and the source bright enough."""
        chromatic = self._colors is None
        visible_radius = self._renderer.predict_visible_radius_arcsec(
            view, params.z_lens, chromatic=chromatic)
        if params.theta_E_arcsec < LENS_SHOWABLE_THETA_E_FRAC * visible_radius:
            return False
        source_flux = self._renderer.predict_vis_flux_e(source_view, params.z_source, chromatic=chromatic)
        return not source_flux < LENS_SHOWABLE_MIN_SRC_VIS_E

    def _render(self, params: LensParams, view: TNGView, source_view: TNGView,
                rng: np.random.Generator) -> tuple[_ComponentLight, _ComponentLight]:
        """The light of the deflector and of the source."""
        chromatic = self._colors is None
        deflector = self._renderer.render_physical_at_redshift(
            view, params.z_lens, rng=rng, chromatic=chromatic)
        source = self._renderer.render_physical_at_redshift(
            source_view, params.z_source, rng=rng, chromatic=chromatic)
        if self._colors is None:
            return _ComponentLight(deflector), _ComponentLight(source)
        color_rng = derived_stream(rng, _COLOR_SEED_TAG)
        return (self._colored(deflector, "quenched", self._colors, color_rng),
                self._colored(source, "star_forming", self._colors, color_rng))

    def _colored(self, stamp: RenderedTNG, sfr_class: str, colors: ConditionalColorSFRSampler,
                 rng: np.random.Generator) -> _ComponentLight:
        """``stamp`` with colors drawn for its VIS magnitude and its class. The VIS light stays."""
        vis_mag = float(electrons_to_ab_mag(stamp.flux_e("VIS"), EUCLID["VIS"]))
        if not math.isfinite(vis_mag):
            raise UnusableStampError("lens component has no measurable VIS flux")
        draw = colors.sample_class_conditioned(vis_mag, sfr_class, rng)
        try:
            colored = self._renderer.apply_empirical_colors(
                stamp,
                target_ratios=draw.ratios,
                color_pooling=draw.pooling,
                neighborhood_rows=draw.neighborhood_rows,
                calibration_fingerprint=colors.calibration_fingerprint,
            )
        except ValueError as exc:
            raise UnusableStampError(str(exc)) from exc
        return _ComponentLight(colored, sfr_class, draw)
