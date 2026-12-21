"""What both surveys show beside the fitted model, as the numbers of the figures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish_lab.population.joint_galaxy.grids import (
    COSMOS_AREA_ARCMIN2,
    COSMOS_FIT_MAG_MAX,
    COSMOS_FIT_MAG_MIN,
    EUCLID_CENSORED_LOG_RE_EDGES,
    EUCLID_MAG_EDGES,
    EUCLID_UNRESOLVED_RADIUS_ARCSEC,
    LF_MAG_EDGES,
    LF_Z_EDGES,
)
from euclid_polish_lab.population.joint_galaxy.results import EuclidResponseFit
from euclid_polish_lab.population.joint_galaxy.survey_fit import SurveyFit

#: True VIS magnitudes in which the draw is compared with the measured galaxies.
DRAW_COMPARISON_MAG = (20.0, 28.0)
_MEDIAN_RADIUS_MAG_EDGES = np.arange(20.0, 27.5001, 0.5)
_SURFACE_BRIGHTNESS_EDGES = np.arange(16.0, 32.0001, 0.4)
_COSMOS_LOG_RE_EDGES = np.arange(-2.4, 0.81, 0.12)
#: Radii whose completeness curves are shown.
_COMPLETENESS_RADII_ARCSEC = (0.10, 0.20, 0.50)


def fit_diagnostics(
    fit: SurveyFit, cosmos: dict[str, np.ndarray], euclid: dict[str, Any],
) -> dict[str, Any]:
    """Every compared distribution of the two surveys and of the model.

    Parameters
    ----------
    fit : SurveyFit
    cosmos, euclid : dict
        The samples that it was fitted to.
    """
    sizes = _SizeSamples.of(fit, cosmos, euclid)
    return {
        "magnitude_counts": _magnitude_counts(fit),
        "redshift": _series(
            _centers(LF_Z_EDGES),
            np.sum(fit.cosmos_observed, axis=1) / (COSMOS_AREA_ARCMIN2 * np.diff(LF_Z_EDGES)),
            np.sum(fit.cosmos_predicted, axis=1) / (COSMOS_AREA_ARCMIN2 * np.diff(LF_Z_EDGES)),
            "objects / arcmin2 / dz", "photometric redshift",
        ),
        "tng_draw": _draw_distributions(fit.draw),
        "angular_radius": {
            "cosmos": _cosmos_radius_series(fit, sizes.cosmos),
            "euclid": _euclid_radius_series(fit),
        },
        "median_radius_by_magnitude": _median_radii(sizes),
        "surface_brightness": _surface_brightness(sizes, fit.euclid_area_arcmin2),
        "completeness": _completeness_curves(fit.response),
        "joint_planes": _joint_planes(fit),
        "predicted_euclid_redshift": {
            "x": np.asarray(fit.cube["z"]).tolist(),
            "note": (
                "Model projection only: the cached Euclid catalogue has no "
                "PHZ redshift column."
            ),
        },
    }


def _centers(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def _series(
    x: np.ndarray, observed: np.ndarray, model: np.ndarray, unit: str, label: str,
) -> dict[str, Any]:
    return {"x": x.tolist(), "observed": observed.tolist(), "model": model.tolist(),
            "unit": unit, "label": label}


def _only_where(values: list[float], shown: np.ndarray) -> list[float | None]:
    """The values with ``None`` where they have no meaning."""
    return [value if keep else None for value, keep in zip(values, shown, strict=True)]


def _magnitude_counts(fit: SurveyFit) -> dict[str, Any]:
    cosmos_cells = COSMOS_AREA_ARCMIN2 * np.diff(LF_MAG_EDGES)
    unit = "objects / arcmin2 / mag"
    return {
        "cosmos": _series(
            _centers(LF_MAG_EDGES),
            np.sum(fit.cosmos_observed, axis=0) / cosmos_cells,
            np.sum(fit.cosmos_predicted, axis=0) / cosmos_cells,
            unit, "HST F814W AB magnitude",
        ),
        "euclid": _series(
            _centers(EUCLID_MAG_EDGES),
            np.sum(fit.euclid_observed, axis=1) / (fit.euclid_area_arcmin2 * np.diff(EUCLID_MAG_EDGES)),
            np.sum(fit.euclid_predicted_density, axis=1) / np.diff(EUCLID_MAG_EDGES),
            unit, "Euclid VIS AB magnitude",
        ),
    }


def _draw_distributions(draw: dict[str, np.ndarray]) -> dict[str, Any]:
    """The drawn population, whole and in the magnitudes where Euclid measures."""
    bright, faint = DRAW_COMPARISON_MAG
    magnitude = np.asarray(draw["vis_magnitude"])
    compared = (magnitude >= bright) & (magnitude < faint)
    density = np.asarray(draw["density"])
    window = np.zeros_like(density)
    window[:, compared, :] = density[:, compared, :]
    comparison = _draw_marginals(draw, window)
    comparison["magnitude"]["density"] = _only_where(comparison["magnitude"]["density"], compared)
    return {
        "full": _draw_marginals(draw, density),
        "comparison_window": {
            **comparison, "vis_magnitude_min": bright, "vis_magnitude_max": faint},
        "definition": (
            "latent Schechter x lognormal population, scaled to the "
            "Euclid field normalization and transformed from F814W to "
            "true VIS using intrinsic scatter only; no MER broadening, "
            "measurement error, completeness, or radius censoring"
        ),
    }


def _draw_marginals(draw: dict[str, np.ndarray], density: np.ndarray) -> dict[str, Any]:
    return {
        "redshift": {
            "x": np.asarray(draw["z"]).tolist(),
            "density": (np.sum(density, axis=(1, 2)) / np.diff(np.asarray(draw["z_edges"]))).tolist(),
            "unit": "objects / arcmin2 / dz",
        },
        "magnitude": {
            "x": np.asarray(draw["vis_magnitude"]).tolist(),
            "density": (
                np.sum(density, axis=(0, 2)) / np.diff(np.asarray(draw["vis_magnitude_edges"]))
            ).tolist(),
            "unit": "objects / arcmin2 / mag",
            "label": "true pre-noise Euclid VIS AB magnitude",
        },
        "angular_radius": {
            "x": np.asarray(draw["log_radius"]).tolist(),
            "density": (
                np.sum(density, axis=(0, 1)) / np.diff(np.asarray(draw["log_radius_edges"]))
            ).tolist(),
            "unit": "objects / arcmin2 / dex",
            "label": "true circularized Re / arcsec",
        },
        "surface_density_arcmin2": float(np.sum(density)),
    }


@dataclass(frozen=True)
class _Sizes:
    """Magnitudes and angular radii of galaxies, or of the cells of a model plane, and their weights."""

    magnitude: np.ndarray
    radius_arcsec: np.ndarray
    weight: np.ndarray

    @classmethod
    def of_plane(cls, magnitude: np.ndarray, radius_arcsec: np.ndarray, density: np.ndarray) -> _Sizes:
        magnitudes, radii = np.meshgrid(magnitude, radius_arcsec, indexing="ij")
        return cls(magnitudes.ravel(), radii.ravel(), density.ravel())

    def median_radii(self, magnitude_edges: np.ndarray) -> list[float | None]:
        """Weighted median radius per magnitude bin, ``None`` for a bin without weight."""
        medians: list[float | None] = []
        for lower, upper in zip(magnitude_edges[:-1], magnitude_edges[1:], strict=True):
            selected = (self.magnitude >= lower) & (self.magnitude < upper)
            medians.append(_weighted_median(self.radius_arcsec[selected], self.weight[selected]))
        return medians

    def surface_brightness_density(self, edges: np.ndarray, area_arcmin2: float = 1.0) -> np.ndarray:
        """Weight per magnitude of mean surface brightness within the radius, and per area."""
        brightness = self.magnitude + 2.5 * np.log10(2.0 * np.pi * self.radius_arcsec**2)
        counts, _ = np.histogram(brightness, bins=edges, weights=self.weight)
        return counts.astype(np.float64) / (np.diff(edges) * area_arcmin2)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        return None
    order = np.argsort(values[valid])
    value, weight = values[valid][order], weights[valid][order]
    cumulative = np.cumsum(weight) - 0.5 * weight
    cumulative /= np.sum(weight)
    median = float(np.interp(0.5, cumulative, value))
    return median if np.isfinite(median) else None


@dataclass(frozen=True)
class _SizeSamples:
    """Measured and modeled sizes: COSMOS as they are, Euclid above its resolution limit."""

    cosmos: _Sizes
    latent: _Sizes
    euclid: _Sizes
    observed_model: _Sizes

    @classmethod
    def of(
        cls, fit: SurveyFit, cosmos: dict[str, np.ndarray], euclid: dict[str, Any],
    ) -> _SizeSamples:
        measured = np.asarray(cosmos["has_radius"], dtype=bool)
        cosmos_radius = np.asarray(cosmos["radius_arcsec"])[measured]
        euclid_radius = np.asarray(euclid["radius_arcsec"])
        resolved = euclid_radius >= EUCLID_UNRESOLVED_RADIUS_ARCSEC
        return cls(
            cosmos=_Sizes(
                np.asarray(cosmos["magnitude"])[measured], cosmos_radius, np.ones(len(cosmos_radius))),
            latent=_Sizes.of_plane(
                np.asarray(fit.cube["magnitude"]), np.power(10.0, np.asarray(fit.cube["log_radius"])),
                np.sum(np.asarray(fit.cube["density"]), axis=0)),
            euclid=_Sizes(
                np.asarray(euclid["magnitude"])[resolved], euclid_radius[resolved],
                np.asarray(euclid["weight"])[resolved]),
            observed_model=_Sizes.of_plane(
                _centers(EUCLID_MAG_EDGES), np.power(10.0, _centers(EUCLID_CENSORED_LOG_RE_EDGES)),
                fit.euclid_predicted_density),
        )


def _cosmos_radius_series(fit: SurveyFit, measured: _Sizes) -> dict[str, Any]:
    counts, _ = np.histogram(np.log10(measured.radius_arcsec), bins=_COSMOS_LOG_RE_EDGES)
    magnitude = np.asarray(fit.cube["magnitude"])
    fitted = (magnitude >= COSMOS_FIT_MAG_MIN) & (magnitude < COSMOS_FIT_MAG_MAX)
    model = np.sum(
        np.asarray(fit.cube["density"])[:, fitted, :], axis=(0, 1),
    ) / np.diff(np.asarray(fit.cube["log_radius_edges"]))
    x = _centers(_COSMOS_LOG_RE_EDGES)
    return _series(
        x, counts.astype(np.float64) / (np.diff(_COSMOS_LOG_RE_EDGES) * COSMOS_AREA_ARCMIN2),
        np.interp(x, np.asarray(fit.cube["log_radius"]), model),
        "objects / arcmin2 / dex", "log10 circularized Re / arcsec",
    )


def _euclid_radius_series(fit: SurveyFit) -> dict[str, Any]:
    """Densities above the resolution limit, and one density for all galaxies below it."""
    edges = EUCLID_CENSORED_LOG_RE_EDGES
    limit = math.log10(EUCLID_UNRESOLVED_RADIUS_ARCSEC)
    unresolved = edges[1:] <= limit + 1e-10
    series = _series(
        _centers(edges),
        np.sum(fit.euclid_observed, axis=0) / (fit.euclid_area_arcmin2 * np.diff(edges)),
        np.sum(fit.euclid_predicted_density, axis=0) / np.diff(edges),
        "objects / arcmin2 / dex", "log10 MER size proxy / arcsec",
    )
    for name in ("observed", "model"):
        series[name] = _only_where(series[name], ~unresolved)
    width = limit - edges[0]
    series["censored"] = {
        "upper_radius_arcsec": EUCLID_UNRESOLVED_RADIUS_ARCSEC,
        "observed_density": (
            float(np.sum(fit.euclid_observed[:, unresolved])) / fit.euclid_area_arcmin2 / width
        ),
        "model_density": float(np.sum(fit.euclid_predicted_density[:, unresolved])) / width,
        "interpretation": (
            "aggregate probability mass with MER radius below the resolution "
            "threshold; exact proxy radii do not enter the likelihood"
        ),
    }
    return series


def _median_radii(sizes: _SizeSamples) -> dict[str, Any]:
    edges = _MEDIAN_RADIUS_MAG_EDGES
    return {
        "x": _centers(edges).tolist(),
        "cosmos_observed": sizes.cosmos.median_radii(edges),
        "cosmos_model": sizes.latent.median_radii(edges),
        "euclid_observed": sizes.euclid.median_radii(edges),
        "euclid_model": sizes.observed_model.median_radii(edges),
        "unit": "arcsec",
    }


def _surface_brightness(sizes: _SizeSamples, euclid_area_arcmin2: float) -> dict[str, Any]:
    """COSMOS and the latent model as shapes of unit area, Euclid and its model as densities."""
    edges = _SURFACE_BRIGHTNESS_EDGES
    width = np.diff(edges)

    def shape(sample: _Sizes) -> list[float]:
        density = sample.surface_brightness_density(edges)
        return (density / max(np.sum(density * width), 1e-12)).tolist()

    return {
        "x": _centers(edges).tolist(),
        "cosmos_observed": shape(sizes.cosmos),
        "cosmos_model": shape(sizes.latent),
        "euclid_observed": sizes.euclid.surface_brightness_density(edges, euclid_area_arcmin2).tolist(),
        "euclid_model": sizes.observed_model.surface_brightness_density(edges).tolist(),
        "unit": "mag / arcsec2",
    }


def _completeness_curves(response: EuclidResponseFit) -> dict[str, Any]:
    magnitude = np.linspace(20.0, 28.0, 161)
    curves: dict[str, list[float]] = {}
    for radius in _COMPLETENESS_RADII_ARCSEC:
        brightness = magnitude + 2.5 * math.log10(2.0 * math.pi * radius**2)
        logit = (
            (response.completeness_m50 - magnitude) / response.completeness_width_mag
            - response.surface_brightness_penalty * (brightness - 24.0)
        )
        curves[f"{radius:.2f}"] = (1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0)))).tolist()
    return {"magnitude": magnitude.tolist(), "by_radius_arcsec": curves}


def _joint_planes(fit: SurveyFit) -> dict[str, Any]:
    return {
        "cosmos_observed": (fit.cosmos_observed / COSMOS_AREA_ARCMIN2).tolist(),
        "cosmos_model": (fit.cosmos_predicted / COSMOS_AREA_ARCMIN2).tolist(),
        "cosmos_z_edges": LF_Z_EDGES.tolist(),
        "cosmos_magnitude_edges": LF_MAG_EDGES.tolist(),
        "euclid_observed": (fit.euclid_observed / fit.euclid_area_arcmin2).tolist(),
        "euclid_model": fit.euclid_predicted_density.tolist(),
        "euclid_magnitude_edges": EUCLID_MAG_EDGES.tolist(),
        "euclid_log_radius_edges": EUCLID_CENSORED_LOG_RE_EDGES.tolist(),
        "euclid_unresolved_radius_arcsec": EUCLID_UNRESOLVED_RADIUS_ARCSEC,
    }
