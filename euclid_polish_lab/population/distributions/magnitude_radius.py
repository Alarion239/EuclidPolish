"""Maps of magnitude and size for the survey, the synthetic fields and the fitted population."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from euclid_polish.sky.generation.priors.euclid_galaxy_prior import ConditionalRadiusLaw, joint_density_grid
from euclid_polish.sky.generation.priors.magnitude_law import ContinuousBrightBridgeFaintCappedMagnitudeLaw
from euclid_polish_lab.population.calibration.galaxy_candidate import joint_galaxy_candidate
from euclid_polish_lab.population.distributions.contours import mass_fraction_contours
from euclid_polish_lab.population.survey.galaxy_sizes import read_q1_galaxy_radius_statistics

_CONTOUR_MASS_FRACTIONS = (0.999, 0.995, 0.99, 0.95, 0.80, 0.50, 0.10)


@dataclass(frozen=True)
class GalaxySample:
    """VIS 2FWHM magnitudes and requested radii of single galaxies, with the area they were counted on."""

    magnitude: np.ndarray
    radius_arcsec: np.ndarray
    area_arcmin2: float
    label: str
    detail: str


@dataclass(frozen=True)
class MagnitudeRadiusGrid:
    """The bins of the survey brackets, which every map uses."""

    magnitude_edges: np.ndarray
    log_radius_edges: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.magnitude_edges.size - 1, self.log_radius_edges.size - 1

    def _density(self, mass: np.ndarray) -> np.ndarray:
        cell = np.diff(self.magnitude_edges)[:, None] * np.diff(self.log_radius_edges)[None, :]
        return np.divide(mass, cell, out=np.zeros_like(mass), where=cell > 0.0)

    def map(
        self,
        cell_mass_arcmin2: np.ndarray,
        *,
        key: str,
        label: str,
        detail: str,
        color: str,
        rows: int | None = None,
        contour_smoothing_sigma_bins: float = 0.0,
    ) -> dict[str, Any]:
        """Density and contours of one population, from its galaxies per square arcminute in every cell.

        ``contour_smoothing_sigma_bins`` smooths only the contours, for a sample with few galaxies.

        Raises
        ------
        ValueError
            When the numbers do not fit the grid.
        """
        mass = np.asarray(cell_mass_arcmin2, dtype=np.float64)
        if mass.shape != self.shape or not np.all(np.isfinite(mass) & (mass >= 0.0)):
            raise ValueError(f"{key} joint magnitude-radius grid is malformed")
        contour_mass = mass
        if contour_smoothing_sigma_bins > 0.0:
            contour_mass = gaussian_filter(
                mass, sigma=float(contour_smoothing_sigma_bins), mode="constant", cval=0.0)
            smoothed_total = float(np.sum(contour_mass))
            if smoothed_total <= 0.0 or not np.isfinite(smoothed_total):
                raise ValueError(f"{key} smoothed contour grid is malformed")
            contour_mass *= float(np.sum(mass)) / smoothed_total
        magnitude_center, log_radius_center = (
            0.5 * (edges[:-1] + edges[1:]) for edges in (self.magnitude_edges, self.log_radius_edges))
        return {
            "key": key,
            "label": label,
            "detail": detail,
            "color": color,
            "density": self._density(mass).tolist(),
            "surface_density_arcmin2": float(np.sum(mass)),
            "rows": rows,
            "contour_smoothing_sigma_bins": contour_smoothing_sigma_bins,
            "contours": mass_fraction_contours(
                self._density(contour_mass), contour_mass, magnitude_center, log_radius_center,
                _CONTOUR_MASS_FRACTIONS),
        }


def magnitude_radius_maps(generated: GalaxySample | None) -> dict[str, Any]:
    """The maps of the survey, the synthetic fields and the fitted population on the grid of the survey.

    Parameters
    ----------
    generated : GalaxySample or None
        The galaxies of the synthetic fields, ``None`` when there are none.
    """
    try:
        survey = read_q1_galaxy_radius_statistics()
        grid = MagnitudeRadiusGrid(
            np.asarray(survey["magnitude_edges"], dtype=np.float64),
            np.log10(np.asarray(survey["radius_edges_arcsec"], dtype=np.float64)))
        area_arcmin2 = float(survey["footprint_area_arcmin2"])
        joint_bins = survey["joint_bins"]
    except (KeyError, TypeError, ValueError) as exc:
        return {"available": False, "detail": f"Q1 joint magnitude-radius aggregate unavailable: {exc}"}
    try:
        survey_mass = np.zeros(grid.shape, dtype=np.float64)
        for item in joint_bins:
            survey_mass[int(item["magnitude_bin"]), int(item["radius_bin"])] += (
                float(item["expected_radii"]) / area_arcmin2)
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        return {
            "available": False,
            "detail": f"Q1 joint magnitude-radius aggregate is malformed: {exc}",
        }
    maps = [grid.map(
        survey_mass,
        key="q1",
        label="Q1 MER + PHZ",
        detail=(
            "Aggregate PHZ-weighted VIS 2FWHM magnitude × clean "
            "circularized VIS Sérsic Rₑ brackets"
        ),
        color="#737373",
    )]
    others = (None if generated is None else _generated_map(grid, generated), _model_map(grid))
    maps.extend(item for item in others if item is not None)
    peak = max(float(np.max(item["density"])) for item in maps)
    return {
        "available": len(maps) >= 2,
        "magnitude_edges": grid.magnitude_edges.tolist(),
        "log_radius_edges": grid.log_radius_edges.tolist(),
        "density_unit": "objects arcmin⁻² mag⁻¹ dex⁻¹",
        "contour_mass_fractions": list(_CONTOUR_MASS_FRACTIONS),
        "shared_density_max": peak if peak > 0.0 else 1.0,
        "maps": maps,
        "detail": (
            "All maps use the Q1 bin grid; contours enclose 10%, 50%, 80%, "
            "95%, 99%, 99.5%, and 99.9% of each map's own surface-density "
            "mass."
        ),
    }


def _generated_map(grid: MagnitudeRadiusGrid, sample: GalaxySample) -> dict[str, Any] | None:
    valid = (
        np.isfinite(sample.magnitude) & np.isfinite(sample.radius_arcsec) & (sample.radius_arcsec > 0.0))
    if not np.any(valid):
        return None
    counts, _, _ = np.histogram2d(
        sample.magnitude[valid], np.log10(sample.radius_arcsec[valid]),
        bins=(grid.magnitude_edges, grid.log_radius_edges))
    return grid.map(
        counts / sample.area_arcmin2,
        key="synthetic",
        label=sample.label,
        detail=(
            f"{sample.detail}; contours use one-bin smoothing to resolve the sparse "
            "empirical outskirts"
        ),
        color="#0072b2",
        rows=int(np.count_nonzero(valid)),
        contour_smoothing_sigma_bins=1.0,
    )


def _model_map(grid: MagnitudeRadiusGrid) -> dict[str, Any] | None:
    """The map of the fitted population, ``None`` without a fit that can be drawn."""
    candidate = joint_galaxy_candidate()
    if not candidate:
        return None
    try:
        mass = joint_density_grid(
            ContinuousBrightBridgeFaintCappedMagnitudeLaw.from_payload(candidate["magnitude_law"]),
            ConditionalRadiusLaw.from_payload(candidate["radius_law"]),
            magnitude_edges=grid.magnitude_edges,
            log_radius_edges=grid.log_radius_edges,
        )["density"]
        return grid.map(
            mass,
            key="model",
            label="Active generation law",
            detail=(
                "Analytical VIS 2FWHM count law × conditional "
                "circularized Sérsic Rₑ probability"
            ),
            color="#d55e00",
        )
    except (KeyError, TypeError, ValueError):
        # A fit of an older version lacks what the map needs; the other maps are still useful.
        return None
