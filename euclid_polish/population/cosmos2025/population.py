"""The compact population prior of COSMOS2025: its galaxies, number counts and summary."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.population.cosmos2025.columns import CosmosColumns
from euclid_polish.population.cosmos2025.light_profiles import (
    bulge_fraction,
    is_valid_magnitude,
    physical_radius_kpc,
    relative_flux,
)
from euclid_polish.population.cosmos2025.selections import has_viable_fit, select_galaxies
from euclid_polish.sky.generation.cosmos2025 import circularized_effective_radius_arcsec

MAG_BINS = np.arange(18.0, 31.0001, 0.25)
_PERCENTILES = {"p05": 5, "p16": 16, "p50": 50, "p84": 84, "p95": 95}
#: Name in the summary, column and selection of every summarized distribution.
_SUMMARIZED = (
    ("population_mag_hst_f814w", "mag_hst_f814w", "population"),
    ("population_z_phot", "z_phot", "population"),
    ("population_logmass_lephare", "logmass_lephare", "population"),
    ("generator_re_arcsec", "re_combined_arcsec", "generator_ready"),
    ("generator_re_kpc", "re_combined_kpc", "generator_ready"),
    ("generator_bulge_to_total_hst_f814w", "bulge_to_total_hst_f814w", "generator_ready"),
    ("generator_mean_surface_brightness_hst_f814w", "mean_surface_brightness_hst_f814w",
     "generator_ready"),
)


@dataclass(frozen=True)
class CosmosPopulation:
    """The population of the master catalog.

    Attributes
    ----------
    galaxies
        One value per galaxy of the population, under the names of the prior.
    selections
        Masks over those galaxies, under the names of the selections.
    object_type_counts
        Number of rows of the master catalog per LePHARE object type.
    """

    galaxies: dict[str, np.ndarray]
    selections: dict[str, np.ndarray]
    object_type_counts: dict[str, int]

    @classmethod
    def from_columns(cls, columns: CosmosColumns) -> CosmosPopulation:
        """Select the galaxies of the catalog and derive their sizes and surface brightnesses."""
        viable = has_viable_fit(columns.values)
        selections = select_galaxies(columns.values, viable)
        galaxies = {
            **columns.values, **_derived(columns.values, viable),
            "count_clean": selections.clean,
            "count_isolated": selections.isolated,
            "generator_ready": selections.generator_ready,
        }
        types, counts = np.unique(columns.values["object_type"], return_counts=True)
        return cls(
            galaxies={name: values[selections.population] for name, values in galaxies.items()},
            selections={
                name: mask[selections.population] for name, mask in selections.by_name().items()},
            object_type_counts={
                str(int(kind)): int(count) for kind, count in zip(types, counts, strict=True)},
        )

    def counts(self) -> dict[str, int]:
        """Number of galaxies in every selection."""
        return {name: int(mask.sum()) for name, mask in self.selections.items()}

    def percentiles(self) -> dict[str, dict[str, float | None]]:
        """Robust range of the main properties, ``None`` for a property without a finite value."""
        return {
            name: _percentiles(self.galaxies[column][self.selections[selection]])
            for name, column, selection in _SUMMARIZED
        }


def _derived(columns: dict[str, np.ndarray], viable: np.ndarray) -> dict[str, np.ndarray]:
    """Bulge fraction, and size and surface brightness of both components together."""
    bulge, disk = columns["mag_bulge_hst_f814w"], columns["mag_disk_hst_f814w"]
    radius = np.full(viable.shape, np.nan, dtype=np.float32)
    if np.any(viable):
        radius[viable] = circularized_effective_radius_arcsec(
            columns["bulge_re_arcsec"][viable], columns["bulge_axis_ratio"][viable],
            relative_flux(bulge[viable]),
            columns["disk_re_arcsec"][viable], columns["disk_axis_ratio"][viable],
            relative_flux(disk[viable]),
        ).astype(np.float32)
    total = columns["mag_bd_hst_f814w"]
    surface_brightness = np.full(viable.shape, np.nan, dtype=np.float32)
    measured = is_valid_magnitude(total) & (radius > 0.0)
    surface_brightness[measured] = (
        total[measured] + 2.5 * np.log10(2.0 * np.pi * radius[measured] ** 2)
    ).astype(np.float32)
    return {
        "bulge_to_total_hst_f814w": bulge_fraction(bulge, disk),
        "re_combined_arcsec": radius,
        "re_combined_kpc": physical_radius_kpc(radius, columns["z_phot"]),
        "mean_surface_brightness_hst_f814w": surface_brightness,
    }


def _percentiles(values: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return dict.fromkeys(_PERCENTILES)
    found = np.percentile(values, tuple(_PERCENTILES.values()))
    return {name: float(value) for name, value in zip(_PERCENTILES, found, strict=True)}


def number_counts(
    magnitudes: np.ndarray, selections: dict[str, np.ndarray], area_arcmin2: float,
) -> list[dict[str, float | int]]:
    """Raw differential and cumulative counts per selection, one row per bin of :data:`MAG_BINS`.

    Parameters
    ----------
    magnitudes : ndarray
        F814W magnitudes.
    selections : dict
        Masks over them.
    area_arcmin2 : float
        Area of the survey.
    """
    width = np.diff(MAG_BINS)
    rows: list[dict[str, float | int]] = [
        {"mag_lo": float(low), "mag_hi": float(high), "mag_center": float(0.5 * (low + high))}
        for low, high in zip(MAG_BINS[:-1], MAG_BINS[1:], strict=True)
    ]
    for name, mask in selections.items():
        counts = np.histogram(magnitudes[mask], bins=MAG_BINS)[0]
        cumulative = np.cumsum(counts)
        for index, row in enumerate(rows):
            count = int(counts[index])
            row[f"{name}_count"] = count
            row[f"{name}_density_per_mag_arcmin2"] = float(count / area_arcmin2 / width[index])
            row[f"{name}_poisson_error_per_mag_arcmin2"] = float(
                math.sqrt(count) / area_arcmin2 / width[index])
            row[f"{name}_cumulative_arcmin2"] = float(cumulative[index] / area_arcmin2)
    return rows


def clean_count_peak(rows: list[dict[str, float | int]]) -> float:
    """Magnitude where the raw counts of the clean galaxies are highest."""
    return float(max(rows, key=lambda row: row["clean_density_per_mag_arcmin2"])["mag_center"])


def summarize_population(
    population: CosmosPopulation, rows: list[dict[str, float | int]], area_arcmin2: float,
) -> dict[str, Any]:
    """Counts and percentiles of the summary file.

    Parameters
    ----------
    population : CosmosPopulation
    rows : list of dict
        The result of :func:`number_counts`.
    area_arcmin2 : float
        Area of the survey.
    """
    counts = population.counts()
    return {
        "counts": {
            "all_rows": sum(population.object_type_counts.values()),
            "object_type_raw": population.object_type_counts,
            **counts,
            "clean_density_arcmin2_all_valid_vis": counts["clean"] / area_arcmin2,
            "raw_clean_differential_peak_mag": clean_count_peak(rows),
        },
        "percentiles": population.percentiles(),
    }
