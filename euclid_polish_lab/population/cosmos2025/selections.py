"""Which galaxies of COSMOS2025 count, and which can also serve as models of galaxy shapes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from euclid_polish_lab.population.cosmos2025.columns import PRIOR_FILTERS
from euclid_polish_lab.population.cosmos2025.light_profiles import is_valid_magnitude

SELECTION_DEFINITIONS = {
    "population": (
        "LePHARE type == 0, flag_star == 0, 0 < zfinal < 15, "
        "and 5 < mag_model_hst-f814w < 50; blends retained"
    ),
    "clean": "population and warn_flag == 0; blends retained",
    "isolated": "clean and flag_blend == 0",
    "generator_ready": (
        "isolated plus viable B+D geometry, finite nonnegative B+D "
        "chi-square diagnostic, and finite bulge+disk photometry in "
        "F814W and UltraVISTA Y/J/H; no fixed chi-square ceiling"
    ),
}


@dataclass(frozen=True)
class Selections:
    """One mask per selection of :data:`SELECTION_DEFINITIONS`, each within the one before."""

    population: np.ndarray
    clean: np.ndarray
    isolated: np.ndarray
    generator_ready: np.ndarray

    def by_name(self) -> dict[str, np.ndarray]:
        """The masks under the names of the files."""
        return {name: getattr(self, name) for name in SELECTION_DEFINITIONS}


def select_galaxies(columns: dict[str, np.ndarray], viable_fit: np.ndarray) -> Selections:
    """Apply the selections to every row of the catalog.

    Parameters
    ----------
    columns : dict
        The values of :func:`read_cosmos_columns`.
    viable_fit : ndarray
        The result of :func:`has_viable_fit`.
    """
    redshift = columns["z_phot"]
    population = (
        (columns["object_type"] == 0) & (columns["flag_star"] == 0)
        & np.isfinite(redshift) & (redshift > 0.0) & (redshift < 15.0)
        & is_valid_magnitude(columns["mag_hst_f814w"])
    )
    clean = population & (columns["warn_flag"] == 0)
    isolated = clean & (columns["flag_blend"] == 0)
    return Selections(population, clean, isolated, isolated & viable_fit)


def has_viable_fit(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Whether the bulge and disk fit of a row has a real geometry and light in every filter."""
    viable = np.isfinite(columns["position_angle_deg"]) & np.isfinite(columns["bd_chi2"])
    viable &= columns["bd_chi2"] >= 0.0
    for component in ("bulge", "disk"):
        radius, axis_ratio = columns[f"{component}_re_arcsec"], columns[f"{component}_axis_ratio"]
        viable &= np.isfinite(radius) & (radius > 0.0)
        viable &= np.isfinite(axis_ratio) & (axis_ratio > 0.0) & (axis_ratio <= 1.0)
    for name in PRIOR_FILTERS:
        for part in ("bulge", "disk", "bd"):
            viable &= is_valid_magnitude(columns[f"mag_{part}_{name}"])
    return viable
