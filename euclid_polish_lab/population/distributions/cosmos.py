"""Brightness and size of the COSMOS2025 galaxies, for comparison with Euclid."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish_lab.population.distributions.curves import (
    LOG_RADIUS_EDGES,
    MAG_EDGES,
    SourceCurves,
    brightness_curve,
    density_curve,
    radius_curve,
)
from euclid_polish_lab.population.joint_galaxy.catalogs import read_cosmos_population
from euclid_polish_lab.population.joint_galaxy.grids import (
    COSMOS_AREA_ARCMIN2,
    COSMOS_FIT_MAG_MIN,
    COSMOS_FIT_Z_MAX,
    COSMOS_FIT_Z_MIN,
)

#: (curve, array of the prior, label, estimator, shown at first)
_TOTAL_MAGNITUDES = (
    ("cosmos_f814w_model", "mag_hst_f814w",
     "F814W · profile total", "SE++ profile-model total", True),
    ("cosmos_f814w_auto", "mag_auto_hst_f814w",
     "F814W · AUTO", "Kron-like AUTO with aperture and PSF correction", False),
    ("cosmos_f814w_bd_total", "mag_bd_hst_f814w",
     "F814W · B+D total", "SE++ bulge+disk-model total", True),
    ("cosmos_f814w_bulge", "mag_bulge_hst_f814w",
     "F814W · bulge", "SE++ bulge-component model", False),
    ("cosmos_f814w_disk", "mag_disk_hst_f814w",
     "F814W · disk", "SE++ disk-component model", False),
)
#: (family, array of the prior, estimator, aperture diameters in arcsec)
_APERTURES = (
    ("homogenized", "mag_aper_hst_f814w", "PSF-homogenized circular aperture", (0.2, 0.3, 0.5, 0.75, 1.0)),
    ("native", "mag_native_aper_hst_f814w", "native-PSF circular aperture", (0.1, 0.25, 0.5, 1.0, 1.5)),
)


def read_cosmos() -> SourceCurves:
    """Curves of the galaxies in the COSMOS2025 prior."""
    path = Path(Config.COSMOS_POPULATION_PRIOR_PATH)
    if not path.is_file():
        return SourceCurves.unavailable("COSMOS2025 population prior is missing.")
    cosmos = read_cosmos_population(path)
    radius = np.asarray(cosmos["radius_arcsec"], dtype=np.float64)
    with np.load(path, allow_pickle=False) as prior:
        brightness, missing = _brightness(prior)
    return SourceCurves(
        summary={
            "available": True,
            "rows": len(cosmos["magnitude"]),
            "area_arcmin2": COSMOS_AREA_ARCMIN2,
            "measured_size_rows": int(np.sum(cosmos["has_radius"])),
            "detail": "COSMOS2025 diagnostic only; excluded from all fitting",
        },
        densities={
            "magnitude": _density(
                cosmos["magnitude"], MAG_EDGES, "HST F814W single-Sérsic total AB magnitude"),
            "radius": _density(
                np.log10(radius[cosmos["has_radius"]]), LOG_RADIUS_EDGES, "combined half-light radius"),
        },
        brightness=brightness,
        radii={"cosmos_re": radius_curve(
            radius,
            COSMOS_AREA_ARCMIN2,
            label="COSMOS · combined Rₑ",
            source="cosmos",
            radius_type="half_light",
            definition="COSMOS2025 combined circularized bulge+disk half-light radius",
        )},
        missing_brightness=missing,
    )


def _density(values: np.ndarray, edges: np.ndarray, definition: str) -> dict[str, Any]:
    counts, _ = np.histogram(values[np.isfinite(values)], edges)
    return density_curve(edges, counts, COSMOS_AREA_ARCMIN2, definition)


def _brightness(prior: Mapping[str, np.ndarray]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The counts of every F814W magnitude in the prior, and what is missing from it."""
    population = _population(prior)
    curves, missing = {}, []
    for key, array, label, estimator, default_on in _TOTAL_MAGNITUDES:
        if array in prior:
            curves[key] = _magnitude_curve(
                prior[array][population], label=label, estimator=estimator, default_on=default_on)
    for family, array, estimator, diameters in _APERTURES:
        if array not in prior:
            missing.append(
                f"COSMOS {family}-PSF F814W aperture vectors are absent from the compact prior; "
                "rerun the COSMOS2025 extraction against the master FITS")
            continue
        apertures = _aperture_columns(prior[array], len(diameters))
        if apertures is None or apertures.shape[0] != population.size:
            continue
        for index, diameter in enumerate(diameters):
            curves[f"cosmos_f814w_{family}_aper_{index + 1}"] = _magnitude_curve(
                apertures[population, index], label=f"F814W · {diameter:g}″ diameter", estimator=estimator)
    return curves, missing


def _population(prior: Mapping[str, np.ndarray]) -> np.ndarray:
    """Which rows of the prior are galaxies with a magnitude and a redshift in the range of the fit."""
    magnitude = np.asarray(prior["mag_hst_f814w"], dtype=np.float64)
    redshift = np.asarray(prior["z_phot"], dtype=np.float64)
    return (
        np.isfinite(magnitude)
        & np.isfinite(redshift)
        & (magnitude >= COSMOS_FIT_MAG_MIN)
        & (magnitude < MAG_EDGES[-1])
        & (redshift >= COSMOS_FIT_Z_MIN)
        & (redshift < COSMOS_FIT_Z_MAX)
    )


def _magnitude_curve(
    magnitude: np.ndarray, *, label: str, estimator: str, default_on: bool = False,
) -> dict[str, Any]:
    values = np.asarray(magnitude, dtype=np.float64)
    return brightness_curve(
        # The catalog marks missing magnitudes with numbers such as 99 and -99.
        np.where((values > 5.0) & (values < 50.0), values, np.nan),
        COSMOS_AREA_ARCMIN2,
        label=label,
        survey="cosmos",
        band="HST/ACS F814W",
        estimator=estimator,
        selection=(
            "COSMOS2025 population galaxies: LePHARE TYPE = 0, FLAG_STAR = 0, "
            f"{COSMOS_FIT_Z_MIN:g} <= z < {COSMOS_FIT_Z_MAX:g}; finite native magnitude"
        ),
        default_on=default_on,
    )


def _aperture_columns(values: np.ndarray, count: int) -> np.ndarray | None:
    """A FITS vector column as (row, aperture); older priors hold it as (aperture, row)."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        return None
    if array.shape[1] == count:
        return array
    return array.T if array.shape[0] == count else None
