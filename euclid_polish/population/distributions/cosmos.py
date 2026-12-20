"""Brightness and size of the COSMOS2025 galaxies, for comparison with Euclid."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.population.distributions.curves import (
    LOG_RADIUS_EDGES,
    MAG_EDGES,
    brightness_curve,
    density_curve,
    radius_curve,
)
from euclid_polish.population.joint_galaxy.catalogs import read_cosmos_population
from euclid_polish.population.joint_galaxy.grids import (
    COSMOS_AREA_ARCMIN2,
    COSMOS_FIT_MAG_MIN,
    COSMOS_FIT_Z_MAX,
    COSMOS_FIT_Z_MIN,
)

COSMOS_APERTURE_DIAMETERS_ARCSEC = {
    "native": (0.1, 0.25, 0.5, 1.0, 1.5),
    "homogenized": (0.2, 0.3, 0.5, 0.75, 1.0),
}


def _valid_ab_magnitude(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(
        np.isfinite(values) & (values > 5.0) & (values < 50.0),
        values,
        np.nan,
    )


def _aperture_columns(values: np.ndarray, count: int) -> np.ndarray | None:
    """Normalize a FITS vector column saved in the compact NPZ to (row, aperture)."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        return None
    if array.shape[1] == count:
        return array
    if array.shape[0] == count:
        return array.T
    return None


def read_cosmos(parameters: dict[str, Any]) -> dict[str, Any]:
    path = Path(Config.COSMOS_POPULATION_PRIOR_PATH)
    if not path.is_file():
        return {"available": False, "detail": "COSMOS2025 population prior is missing."}
    cosmos = read_cosmos_population(path)
    definitions = {
        "magnitude": (
            cosmos["magnitude"], MAG_EDGES,
            "HST F814W single-Sérsic total AB magnitude",
        ),
        "radius": (
            np.log10(cosmos["radius_arcsec"][cosmos["has_radius"]]),
            LOG_RADIUS_EDGES,
            "combined half-light radius",
        ),
    }
    for key, (values, edges, definition) in definitions.items():
        finite = np.isfinite(values)
        parameters[key]["series"]["cosmos"] = density_curve(
            edges, np.histogram(values[finite], edges)[0], COSMOS_AREA_ARCMIN2, definition
        )
    cosmos_radius = np.asarray(cosmos["radius_arcsec"], dtype=np.float64)
    cosmos_radius_valid = np.isfinite(cosmos_radius) & (cosmos_radius > 0.0)
    parameters["radius"]["radius_series"]["cosmos_re"] = radius_curve(
        cosmos_radius[cosmos_radius_valid],
        COSMOS_AREA_ARCMIN2,
        label="COSMOS · combined Rₑ",
        source="cosmos",
        radius_type="half_light",
        definition="COSMOS2025 combined circularized bulge+disk half-light radius",
        default_on=False,
    )
    with np.load(path, allow_pickle=False) as prior:
        available = set(prior.files)
        reference_magnitude = np.asarray(prior["mag_hst_f814w"], dtype=np.float64)
        redshift = np.asarray(prior["z_phot"], dtype=np.float64)
        population = (
            np.isfinite(reference_magnitude)
            & np.isfinite(redshift)
            & (reference_magnitude >= COSMOS_FIT_MAG_MIN)
            & (reference_magnitude < MAG_EDGES[-1])
            & (redshift >= COSMOS_FIT_Z_MIN)
            & (redshift < COSMOS_FIT_Z_MAX)
        )
        selection = (
            "COSMOS2025 population galaxies: LePHARE TYPE = 0, FLAG_STAR = 0, "
            f"{COSMOS_FIT_Z_MIN:g} <= z < {COSMOS_FIT_Z_MAX:g}; finite native magnitude"
        )
        scalar_series = (
            (
                "cosmos_f814w_model", "mag_hst_f814w",
                "F814W · profile total", "SE++ profile-model total", True,
            ),
            (
                "cosmos_f814w_auto", "mag_auto_hst_f814w",
                "F814W · AUTO", "Kron-like AUTO with aperture and PSF correction", False,
            ),
            (
                "cosmos_f814w_bd_total", "mag_bd_hst_f814w",
                "F814W · B+D total", "SE++ bulge+disk-model total", True,
            ),
            (
                "cosmos_f814w_bulge", "mag_bulge_hst_f814w",
                "F814W · bulge", "SE++ bulge-component model", False,
            ),
            (
                "cosmos_f814w_disk", "mag_disk_hst_f814w",
                "F814W · disk", "SE++ disk-component model", False,
            ),
        )
        for key, array_key, label, estimator, default_on in scalar_series:
            if array_key not in available:
                continue
            values = _valid_ab_magnitude(np.asarray(prior[array_key], dtype=np.float64))
            parameters["magnitude"]["photometry_series"][key] = brightness_curve(
                values[population],
                COSMOS_AREA_ARCMIN2,
                label=label,
                survey="cosmos",
                band="HST/ACS F814W",
                estimator=estimator,
                selection=selection,
                default_on=default_on,
            )

        aperture_arrays = (
            (
                "homogenized", "mag_aper_hst_f814w", "PSF-homogenized circular aperture",
            ),
            (
                "native", "mag_native_aper_hst_f814w", "native-PSF circular aperture",
            ),
        )
        for family, array_key, estimator in aperture_arrays:
            if array_key not in available:
                parameters["magnitude"]["photometry_missing"].append(
                    f"COSMOS {family}-PSF F814W aperture vectors are absent from the compact prior; "
                    "rerun the COSMOS2025 extraction against the master FITS"
                )
                continue
            diameters = COSMOS_APERTURE_DIAMETERS_ARCSEC[family]
            aperture_values = _aperture_columns(prior[array_key], len(diameters))
            if aperture_values is None or aperture_values.shape[0] != population.size:
                continue
            for index, diameter in enumerate(diameters):
                key = f"cosmos_f814w_{family}_aper_{index + 1}"
                parameters["magnitude"]["photometry_series"][key] = brightness_curve(
                    _valid_ab_magnitude(aperture_values[:, index])[population],
                    COSMOS_AREA_ARCMIN2,
                    label=f"F814W · {diameter:g}″ diameter",
                    survey="cosmos",
                    band="HST/ACS F814W",
                    estimator=estimator,
                    selection=selection,
                    default_on=False,
                )
    return {
        "available": True,
        "rows": int(len(cosmos["magnitude"])),
        "area_arcmin2": COSMOS_AREA_ARCMIN2,
        "measured_size_rows": int(np.sum(cosmos["has_radius"])),
        "detail": "COSMOS2025 diagnostic only; excluded from all fitting",
    }
