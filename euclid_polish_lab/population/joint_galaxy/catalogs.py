"""Read the COSMOS prior, the Euclid catalog and the PHZ catalog into arrays."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from euclid_polish_lab.population.joint_galaxy.grids import (
    COSMOS_FIT_MAG_MIN,
    COSMOS_FIT_Z_MAX,
    COSMOS_FIT_Z_MIN,
)


def read_cosmos_population(path: str | Path) -> dict[str, np.ndarray]:
    """Read the broad COSMOS population and finite measured-size subset."""
    with np.load(path, allow_pickle=False) as data:
        required = (
            "mag_hst_f814w", "z_phot", "re_combined_arcsec",
            "logssfr_lephare",
        )
        missing = [name for name in required if name not in data.files]
        if missing:
            raise ValueError(f"COSMOS prior lacks required arrays: {missing}")
        magnitude = np.asarray(data["mag_hst_f814w"], dtype=np.float64)
        redshift = np.asarray(data["z_phot"], dtype=np.float64)
        radius = np.asarray(data["re_combined_arcsec"], dtype=np.float64)
        logssfr = np.asarray(data["logssfr_lephare"], dtype=np.float64)
        mass_key = next(
            (name for name in ("logmass_lephare", "logmass") if name in data.files),
            None,
        )
        mass = (
            np.asarray(data[mass_key], dtype=np.float64)
            if mass_key is not None else np.full(magnitude.shape, np.nan)
        )

    population = (
        np.isfinite(magnitude) & np.isfinite(redshift)
        & (redshift >= COSMOS_FIT_Z_MIN) & (redshift < COSMOS_FIT_Z_MAX)
        & (magnitude >= COSMOS_FIT_MAG_MIN) & (magnitude < 30.0)
    )
    if int(np.sum(population)) < 1000:
        raise ValueError("COSMOS prior has too few usable population rows")
    return {
        "magnitude": magnitude[population],
        "redshift": redshift[population],
        "radius_arcsec": radius[population],
        "logssfr": logssfr[population],
        "logmass": mass[population],
        "has_radius": (
            np.isfinite(radius[population]) & (radius[population] > 0.0)
        ),
    }


def read_euclid_population(
    path: str | Path, *, maximum_spurious_probability: float = 0.5,
) -> dict[str, np.ndarray | int | float | str]:
    """Read probability-weighted Euclid magnitudes and circularized size proxy."""
    magnitude: list[float] = []
    radius: list[float] = []
    weight: list[float] = []
    cone_index: list[int] = []
    magnitude_error: list[float] = []
    flux_error_uJy: list[float] = []
    rows = 0
    missing_probability = 0
    invalid_probability = 0
    missing_size = 0
    missing_magnitude_error = 0
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            raw_probability = str(row.get("point_like_prob", "")).strip()
            if not raw_probability:
                missing_probability += 1
                continue
            try:
                point_probability = float(raw_probability)
                spurious = float(row.get("spurious_prob") or 0.0)
                mag = float(row["mag_vis"])
                semimajor = float(row["semimajor_axis"])
                ellipticity = float(row["ellipticity"])
                cone = int(row.get("cone_index") or 0)
            except (KeyError, TypeError, ValueError):
                missing_size += 1
                continue
            try:
                aperture_flux = float(row["flux_vis_aper_uJy"])
                aperture_flux_error = float(row["fluxerr_vis_aper_uJy"])
            except (KeyError, TypeError, ValueError):
                missing_magnitude_error += 1
                continue
            if not np.isfinite(point_probability) or not 0.0 <= point_probability <= 1.0:
                invalid_probability += 1
                continue
            if not (
                np.isfinite(mag) and np.isfinite(spurious)
                and spurious <= maximum_spurious_probability
                and np.isfinite(semimajor) and semimajor > 0.0
                and np.isfinite(ellipticity) and 0.0 <= ellipticity < 1.0
            ):
                missing_size += 1
                continue
            if not (
                np.isfinite(aperture_flux) and aperture_flux > 0.0
                and np.isfinite(aperture_flux_error)
                and aperture_flux_error > 0.0
            ):
                missing_magnitude_error += 1
                continue
            circularized = 0.1 * semimajor * math.sqrt(1.0 - ellipticity)
            if not np.isfinite(circularized) or circularized <= 0.0:
                missing_size += 1
                continue
            magnitude.append(mag)
            radius.append(circularized)
            weight.append(1.0 - point_probability)
            cone_index.append(cone)
            magnitude_error.append(
                (2.5 / math.log(10.0)) * aperture_flux_error / aperture_flux
            )
            flux_error_uJy.append(aperture_flux_error)
    if not weight or float(np.sum(weight)) <= 0.0:
        raise ValueError(f"No usable probability-weighted Euclid galaxies in {path}")
    return {
        "magnitude": np.asarray(magnitude, dtype=np.float64),
        "radius_arcsec": np.asarray(radius, dtype=np.float64),
        "weight": np.asarray(weight, dtype=np.float64),
        "cone_index": np.asarray(cone_index, dtype=np.int64),
        "magnitude_error": np.asarray(magnitude_error, dtype=np.float64),
        "flux_error_uJy": np.asarray(flux_error_uJy, dtype=np.float64),
        "catalog_rows": rows,
        "missing_probability_rows": missing_probability,
        "invalid_probability_rows": invalid_probability,
        "missing_size_rows": missing_size,
        "missing_magnitude_error_rows": missing_magnitude_error,
        "classification_weighting": "galaxy_weight=1-POINT_LIKE_PROB",
        "size_estimator": (
            "0.1 arcsec/pixel * SEMIMAJOR_AXIS * sqrt(1-ELLIPTICITY); "
            "a MER detection proxy, not a fitted half-light radius"
        ),
    }


def read_phz_population(
    catalog_path: str | Path, pdf_path: str | Path,
) -> dict[str, np.ndarray | int]:
    """Read PHZ scalars and align the compact redshift PDFs by object ID."""
    with np.load(pdf_path, allow_pickle=False) as data:
        pdf_ids = np.asarray(data["object_id"]).astype(str)
        pdf_probability = np.asarray(data["probability"], dtype=np.float64)
        pdf_z_edges = np.asarray(data["z_edges"], dtype=np.float64)
    if pdf_probability.shape != (pdf_ids.size, pdf_z_edges.size - 1):
        raise ValueError("PHZ PDF cache arrays are not aligned")
    if (
        pdf_probability.size
        and (
            not np.isfinite(pdf_probability).all()
            or np.any(pdf_probability < 0.0)
        )
    ):
        raise ValueError("PHZ PDF cache contains invalid probabilities")
    if pdf_ids.size != np.unique(pdf_ids).size:
        raise ValueError("PHZ PDF cache contains duplicate object IDs")
    if pdf_probability.size and not np.allclose(
        np.sum(pdf_probability, axis=1), 1.0, rtol=1e-5, atol=1e-6,
    ):
        raise ValueError("PHZ PDF cache rows are not normalized")
    pdf_by_id = {value: index for index, value in enumerate(pdf_ids)}
    fields = {
        "magnitude": "mag_vis",
        "galaxy_probability": "phz_gal_prob",
        "qso_probability": "phz_qso_prob",
        "physical_redshift": "phz_pp_median_redshift",
        "logmass": "phz_pp_median_stellarmass",
        "logmass_p16": "phz_pp_stellarmass_p16",
        "logmass_p84": "phz_pp_stellarmass_p84",
        "logsfr": "phz_pp_median_sfr",
        "logsfr_p16": "phz_pp_sfr_p16",
        "logsfr_p84": "phz_pp_sfr_p84",
        "sfhage": "phz_pp_median_sfhage",
        "sfhage_p16": "phz_pp_sfhage_p16",
        "sfhage_p84": "phz_pp_sfhage_p84",
        "rest_u": "phz_pp_median_mu",
        "rest_v": "phz_pp_median_mv",
        "rest_j": "phz_pp_median_mj",
        "rest_vis": "phz_pp_median_mvis",
        "physical_flags": "phz_phys_flags",
        "quality_flag": "phz_phys_quality_flag",
    }
    values: dict[str, list[float]] = {key: [] for key in fields}
    object_ids: list[str] = []
    cone_index: list[int] = []
    pdf_index: list[int] = []
    with Path(catalog_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            object_id = str(row.get("object_id") or "")
            if not object_id:
                continue
            object_ids.append(object_id)
            try:
                cone_index.append(int(row.get("cone_index") or 0))
            except (TypeError, ValueError):
                cone_index.append(0)
            pdf_index.append(pdf_by_id.get(object_id, -1))
            for output, column in fields.items():
                try:
                    value = float(row.get(column) or "nan")
                except (TypeError, ValueError):
                    value = float("nan")
                values[output].append(value)
    aligned_pdf = np.zeros(
        (len(object_ids), pdf_probability.shape[1]), dtype=np.float64,
    )
    has_pdf = np.asarray(pdf_index, dtype=np.int64) >= 0
    if np.any(has_pdf):
        aligned_pdf[has_pdf] = pdf_probability[np.asarray(pdf_index)[has_pdf]]
    return {
        "object_id": np.asarray(object_ids).astype(str),
        "cone_index": np.asarray(cone_index, dtype=np.int64),
        "has_pdf": has_pdf,
        "pdf_probability": aligned_pdf,
        "pdf_z_edges": pdf_z_edges,
        **{
            key: np.asarray(value, dtype=np.float64)
            for key, value in values.items()
        },
    }
