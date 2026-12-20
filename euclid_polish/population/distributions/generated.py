"""Brightness, size and color of the galaxies in the synthetic fields."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image.tfio import deserialize_image
from euclid_polish.photometry import electrons_to_ab_mag
from euclid_polish.population.distributions.curves import (
    COLOR_EDGES,
    COLOR_PANELS,
    brightness_curve,
    density_curve,
    radius_curve,
)
from euclid_polish.population.fields.geometry import FIELD_AREA_ARCMIN2
from euclid_polish.sky.generation.source_catalog import source_is_off_field


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _measure_field_half_light_radii(
    vis_image: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    pixel_scale_arcsec: float,
) -> dict[int, float]:
    """Measure rendered circular half-light radii in one clean VIS scene.

    The clean record is starless and noiseless but contains every galaxy in
    the field.  Catalogue total flux supplies the otherwise ambiguous
    curve-of-growth endpoint.  We reject sources whose half-light aperture
    could contain more than ten per cent catalogue flux from neighbouring
    galaxies, so this achieved-size diagnostic is deliberately an isolated
    subset rather than a deblender measurement.
    """
    image = np.asarray(vis_image, dtype=np.float64)
    if image.ndim != 2 or pixel_scale_arcsec <= 0.0:
        return {}
    usable: list[tuple[int, float, float, float, float]] = []
    for index, row in enumerate(rows):
        if str(row.get("type", "")).lower() not in {"galaxy", "lens"}:
            continue
        x = _finite_number(row.get("x_pix"))
        y = _finite_number(row.get("y_pix"))
        flux = _finite_number(row.get("flux_vis_e"))
        radius = _finite_number(row.get("re_arcsec"))
        if x is None or y is None or flux is None or flux <= 0.0:
            continue
        usable.append((index, round(x), round(y), flux, radius or pixel_scale_arcsec))
    if not usable:
        return {}

    positions = np.asarray([(item[1], item[2]) for item in usable], dtype=np.float64)
    fluxes = np.asarray([item[3] for item in usable], dtype=np.float64)
    nominal_radii = np.asarray([item[4] for item in usable], dtype=np.float64)
    measured: dict[int, float] = {}
    height, width = image.shape
    for local_index, (row_index, x, y, flux, nominal_radius) in enumerate(usable):
        edge_radius = min(x, y, width - 1 - x, height - 1 - y)
        maximum_radius = min(
            edge_radius,
            max(12.0, 8.0 * nominal_radius / pixel_scale_arcsec),
            120.0,
        )
        if maximum_radius < 2.0:
            continue
        x_lo = max(0, int(math.floor(x - maximum_radius)))
        x_hi = min(width, int(math.ceil(x + maximum_radius)) + 1)
        y_lo = max(0, int(math.floor(y - maximum_radius)))
        y_hi = min(height, int(math.ceil(y + maximum_radius)) + 1)
        yy, xx = np.indices((y_hi - y_lo, x_hi - x_lo), dtype=np.float64)
        radius_pixels = np.hypot(xx + x_lo - x, yy + y_lo - y)
        inside = radius_pixels <= maximum_radius
        radii = radius_pixels[inside]
        values = np.maximum(image[y_lo:y_hi, x_lo:x_hi][inside], 0.0)
        order = np.argsort(radii)
        radii = radii[order]
        cumulative = np.cumsum(values[order])
        crossing = int(np.searchsorted(cumulative, 0.5 * flux))
        if crossing >= radii.size:
            continue
        achieved = float(radii[crossing] * pixel_scale_arcsec)

        distances = np.hypot(
            positions[:, 0] - x,
            positions[:, 1] - y,
        ) * pixel_scale_arcsec
        neighbours = np.arange(len(usable)) != local_index
        # Four nominal radii is a conservative light-support proxy.  The
        # ten-per-cent cut removes blends without discarding a bright, large
        # source merely because many much fainter objects share its field.
        overlaps = neighbours & (
            distances - 4.0 * np.maximum(nominal_radii, pixel_scale_arcsec)
            <= achieved
        )
        contamination_bound = float(np.sum(fluxes[overlaps])) / flux
        if contamination_bound > 0.10:
            continue
        measured[row_index] = max(achieved, pixel_scale_arcsec)
    return measured


def read_generated(
    parameters: dict[str, Any],
    source_paths: list[Path],
    progress: Callable[[int, int, str], None] | None = None,
    *,
    include_training: bool = False,
    measure_clean_images: bool = True,
) -> dict[str, Any]:
    """Add generated draws, optionally including catalog-only training rows.

    Training image records are never read here.  The optional training layer
    comes exclusively from ``sources_train.csv``; quantities missing from that
    legacy catalogue retain the area of the splits that actually provide them.
    """
    if not source_paths:
        return {
            "available": False,
            "detail": "No generated source catalogues are cached.",
        }

    galaxies: list[dict[str, Any]] = []
    fields = 0
    split_rows: dict[str, dict[int, list[dict[str, Any]]]] = {}
    split_field_counts: dict[str, int] = {}
    for path in source_paths:
        split = path.stem.removeprefix("sources_")
        by_field: dict[int, list[dict[str, Any]]] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                field_index = int(raw["field_index"])
                by_field.setdefault(field_index, [])
                if source_is_off_field(raw):
                    continue
                row = dict(raw)
                row["_split"] = split
                row["_field_index"] = field_index
                row["_field_row"] = len(by_field[field_index])
                by_field[field_index].append(row)
                if str(raw.get("type", "")).lower() == "galaxy":
                    galaxies.append(row)
        split_field_counts[split] = len(by_field)
        fields += split_field_counts[split]
        split_rows[split] = by_field

    area = fields * FIELD_AREA_ARCMIN2
    if not galaxies or area <= 0.0:
        return {
            "available": False,
            "detail": "Generated source catalogues contain no galaxies.",
        }
    training_fields = int(split_field_counts.get("train", 0))
    training_included = bool(include_training and training_fields)
    catalogue_scope = (
        "training/test/validation" if training_included else "test/validation"
    )

    measured_by_identity: dict[tuple[str, int, int], float] = {}
    measured_fields = 0
    if measure_clean_images:
        for source_path in source_paths:
            split = source_path.stem.removeprefix("sources_")
            # Training is intentionally catalogue-only even if a training
            # TFRecord happens to be present in a developer cache.
            if split == "train":
                continue
            clean_path = source_path.with_name(f"clean_{split}.tfrecord")
            if not clean_path.is_file():
                continue
            for field_index, raw_record in enumerate(
                tf.data.TFRecordDataset([str(clean_path)])
            ):
                image = deserialize_image(raw_record)
                field_rows = split_rows[split].get(field_index, [])
                field_measurements = _measure_field_half_light_radii(
                    np.asarray(image.data)[..., 0],
                    field_rows,
                    pixel_scale_arcsec=float(image.pixel_scale_arcsec),
                )
                for row_index, radius in field_measurements.items():
                    measured_by_identity[(split, field_index, row_index)] = radius
                measured_fields += 1
                if progress:
                    progress(
                        4, 6,
                        "measure clean generated galaxies · "
                        f"{measured_fields}/{fields}",
                    )

    def values(*keys: str) -> np.ndarray:
        output = []
        for row in galaxies:
            value = next(
                (
                    candidate
                    for key in keys
                    if (candidate := _finite_number(row.get(key))) is not None
                ),
                math.nan,
            )
            output.append(value)
        return np.asarray(output, dtype=np.float64)

    def ordered_splits(names: set[str]) -> list[str]:
        preferred = [
            split for split in ("train", "test", "validate")
            if split in names
        ]
        return preferred + sorted(names.difference(preferred))

    def contributing_splits(valid: np.ndarray) -> list[str]:
        mask = np.asarray(valid, dtype=bool)
        return ordered_splits({
            str(row["_split"])
            for row, keep in zip(galaxies, mask, strict=True)
            if keep
        })

    def effective_area(valid: np.ndarray) -> tuple[float, list[str]]:
        splits = contributing_splits(valid)
        contributor_fields = sum(split_field_counts[split] for split in splits)
        return contributor_fields * FIELD_AREA_ARCMIN2, splits

    requested_radius = values("re_arcsec", "target_re_arcsec")
    achieved_f2 = values("achieved_vis_2fwhm_mag", "target_vis_2fwhm_mag")
    parameter_coverage: dict[str, Any] = {}
    for key, _label, _numerator, _denominator, synthetic_column in (
        COLOR_PANELS
    ):
        data = values(synthetic_column)
        valid = np.isfinite(data)
        if not np.any(valid):
            # Source catalogues generated before the empirical colour model
            # carry no drawn colours; the panel then shows Euclid only.
            continue
        parameter_area, contributor_splits = effective_area(valid)
        parameters[key]["series"]["synthetic"] = density_curve(
            COLOR_EDGES,
            np.histogram(data[valid], COLOR_EDGES)[0],
            parameter_area or area,
            f"deconvolved {catalogue_scope} colour draws from source records",
        )
        parameter_coverage[key] = {
            "splits": contributor_splits,
            "area_arcmin2": parameter_area,
        }

    photometry = parameters["magnitude"]["photometry_series"]
    achieved_f2_valid = np.isfinite(achieved_f2)
    achieved_f2_area, achieved_f2_splits = effective_area(achieved_f2_valid)
    photometry["synthetic_vis_2fwhm"] = brightness_curve(
        achieved_f2,
        achieved_f2_area or area,
        label="Generated fields · VIS 2FWHM",
        survey="synthetic",
        band="Euclid VIS",
        estimator="achieved 2FWHM-diameter aperture magnitude from source record",
        selection=(
            "galaxies in source catalogues that store an exact VIS 2FWHM "
            "magnitude; legacy training rows are excluded when unavailable"
        ),
        default_on=True,
    )
    parameter_coverage["vis_2fwhm"] = {
        "splits": achieved_f2_splits,
        "area_arcmin2": achieved_f2_area,
    }
    for band, flux_key, magnitude_key, label in (
        ("VIS", "flux_vis_e", "mag_vis", "VIS total stamp"),
        ("Y_E", "flux_y_e", "mag_y_e", "Y total stamp"),
        ("J_E", "flux_j_e", "mag_j_e", "J total stamp"),
        ("H_E", "flux_h_e", "mag_h_e", "H total stamp"),
    ):
        flux = values(flux_key)
        magnitudes = values(magnitude_key)
        flux_valid = np.isfinite(flux) & (flux > 0.0)
        magnitudes[flux_valid] = [
            electrons_to_ab_mag(item, Config.get_band(band))
            for item in flux[flux_valid]
        ]
        valid = np.isfinite(magnitudes)
        magnitude_area, magnitude_splits = effective_area(valid)
        photometry[f"synthetic_{band.lower()}_total"] = brightness_curve(
            magnitudes,
            magnitude_area or area,
            label=f"Generated fields · {label}",
            survey="synthetic",
            band=f"Euclid {band.replace('_E', '')}",
            estimator=(
                "total rendered-stamp flux or its stored AB magnitude in the "
                "source catalogue"
            ),
            selection=(
                "all galaxies in the selected source-catalogue splits with "
                "this band available"
            ),
            default_on=band == "VIS",
        )
        parameter_coverage[f"{band.lower()}_total"] = {
            "splits": magnitude_splits,
            "area_arcmin2": magnitude_area,
        }

    radius_series = parameters["radius"]["radius_series"]
    requested_valid = np.isfinite(requested_radius) & (requested_radius > 0.0)
    requested_area, requested_splits = effective_area(requested_valid)
    radius_series["synthetic_requested_re"] = radius_curve(
        requested_radius,
        requested_area or area,
        label="Generated fields · requested Sérsic Rₑ",
        source="synthetic",
        radius_type="half_light",
        definition=(
            "actual nominal circularized Sérsic Rₑ draws stored in the source CSV; "
            "continuous-space generator geometry, not an image measurement"
        ),
        default_on=True,
    )
    parameter_coverage["requested_re"] = {
        "splits": requested_splits,
        "area_arcmin2": requested_area,
    }
    achieved_radius = np.asarray([
        measured_by_identity.get(
            (str(row["_split"]), int(row["_field_index"]), int(row["_field_row"])),
            math.nan,
        )
        for row in galaxies
    ], dtype=np.float64)
    if measure_clean_images:
        achieved_valid = np.isfinite(achieved_radius)
        achieved_area, achieved_splits = effective_area(achieved_valid)
        radius_series["synthetic_clean_half_light"] = radius_curve(
            achieved_radius,
            achieved_area or area,
            label="Generated fields · clean-image half-light radius",
            source="synthetic",
            radius_type="rendered_half_light",
            definition=(
                "circular curve-of-growth half-light radius measured directly "
                "on starless clean VIS images; catalogue total flux sets the "
                "endpoint; neighbour-contamination bound <= 10%; resolution "
                "floor is one 0.05 arcsec clean-image pixel"
            ),
            default_on=True,
        )
        parameter_coverage["clean_half_light"] = {
            "splits": achieved_splits,
            "area_arcmin2": achieved_area,
        }
    measured_count = int(np.count_nonzero(np.isfinite(achieved_radius)))
    joint_valid = achieved_f2_valid & requested_valid
    joint_area, joint_splits = effective_area(joint_valid)
    if training_included and "train" not in joint_splits:
        joint_detail = (
            "Exact test + validation VIS 2FWHM source-record magnitude × "
            "requested circularized Sérsic Rₑ draws. The legacy training "
            "catalogue has no 2FWHM magnitude, so it is not substituted with "
            "total VIS in this estimator-matched contour."
        )
        joint_label = "Current generated galaxies · exact 2FWHM subset"
    elif training_included:
        joint_detail = (
            "Training + test + validation VIS 2FWHM source-record magnitude × "
            "requested circularized Sérsic Rₑ draws"
        )
        joint_label = "Generated galaxies · all catalogued splits"
    else:
        joint_detail = (
            "Actual test + validation VIS 2FWHM source-record magnitude × "
            "requested circularized Sérsic Rₑ draws"
        )
        joint_label = "Current generated galaxies"
    return {
        "available": True,
        "rows": len(galaxies),
        "fields": fields,
        "area_arcmin2": area,
        "splits": ordered_splits(set(split_rows)),
        "training_included": training_included,
        "training_catalog_only": training_included,
        "training_fields": training_fields,
        "parameter_coverage": parameter_coverage,
        "measured_radius_rows": measured_count,
        "measured_radius_fraction": measured_count / len(galaxies),
        "detail": (
            (
                f"Training + test + validation source catalogues ({fields:,} "
                "fields); training is catalogue-only and no training image "
                "records are local or read"
            ) if training_included else (
                f"Current regenerated test + validation draws; "
                f"{measured_count:,} isolated galaxy radii measured directly "
                "on clean VIS images"
            )
        ),
        # Consumed by ``build_galaxy_distributions`` to make the joint map,
        # then removed before the compact source ledger is serialized.
        "_joint_vis_2fwhm_mag": achieved_f2.tolist(),
        "_joint_re_arcsec": requested_radius.tolist(),
        "_joint_area_arcmin2": joint_area,
        "_joint_label": joint_label,
        "_joint_detail": joint_detail,
    }
