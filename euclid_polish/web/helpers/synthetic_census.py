"""Counts and parameter histograms of the sources in the local synthetic catalogs."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io import fs_stamp
from euclid_polish.photometry import electrons_to_ab_mag
from euclid_polish.population.census.columns import PARAMETER_LABELS
from euclid_polish.population.fields.geometry import FIELD_AREA_ARCMIN2
from euclid_polish.sky.generation.source_catalog import source_is_off_field
from euclid_polish.web.helpers.comparison_inputs import synthetic_paths


def _finite(value: Any) -> float | None:
    if np.ma.is_masked(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


#: Distinct ``field_index`` count of one source CSV, keyed on its stat (the
#: CSVs are re-read by every realism request otherwise: ~0.24 s).
_FIELD_COUNTS: dict[tuple, int] = {}
_FIELD_COUNTS_MAX = 64


def _file_field_count(path: Path) -> int:
    key = fs_stamp.stat_key(path)
    count = _FIELD_COUNTS.get(key)
    if count is None:
        fields: set[int] = set()
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                fields.add(int(raw["field_index"]))
        count = len(fields)
        if len(_FIELD_COUNTS) >= _FIELD_COUNTS_MAX:
            _FIELD_COUNTS.clear()
        _FIELD_COUNTS[key] = count
    return count


def source_field_count(paths: Iterable[Path]) -> int:
    return sum(_file_field_count(Path(path)) for path in paths)


def _derive_colours(row: dict[str, Any]) -> None:
    for colour, left, right in (
        ("vis_y_color", "mag_vis", "mag_y_e"),
        ("y_j_color", "mag_y_e", "mag_j_e"),
        ("j_h_color", "mag_j_e", "mag_h_e"),
    ):
        if row.get(colour) is not None:
            continue
        left_value = _finite(row.get(left))
        right_value = _finite(row.get(right))
        if left_value is not None and right_value is not None:
            row[colour] = left_value - right_value


def _read_synthetic_sources(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    for path in paths:
        local_max = -1
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                field_index = int(raw["field_index"]) + offset
                local_max = max(local_max, int(raw["field_index"]))
                if source_is_off_field(raw):
                    continue
                source_type = str(raw.get("type", "unknown")).strip().lower()
                row: dict[str, Any] = {
                    # Lensed galaxies are part of the galaxy population here:
                    # there are too few synthetic lenses for a meaningful
                    # standalone distribution and MER has no matching lens
                    # classification.
                    "type": "galaxy" if source_type == "lens" else source_type,
                    "render": str(raw.get("render", "")).strip().lower(),
                    "field_index": field_index,
                    "population_prior": str(
                        raw.get("population_prior", "")
                    ).strip(),
                    "morphology_activity_class": str(
                        raw.get("morphology_activity_class", "")
                    ).strip(),
                }
                for key in PARAMETER_LABELS:
                    if key == "objects_per_field":
                        continue
                    row[key] = _finite(raw.get(key))
                for key in (
                    "galaxy_density_arcmin2",
                    "tng_density_arcmin2",
                    "tng_mf_alpha",
                ):
                    row[key] = _finite(raw.get(key))
                for band, flux_key, magnitude_key in (
                    ("VIS", "flux_vis_e", "mag_vis"),
                    ("Y_E", "flux_y_e", "mag_y_e"),
                    ("J_E", "flux_j_e", "mag_j_e"),
                    ("H_E", "flux_h_e", "mag_h_e"),
                ):
                    if row.get(magnitude_key) is None and row.get(flux_key):
                        row[magnitude_key] = _finite(electrons_to_ab_mag(
                            row[flux_key], Config.get_band(band)
                        ))
                _derive_colours(row)
                rows.append(row)
        offset += local_max + 1
    return rows


def _histogram(values: Sequence[float]) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return {"x": [], "density": [], "count": 0}
    lo, hi = np.percentile(data, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(data.min()) - 0.5, float(data.max()) + 0.5
    bins = min(36, max(8, int(np.sqrt(data.size))))
    edges = np.linspace(float(lo), float(hi), bins + 1)
    clipped = data[(data >= lo) & (data <= hi)]
    counts, _ = np.histogram(clipped, bins=edges)
    density = counts / max(int(counts.sum()), 1)
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "density": density.tolist(),
        "count": int(data.size),
        "range": [float(lo), float(hi)],
    }


def _parameter_payload(rows: list[dict[str, Any]], area_arcmin2: float,
                       *, include_per_field: bool) -> dict[str, Any]:
    types = sorted({str(row.get("type", "unknown")) for row in rows})
    parameters: dict[str, Any] = {}
    for parameter, (label, unit) in PARAMETER_LABELS.items():
        series: dict[str, Any] = {}
        if parameter == "objects_per_field":
            if not include_per_field:
                continue
            field_ids = sorted({int(row["field_index"]) for row in rows})
            counts_by_type = {
                kind: dict.fromkeys(field_ids, 0)
                for kind in types
            }
            for row in rows:
                kind = str(row.get("type", "unknown"))
                counts_by_type[kind][int(row["field_index"])] += 1
            for kind in types:
                counts = [counts_by_type[kind][field_id]
                          for field_id in field_ids]
                series[kind] = _histogram(counts)
        else:
            for kind in types:
                values = [
                    value for row in rows if row.get("type") == kind
                    if (value := _finite(row.get(parameter))) is not None
                ]
                if values:
                    series[kind] = _histogram(values)
        if series:
            parameters[parameter] = {
                "label": label,
                "unit": unit,
                "series": series,
            }
    counts = {kind: sum(row.get("type") == kind for row in rows) for kind in types}
    return {
        "objects": len(rows),
        "counts": counts,
        "density_arcmin2": {
            kind: count / area_arcmin2 if area_arcmin2 > 0 else None
            for kind, count in counts.items()
        },
        "area_arcmin2": area_arcmin2,
        "parameters": parameters,
    }


def _population_payload(
    source_csvs: Iterable[Path], synthetic_field_count: int,
) -> dict[str, Any]:
    paths = list(source_csvs)
    synthetic_rows = _read_synthetic_sources(paths)
    population_fields = source_field_count(paths) or synthetic_field_count
    synthetic_area = population_fields * FIELD_AREA_ARCMIN2
    return {
        "synthetic": _parameter_payload(
            synthetic_rows, synthetic_area, include_per_field=True
        ),
        "synthetic_field_count": population_fields,
    }


def population_variants(
    synthetic_field_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Test/validation source census and optional training-inclusive view.

    The training toggle changes only generated-source histograms and counts.
    Survey population fitting is owned by the dedicated distribution pages.
    """
    _, current_paths = synthetic_paths()
    _, all_paths = synthetic_paths(include_training=True)
    current = _population_payload(current_paths, synthetic_field_count)
    current["synthetic_splits"] = ["test", "validate"]
    current["training_included"] = False

    if all_paths == current_paths:
        with_training = dict(current)
        with_training["training_included"] = False
        return current, with_training

    with_training = _population_payload(all_paths, synthetic_field_count)
    with_training["synthetic_splits"] = ["train", "test", "validate"]
    with_training["training_included"] = True
    return current, with_training
