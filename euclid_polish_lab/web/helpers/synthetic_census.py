"""Counts and parameter histograms of the sources in the local synthetic catalogs."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import finite
from euclid_polish.photometry import electrons_to_ab_mag
from euclid_polish.sky.generation.source_catalog import source_is_off_field
from euclid_polish_lab.io import fs_stamp
from euclid_polish_lab.population.census.columns import PARAMETER_LABELS
from euclid_polish_lab.population.fields.geometry import FIELD_AREA_ARCMIN2
from euclid_polish_lab.web.helpers.comparison_inputs import source_catalogs

#: Band, flux column and magnitude column of the synthetic catalogs.
_BAND_COLUMNS = (
    ("VIS", "flux_vis_e", "mag_vis"),
    ("Y_E", "flux_y_e", "mag_y_e"),
    ("J_E", "flux_j_e", "mag_j_e"),
    ("H_E", "flux_h_e", "mag_h_e"),
)
_COLORS = (
    ("vis_y_color", "mag_vis", "mag_y_e"),
    ("y_j_color", "mag_y_e", "mag_j_e"),
    ("j_h_color", "mag_j_e", "mag_h_e"),
)


def source_field_count(paths: Iterable[Path]) -> int:
    """Number of fields in some source lists."""
    return sum(_fields_in_state(fs_stamp.stat_key(path)) for path in paths)


@lru_cache(maxsize=64)
def _fields_in_state(state: tuple) -> int:
    """Fields of one source list, read again only when the file changed (every status request asks for it)."""
    with Path(state[0]).open(newline="") as handle:
        return len({int(row["field_index"]) for row in csv.DictReader(handle)})


def population_variants(synthetic_field_count: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """The census of the test and validation sources, and the one that includes the training sources.

    Parameters
    ----------
    synthetic_field_count : int
        Number of fields to assume when there is no source list.
    """
    current_paths = source_catalogs()
    all_paths = source_catalogs(include_training=True)
    current = {
        **_population_payload(current_paths, synthetic_field_count),
        "synthetic_splits": ["test", "validate"],
        "training_included": False,
    }
    if all_paths == current_paths:
        return current, dict(current)
    return current, {
        **_population_payload(all_paths, synthetic_field_count),
        "synthetic_splits": ["train", "test", "validate"],
        "training_included": True,
    }


def _population_payload(paths: Sequence[Path], synthetic_field_count: int) -> dict[str, Any]:
    fields = source_field_count(paths) or synthetic_field_count
    return {
        "synthetic": _parameter_payload(_read_synthetic_sources(paths), fields * FIELD_AREA_ARCMIN2),
        "synthetic_field_count": fields,
    }


def _read_synthetic_sources(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """The sources inside the fields, with one running field number over all source lists."""
    rows: list[dict[str, Any]] = []
    offset = 0
    for path in paths:
        last_field = -1
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                field = int(raw["field_index"])
                last_field = max(last_field, field)
                if not source_is_off_field(raw):
                    rows.append(_synthetic_source(raw, offset + field))
        offset += last_field + 1
    return rows


def _synthetic_source(raw: dict[str, str], field_index: int) -> dict[str, Any]:
    kind = str(raw.get("type", "unknown")).strip().lower()
    row: dict[str, Any] = {name: finite(raw.get(name)) for name in PARAMETER_LABELS}
    # There are too few lensed galaxies for a distribution of their own, and MER has no class for them.
    row["type"] = "galaxy" if kind == "lens" else kind
    row["field_index"] = field_index
    for band, flux, magnitude in _BAND_COLUMNS:
        if row[magnitude] is None and row[flux]:
            row[magnitude] = finite(electrons_to_ab_mag(row[flux], Config.get_band(band)))
    for color, left, right in _COLORS:
        if row[color] is None and row[left] is not None and row[right] is not None:
            row[color] = row[left] - row[right]
    return row


def _parameter_payload(rows: Sequence[dict[str, Any]], area_arcmin2: float) -> dict[str, Any]:
    """Number, density and the histogram of every parameter, per kind of source."""
    by_kind = {
        kind: [row for row in rows if row["type"] == kind] for kind in sorted({row["type"] for row in rows})
    }
    fields = sorted({row["field_index"] for row in rows})
    parameters: dict[str, Any] = {}
    for parameter, (label, unit) in PARAMETER_LABELS.items():
        if parameter == "objects_per_field":
            series = {kind: _histogram(_per_field(kind_rows, fields)) for kind, kind_rows in by_kind.items()}
        else:
            values = {
                kind: [row[parameter] for row in kind_rows if row.get(parameter) is not None]
                for kind, kind_rows in by_kind.items()
            }
            series = {kind: _histogram(known) for kind, known in values.items() if known}
        if series:
            parameters[parameter] = {"label": label, "unit": unit, "series": series}
    counts = {kind: len(kind_rows) for kind, kind_rows in by_kind.items()}
    return {
        "objects": len(rows),
        "counts": counts,
        "density_arcmin2": {
            kind: count / area_arcmin2 if area_arcmin2 > 0 else None for kind, count in counts.items()
        },
        "area_arcmin2": area_arcmin2,
        "parameters": parameters,
    }


def _per_field(rows: Iterable[dict[str, Any]], fields: Iterable[int]) -> list[int]:
    found = Counter(row["field_index"] for row in rows)
    return [found[field] for field in fields]


def _histogram(values: Sequence[float]) -> dict[str, Any]:
    """Shares of the values per bin between their 0.5% and 99.5% quantiles."""
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return {"x": [], "density": [], "count": 0}
    low, high = np.percentile(data, [0.5, 99.5])
    if high <= low:
        low, high = float(data.min()) - 0.5, float(data.max()) + 0.5
    bins = min(36, max(8, int(np.sqrt(data.size))))
    edges = np.linspace(float(low), float(high), bins + 1)
    counts, _ = np.histogram(data[(data >= low) & (data <= high)], bins=edges)
    return {
        "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "density": (counts / max(int(counts.sum()), 1)).tolist(),
        "count": int(data.size),
        "range": [float(low), float(high)],
    }
