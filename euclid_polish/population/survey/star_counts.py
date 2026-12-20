"""Counts of point sources and PHZ stars per VIS magnitude, over the whole release footprint."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.population.survey.archive import (
    Progress,
    Relogin,
    magnitude_range,
    number,
    query_row,
    write_artifact,
)
from euclid_polish.sky.observation.calibration_release import (
    Q1_AREA_DEG2,
    active_release,
    population_dir,
)

#: The Q1 footprint. The active release (Q1 or DR1 Wide) supplies the area a count is normalized by, see
#: ``calibration_release``.
Q1_DEEP_FIELD_AREA_DEG2 = Q1_AREA_DEG2
Q1_DEEP_FIELD_AREA_ARCMIN2 = Q1_DEEP_FIELD_AREA_DEG2 * 3600.0
Q1_STAR_COUNT_VERSION = 3

# Q1: three broad cones select the released deep fields (excluding the LDN 1641 commissioning field) and the
# normalization is the released Q1 footprint area, not the area of the circles. DR1: the frozen interior Wide
# tile sample.


def q1_star_counts_path() -> Path:
    """File of the counts."""
    return population_dir() / "q1_phz_star_counts.json"


def _selection(lower: float, upper: float) -> str:
    # The PSF flux, because the population consists of point sources.
    return f"""{active_release().footprint_predicate('mer')}
      AND {magnitude_range('flux_vis_psf', lower, upper)}
      AND mer.point_like_prob >= 0.9
      AND mer.point_like_prob <= 1.0"""


def _point_source_query(lower: float, upper: float) -> str:
    return f"""
    SELECT
        COUNT(*) AS selected_point_sources,
        SUM(mer.point_like_prob) AS expected_point_sources,
        SUM(mer.point_like_prob * (1.0 - mer.point_like_prob))
            AS point_source_variance
    FROM {active_release().table('mer')} AS mer
    WHERE {_selection(lower, upper)}
    """


def _phz_query(lower: float, upper: float) -> str:
    return f"""
    SELECT
        COUNT(*) AS classified_rows,
        SUM(cls.phz_star_prob) AS expected_stars,
        SUM(cls.phz_star_prob * (1.0 - cls.phz_star_prob))
            AS classification_variance
    FROM {active_release().table('mer')} AS mer
    JOIN {active_release().table('phz_class')} AS cls
      ON mer.object_id = cls.object_id
    WHERE {_selection(lower, upper)}
      AND cls.phz_star_prob IS NOT NULL
      AND cls.phz_star_prob >= 0.0
      AND cls.phz_star_prob <= 1.0
    """


def _weighted_count(row: Any, names: tuple[str, str, str], query_name: str) -> tuple[int, float, float]:
    """Rows, probability sum and its variance from one aggregate row."""
    rows = number(row, names[0])
    if rows is None or rows < 0.0:
        raise RuntimeError(f"Q1 {query_name} query returned an invalid row count")
    # The archive's SUM over no rows is NULL.
    expected, variance = number(row, names[1]) or 0.0, number(row, names[2]) or 0.0
    if expected < 0.0 or variance < 0.0:
        raise RuntimeError(f"Q1 {query_name} query returned invalid probabilities")
    return int(rows), expected, variance


def _magnitude_edges(bright: float, faint: float, width: float) -> list[float]:
    if not (math.isfinite(bright) and math.isfinite(faint) and faint > bright):
        raise ValueError("Q1 stellar magnitude limits must be finite and ordered")
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("Q1 stellar magnitude-bin width must be positive")
    count = int(round((faint - bright) / width))
    if count <= 0 or not math.isclose(bright + count * width, faint, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Q1 stellar magnitude range must be divisible by bin width")
    return [bright + index * width for index in range(count + 1)]


def _star_limits(bright: float | None, faint: float | None) -> tuple[float, float]:
    """The limits given, or those of the generated stars."""
    return (float(Config.STAR_MAG_BRIGHT if bright is None else bright),
            float(Config.STAR_MAG_FAINT if faint is None else faint))


def query_q1_phz_star_counts(
    *,
    bright: float | None = None,
    faint: float | None = None,
    bin_width: float = 0.1,
    relogin: Relogin | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Query the point sources and the PHZ stars of every VIS magnitude bin.

    The saved counts are replaced only after every bin succeeded.

    Parameters
    ----------
    bright, faint : float, optional
        Limits of the VIS PSF magnitude; those of the generated stars by default.
    bin_width : float
        Width of a magnitude bin.
    relogin : callable, optional
        Signs in again after a refused query.
    progress : callable, optional
        Told the finished queries, all queries and the current step.

    Returns
    -------
    dict
        The artifact in :func:`q1_star_counts_path`.
    """
    lower, upper = _star_limits(bright, faint)
    width = float(bin_width)
    edges = _magnitude_edges(lower, upper, width)
    area = active_release().area_arcmin2
    tell = progress or (lambda _done, _total, _label: None)
    total = 2 * (len(edges) - 1)
    bins: list[dict[str, Any]] = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        tell(2 * index, total, f"Q1 point sources {low:g} <= VIS < {high:g}")
        sources, expected_sources, source_variance = _weighted_count(
            query_row(_point_source_query(low, high), "point-source count", relogin),
            ("selected_point_sources", "expected_point_sources", "point_source_variance"), "point-source")
        tell(2 * index + 1, total, f"Q1 PHZ stars {low:g} <= VIS < {high:g}")
        classified, expected_stars, star_variance = _weighted_count(
            query_row(_phz_query(low, high), "PHZ count", relogin),
            ("classified_rows", "expected_stars", "classification_variance"), "PHZ count")
        bins.append({
            "mag_lo": low,
            "mag_hi": high,
            "selected_point_sources": sources,
            "expected_point_sources": expected_sources,
            "point_source_variance": source_variance,
            "point_source_density_arcmin2_mag": expected_sources / area / width,
            "classified_rows": classified,
            "expected_stars": expected_stars,
            "classification_variance": star_variance,
            "density_arcmin2_mag": expected_stars / area / width,
            "classification_sigma_arcmin2_mag": math.sqrt(star_variance) / area / width,
        })
    payload = _counts_payload(edges, bins)
    write_artifact(q1_star_counts_path(), payload)
    tell(total, total, "Q1 stellar counts cached")
    return payload


def _counts_payload(edges: list[float], bins: list[dict[str, Any]]) -> dict[str, Any]:
    release = active_release()
    totals = {key: float(sum(item[key] for item in bins)) for key in (
        "expected_point_sources", "point_source_variance", "expected_stars", "classification_variance")}
    return {
        "version": Q1_STAR_COUNT_VERSION,
        "release": release.name,
        "survey": release.survey,
        "fields": list(release.fields),
        "footprint_area_deg2": release.area_deg2,
        "footprint_area_arcmin2": release.area_arcmin2,
        "magnitude_system": "AB",
        "magnitude_field": "MER FLUX_VIS_PSF",
        "classification_field": "PHZ_STAR_PROB",
        "selection": (
            f"{release.footprint_text()}; positive VIS PSF flux; "
            "finite POINT_LIKE_PROB >= 0.9 and <= 1; PHZ quantities use only "
            "finite 0 <= PHZ_STAR_PROB <= 1; no additional MER quality cut"
        ),
        "edges": edges,
        "bins": bins,
        "selected_point_sources": int(sum(item["selected_point_sources"] for item in bins)),
        **totals,
    }


def read_q1_phz_star_counts(
    *, bright: float | None = None, faint: float | None = None,
) -> dict[str, Any]:
    """Read and check the saved counts; ``ValueError`` when they are absent or do not suit the stellar fit."""
    try:
        payload = json.loads(q1_star_counts_path().read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Query Q1 PHZ stellar number counts before fitting") from exc
    lower, upper = _star_limits(bright, faint)
    try:
        edges = np.asarray(payload["edges"], dtype=np.float64)
        area = float(payload["footprint_area_arcmin2"])
        quantities = np.asarray([
            [item["expected_stars"], item["expected_point_sources"], item["selected_point_sources"],
             item["classification_variance"]]
            for item in payload["bins"]
        ], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Q1 PHZ stellar count cache is malformed") from exc
    if (
        payload.get("version") != Q1_STAR_COUNT_VERSION
        or edges.size != len(quantities) + 1
        or not np.all(np.isfinite(edges))
        or not np.all(np.diff(edges) > 0.0)
        or not np.allclose(np.diff(edges), 0.1, rtol=0.0, atol=1e-9)
        or not math.isclose(edges[0], lower, abs_tol=1e-9)
        or not math.isclose(edges[-1], upper, abs_tol=1e-9)
        or not np.all(np.isfinite(quantities))
        or np.any(quantities < 0.0)
        or not math.isclose(area, active_release().area_arcmin2, abs_tol=1e-6)
    ):
        raise ValueError("Q1 PHZ stellar count cache is incompatible with this fit")
    return payload
