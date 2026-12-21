"""Histograms of galaxy sizes per VIS 2-FWHM magnitude: Sersic effective radius and MER aperture FWHM.

The archive groups the galaxies itself, so no list of objects and no random sky position is involved.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish_lab.population.archive import (
    Progress,
    Relogin,
    magnitude_range,
    number,
    query_table,
    write_artifact,
)
from euclid_polish_lab.population.survey.galaxy_counts import (
    Q1_GALAXY_MAG_BIN_WIDTH,
    Q1_GALAXY_MAG_BRIGHT,
    Q1_GALAXY_MAG_FAINT,
    Q1_GALAXY_PROGRESSIVE_STRIDE,
    CountBinning,
)
from euclid_polish_lab.sky.observation.calibration_release import (
    active_release,
    population_dir,
)

Q1_GALAXY_RADIUS_VERSION = 4
Q1_GALAXY_RADIUS_SELECTION_VERSION = 3
Q1_GALAXY_RADIUS_MIN_ARCSEC = 0.03
Q1_GALAXY_RADIUS_MAX_ARCSEC = 10.0
Q1_GALAXY_RADIUS_BIN_COUNT = 30
Q1_GALAXY_FWHM_MIN_ARCSEC = 0.5
Q1_GALAXY_FWHM_MAX_ARCSEC = 3.0
Q1_GALAXY_FWHM_BIN_COUNT = 100
# Every grouped answer stays below the usual archive limit of 2000 rows.
Q1_GALAXY_RADIUS_MAG_BINS_PER_QUERY = 35
Q1_GALAXY_FWHM_MAG_BINS_PER_QUERY = 18
_DEFAULT_MAG_BINS = round((Q1_GALAXY_MAG_FAINT - Q1_GALAXY_MAG_BRIGHT) / Q1_GALAXY_MAG_BIN_WIDTH)
Q1_GALAXY_RADIUS_TOTAL_QUERIES = (
    math.ceil(_DEFAULT_MAG_BINS / Q1_GALAXY_RADIUS_MAG_BINS_PER_QUERY)
    + math.ceil(_DEFAULT_MAG_BINS / Q1_GALAXY_FWHM_MAG_BINS_PER_QUERY)
)

_KIND = "q1_mer_phz_vis2fwhm_sersic_re_aperture_fwhm_aggregate"
#: ADQL of the circularized VIS Sersic effective radius.
_CIRCULARIZED_RADIUS = (
    "(morph.sersic_sersic_vis_radius * "
    "SQRT(morph.sersic_sersic_vis_axis_ratio))"
)
#: One query of the histograms at a time: every finished part rewrites the same file.
_QUERY_LOCK = threading.Lock()


def q1_galaxy_radius_statistics_path() -> Path:
    """File of the histograms."""
    return population_dir() / "q1_galaxy_sersic_radius_statistics.json"


@dataclass(frozen=True)
class SizeColumns:
    """Names of one size histogram in the archive's answer, in the artifact and in messages."""

    bin: str
    selected: str
    expected: str
    name: str
    step: str


RADIUS = SizeColumns("radius_bin", "selected_radii", "expected_radii",
                     "joint histogram", "circularized Sersic R_e histogram")
FWHM = SizeColumns("fwhm_bin", "selected_fwhm", "expected_fwhm",
                   "magnitude-FWHM histogram", "MER aperture FWHM histogram")


@dataclass(frozen=True)
class SizeHistogram:
    """Galaxies per magnitude bin and size bin, as far as they have been queried.

    ``cells`` maps (magnitude bin, size bin) to the row of the artifact, in the order of the answers.
    """

    columns: SizeColumns
    edges: np.ndarray
    cells: dict[tuple[int, int], dict[str, Any]]
    completed_queries: int
    total_queries: int

    def totals(self, axis: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Selected and expected galaxies per magnitude bin (``axis`` 0) or size bin (1)."""
        selected = np.zeros(count, dtype=np.int64)
        expected = np.zeros(count, dtype=np.float64)
        for cell, item in self.cells.items():
            selected[cell[axis]] += item[self.columns.selected]
            expected[cell[axis]] += item[self.columns.expected]
        return selected, expected


def base_selection() -> str:
    """ADQL conditions of a galaxy with a trustworthy VIS Sersic fit."""
    twice_detection_semimajor_arcsec = 2.0 * float(Config.VIS_PIXEL_SCALE_ARCSEC)
    return f"""
      AND mer.point_like_flag IS NULL
      AND mer.vis_det = 1
      AND mer.flux_vis_sersic > 0
      AND mer.spurious_flag = 0
      AND mer.det_quality_flag < 4
      AND cls.phz_gal_prob IS NOT NULL
      AND cls.phz_gal_prob >= 0.5
      AND cls.phz_gal_prob <= 1.0
      AND {active_release().sersic_flags_predicate('morph.sersic_visnir_flags')}
      AND morph.sersic_sersic_vis_axis_ratio > 0.05
      AND morph.sersic_sersic_vis_axis_ratio < 1.0
      AND morph.sersic_sersic_vis_index > 0.302
      AND morph.sersic_sersic_vis_index < 5.45
      AND morph.sersic_sersic_vis_radius
          < {twice_detection_semimajor_arcsec:.16g} * mer.semimajor_axis
      AND {_CIRCULARIZED_RADIUS} >= {Q1_GALAXY_RADIUS_MIN_ARCSEC:.16g}
      AND {_CIRCULARIZED_RADIUS} < {Q1_GALAXY_RADIUS_MAX_ARCSEC:.16g}
    """


def _grouped_query(
    columns: SizeColumns, size_bin: str, size_limits: str, bright: float, faint: float,
    binning: CountBinning,
) -> str:
    """ADQL of the galaxies between two magnitudes, grouped by magnitude bin and ``size_bin``."""
    release = active_release()
    magnitude_bin = (
        f"FLOOR(({float(Config.AB_ZP_UJY):.16g} - "
        "2.5 * LOG10(mer.flux_vis_2fwhm_aper) - "
        f"{binning.bright:.16g}) / {binning.width:.16g})"
    )
    return f"""
    SELECT
        {magnitude_bin} AS magnitude_bin,
        {size_bin} AS {columns.bin},
        COUNT(*) AS {columns.selected},
        SUM(cls.phz_gal_prob) AS {columns.expected}
    FROM {release.table('mer')} AS mer
    JOIN {release.table('phz_class')} AS cls
      ON mer.object_id = cls.object_id
    JOIN {release.table('morph')} AS morph
      ON mer.object_id = morph.object_id
    WHERE {release.footprint_predicate('mer')}
      AND {magnitude_range('flux_vis_2fwhm_aper', bright, faint)}{size_limits}
      {base_selection()}
    GROUP BY magnitude_bin, {columns.bin}
    """


def _radius_query(bright: float, faint: float, binning: CountBinning) -> str:
    log_min = math.log10(Q1_GALAXY_RADIUS_MIN_ARCSEC)
    log_width = (math.log10(Q1_GALAXY_RADIUS_MAX_ARCSEC) - log_min) / Q1_GALAXY_RADIUS_BIN_COUNT
    size_bin = f"FLOOR((LOG10({_CIRCULARIZED_RADIUS}) - ({log_min:.16g})) / {log_width:.16g})"
    return _grouped_query(RADIUS, size_bin, "", bright, faint, binning)


def _fwhm_query(bright: float, faint: float, binning: CountBinning) -> str:
    width = (Q1_GALAXY_FWHM_MAX_ARCSEC - Q1_GALAXY_FWHM_MIN_ARCSEC) / Q1_GALAXY_FWHM_BIN_COUNT
    size_bin = f"FLOOR((mer.fwhm - {Q1_GALAXY_FWHM_MIN_ARCSEC:.16g}) / {width:.16g})"
    size_limits = (f"\n      AND mer.fwhm >= {Q1_GALAXY_FWHM_MIN_ARCSEC:.16g}"
                   f"\n      AND mer.fwhm < {Q1_GALAXY_FWHM_MAX_ARCSEC:.16g}")
    return _grouped_query(FWHM, size_bin, size_limits, bright, faint, binning)


def _bin_index(value: float, name: str) -> int:
    index = int(round(value))
    if not math.isclose(value, index, abs_tol=1e-9):
        raise RuntimeError(f"Q1 {name} returned an invalid row")
    return index


def _answered_cells(
    rows: Iterable[Any], columns: SizeColumns, magnitude_bins: range, size_bins: int,
) -> dict[tuple[int, int], dict[str, Any]]:
    """The cells in one grouped answer; raises when a row is outside the queried bins or repeated."""
    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        magnitude, size = number(row, "magnitude_bin"), number(row, columns.bin)
        selected, expected = number(row, columns.selected), number(row, columns.expected)
        if magnitude is None or size is None:
            raise RuntimeError(f"Q1 {columns.name} returned an invalid bin")
        cell = _bin_index(magnitude, columns.name), _bin_index(size, columns.name)
        if (
            cell[0] not in magnitude_bins
            or not 0 <= cell[1] < size_bins
            or selected is None or selected < 0.0
            or (expected is not None and expected < 0.0)
        ):
            raise RuntimeError(f"Q1 {columns.name} returned an invalid row")
        if cell in cells:
            raise RuntimeError(f"Q1 {columns.name} duplicated a bin")
        cells[cell] = {
            "magnitude_bin": cell[0],
            columns.bin: cell[1],
            columns.selected: int(round(selected)),
            columns.expected: 0.0 if expected is None else expected,
        }
    return cells


def _magnitude_totals(radius: SizeHistogram, edges: np.ndarray) -> list[dict[str, Any]]:
    selected, expected = radius.totals(0, edges.size - 1)
    return [
        {
            "bin_index": index,
            "mag_lo": float(edges[index]),
            "mag_hi": float(edges[index + 1]),
            "selected_radii": int(selected[index]),
            "expected_radii": float(expected[index]),
        }
        for index in range(edges.size - 1)
    ]


def _size_totals(histogram: SizeHistogram) -> list[dict[str, Any]]:
    """Galaxies per size bin over all magnitudes; radius bins also hold their sky density."""
    columns, edges = histogram.columns, histogram.edges
    prefix = columns.bin.removesuffix("_bin")
    selected, expected = histogram.totals(1, edges.size - 1)
    bins = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        item = {
            "bin_index": index,
            f"{prefix}_lo_arcsec": float(low),
            f"{prefix}_hi_arcsec": float(high),
            columns.selected: int(selected[index]),
            columns.expected: float(expected[index]),
        }
        if columns is RADIUS:
            dex = math.log10(float(high) / float(low))
            item["density_arcmin2_dex"] = float(expected[index] / active_release().area_arcmin2 / dex)
        bins.append(item)
    return bins


def _definitions() -> dict[str, Any]:
    """What the histograms count and where the rows come from."""
    release = active_release()
    return {
        "release": release.name,
        "survey": release.survey,
        "fields": list(release.fields),
        "footprint_area_deg2": release.area_deg2,
        "footprint_area_arcmin2": release.area_arcmin2,
        "selection": (
            f"{release.footprint_text()}; VIS 2FWHM magnitude; "
            "VIS_DET = 1; positive "
            "VIS Sersic flux; POINT_LIKE_FLAG IS NULL; SPURIOUS_FLAG = "
            "0; DET_QUALITY_FLAG < 4; PHZ_GAL_PROB >= 0.5; "
            f"{release.sersic_flags_text()}; 0.05 < VIS Sersic q < 1; "
            "0.302 < VIS Sersic n < 5.45; VIS Sersic R_e,major < "
            "2 detection semimajor axes; 0.03 <= circularized VIS "
            "Sersic R_e < 10 arcsec"
        ),
        "radius_definition": (
            "circularized VIS Sersic effective radius: "
            "R_e,circ = R_e,major * sqrt(q)"
        ),
        "radius_adql_expression": _CIRCULARIZED_RADIUS,
        "fwhm_definition": (
            "MER catalogue FWHM in arcsec used by A-PHOT to define the "
            "1/2/3/4-FWHM-diameter apertures"
        ),
        "fwhm_selection": (
            f"{Q1_GALAXY_FWHM_MIN_ARCSEC:g} <= MER FWHM < "
            f"{Q1_GALAXY_FWHM_MAX_ARCSEC:g} arcsec"
        ),
        "catalogue_radius_unit": "arcsec",
        "detection_semimajor_axis_unit": "VIS pixels",
        "vis_pixel_scale_arcsec": float(Config.VIS_PIXEL_SCALE_ARCSEC),
        "archive_provider": "ESA Euclid Science Archive",
        "archive_environment": "PDR",
        "archive_access": "public anonymous-compatible TAP+",
        "archive_documentation": (
            "https://astroquery.readthedocs.io/en/latest/esa/euclid/"
            "euclid.html"
        ),
        "catalogue_tables": [release.table(kind) for kind in ("mer", "morph", "phz_class")],
        "selection_references": [
            "https://pubs.euclid-ec.org/public/coordinated_release/enia_etal.pdf",
            "https://pubs.euclid-ec.org/public/coordinated_release/quilley_etal.pdf",
        ],
        "acquisition": (
            "public-PDR-compatible grouped aggregate magnitude x "
            "circularized-log-radius and magnitude x MER-FWHM bins; no "
            "object rows and no random sky-position sampling"
        ),
    }


def radius_statistics_payload(
    radius: SizeHistogram, fwhm: SizeHistogram, *, magnitude_edges: np.ndarray, stride: float,
) -> dict[str, Any]:
    """The artifact that holds both histograms as far as they have been queried."""
    width = float(np.diff(magnitude_edges)[0])
    completed = radius.completed_queries + fwhm.completed_queries
    total = radius.total_queries + fwhm.total_queries
    return {
        "version": Q1_GALAXY_RADIUS_VERSION,
        "selection_version": Q1_GALAXY_RADIUS_SELECTION_VERSION,
        "kind": _KIND,
        **_definitions(),
        "bright": float(magnitude_edges[0]),
        "faint": float(magnitude_edges[-1]),
        "bin_width": width,
        "progressive_stride": stride,
        "stride_bins": int(round(stride / width)),
        "magnitude_edges": magnitude_edges.tolist(),
        "radius_edges_arcsec": radius.edges.tolist(),
        "fwhm_edges_arcsec": fwhm.edges.tolist(),
        "joint_bins": [radius.cells[cell] for cell in sorted(radius.cells)],
        "magnitude_fwhm_bins": [fwhm.cells[cell] for cell in sorted(fwhm.cells)],
        "magnitude_bins": _magnitude_totals(radius, magnitude_edges),
        "radius_bins": _size_totals(radius),
        "fwhm_bins": _size_totals(fwhm),
        "completed_radius_queries": radius.completed_queries,
        "total_radius_queries": radius.total_queries,
        "completed_fwhm_queries": fwhm.completed_queries,
        "total_fwhm_queries": fwhm.total_queries,
        "completed_queries": completed,
        "total_queries": total,
        "complete": completed == total,
    }


def query_q1_galaxy_radius_statistics(
    *,
    bright: float = Q1_GALAXY_MAG_BRIGHT,
    faint: float = Q1_GALAXY_MAG_FAINT,
    bin_width: float = Q1_GALAXY_MAG_BIN_WIDTH,
    progressive_stride: float = Q1_GALAXY_PROGRESSIVE_STRIDE,
    relogin: Relogin | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Query the radius histogram, then the FWHM histogram; save after every query.

    The parameters are those of
    :func:`euclid_polish_lab.population.survey.galaxy_counts.query_q1_galaxy_aperture_counts`. Returns the
    artifact in :func:`q1_galaxy_radius_statistics_path`.
    """
    binning = CountBinning(float(bright), float(faint), float(bin_width), float(progressive_stride))
    magnitude_edges = np.linspace(binning.bright, binning.faint, binning.count + 1)
    radius_starts = range(0, binning.count, Q1_GALAXY_RADIUS_MAG_BINS_PER_QUERY)
    fwhm_starts = range(0, binning.count, Q1_GALAXY_FWHM_MAG_BINS_PER_QUERY)
    histograms = {
        RADIUS: SizeHistogram(
            RADIUS,
            np.geomspace(Q1_GALAXY_RADIUS_MIN_ARCSEC, Q1_GALAXY_RADIUS_MAX_ARCSEC,
                         Q1_GALAXY_RADIUS_BIN_COUNT + 1),
            {}, 0, len(radius_starts)),
        FWHM: SizeHistogram(
            FWHM,
            np.linspace(Q1_GALAXY_FWHM_MIN_ARCSEC, Q1_GALAXY_FWHM_MAX_ARCSEC,
                        Q1_GALAXY_FWHM_BIN_COUNT + 1),
            {}, 0, len(fwhm_starts)),
    }
    total = len(radius_starts) + len(fwhm_starts)
    tell = progress or (lambda _done, _total, _label: None)
    payload: dict[str, Any] = {}
    done = 0
    with _QUERY_LOCK:
        for columns, starts, query in (
                (RADIUS, radius_starts, _radius_query), (FWHM, fwhm_starts, _fwhm_query)):
            for start in starts:
                bins = range(start, min(start + starts.step, binning.count))
                low, high = float(magnitude_edges[bins.start]), float(magnitude_edges[bins.stop])
                tell(done, total, f"{columns.step} · {low:g} <= VIS 2FWHM < {high:g}")
                histogram = histograms[columns]
                cells = _answered_cells(query_table(query(low, high, binning), "radius", relogin),
                                        columns, bins, histogram.edges.size - 1)
                histograms[columns] = replace(histogram, cells={**histogram.cells, **cells},
                                              completed_queries=histogram.completed_queries + 1)
                payload = radius_statistics_payload(
                    histograms[RADIUS], histograms[FWHM],
                    magnitude_edges=magnitude_edges, stride=binning.stride)
                write_artifact(q1_galaxy_radius_statistics_path(), payload)
                done += 1
        tell(total, total, "Q1 joint radius and MER-aperture-FWHM histograms cached")
        return payload


def _edges_are_valid(edges: np.ndarray, *, positive: bool) -> bool:
    return bool(
        edges.size >= 2
        and np.all(np.isfinite(edges))
        and np.all(np.diff(edges) > 0.0)
        and (not positive or np.all(edges > 0.0))
    )


def _check_saved_cells(
    items: Iterable[dict[str, Any]], columns: SizeColumns, magnitude_bins: int, size_bins: int,
) -> None:
    """Raise ``ValueError`` when a saved cell is damaged, out of range or repeated."""
    seen: set[tuple[int, int]] = set()
    for item in items:
        try:
            cell = int(item["magnitude_bin"]), int(item[columns.bin])
            selected = int(item[columns.selected])
            expected = float(item[columns.expected])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Q1 {columns.name} is malformed") from exc
        if (
            cell in seen
            or not 0 <= cell[0] < magnitude_bins
            or not 0 <= cell[1] < size_bins
            or selected < 0
            or not math.isfinite(expected)
            or expected < 0.0
        ):
            raise ValueError(f"Q1 {columns.name} is malformed")
        seen.add(cell)


def read_q1_galaxy_radius_statistics() -> dict[str, Any]:
    """Read and check the saved histograms; ``ValueError`` when absent, unfinished, outdated or damaged."""
    try:
        payload = json.loads(q1_galaxy_radius_statistics_path().read_text())
        magnitude_edges = np.asarray(payload["magnitude_edges"], dtype=np.float64)
        radius_edges = np.asarray(payload["radius_edges_arcsec"], dtype=np.float64)
        fwhm_edges = np.asarray(payload["fwhm_edges_arcsec"], dtype=np.float64)
        joint_bins, magnitude_fwhm_bins = payload["joint_bins"], payload["magnitude_fwhm_bins"]
        lengths = [len(payload[key]) for key in ("magnitude_bins", "radius_bins", "fwhm_bins")]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Query Q1 aggregate Sersic-radius statistics first") from exc
    if (
        payload.get("version") != Q1_GALAXY_RADIUS_VERSION
        or payload.get("selection_version") != Q1_GALAXY_RADIUS_SELECTION_VERSION
        or payload.get("kind") != _KIND
        or not _edges_are_valid(magnitude_edges, positive=False)
        or not _edges_are_valid(radius_edges, positive=True)
        or not _edges_are_valid(fwhm_edges, positive=True)
        or lengths != [magnitude_edges.size - 1, radius_edges.size - 1, fwhm_edges.size - 1]
        or int(payload.get("completed_queries", -1)) != int(payload.get("total_queries", -2))
        or not payload.get("complete")
    ):
        raise ValueError("Q1 aggregate Sersic-radius cache is stale or malformed")
    _check_saved_cells(joint_bins, RADIUS, magnitude_edges.size - 1, radius_edges.size - 1)
    _check_saved_cells(magnitude_fwhm_bins, FWHM, magnitude_edges.size - 1, fwhm_edges.size - 1)
    return payload
