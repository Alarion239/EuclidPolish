"""Counts of PHZ galaxies per VIS magnitude in the four MER apertures, over the whole release footprint."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.io.checksums import file_sha256
from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish_lab.population.archive import (
    Progress,
    Relogin,
    magnitude_range,
    number,
    query_row,
    write_artifact,
)
from euclid_polish_lab.population.survey.straight_region import fit_straight_region
from euclid_polish_lab.sky.observation.calibration_release import (
    active_release,
    population_dir,
)

Q1_GALAXY_COUNT_VERSION = 3
Q1_GALAXY_FIT_VERSION = 2
Q1_GALAXY_SELECTION_VERSION = 2
Q1_GALAXY_MAG_BRIGHT = 14.0
Q1_GALAXY_MAG_FAINT = 28.0
Q1_GALAXY_LAW_FAINT = 29.0
Q1_GALAXY_MAG_BIN_WIDTH = 0.1
Q1_GALAXY_PROGRESSIVE_STRIDE = 0.5

#: One query of the counts at a time: every finished bin rewrites the same file.
_QUERY_LOCK = threading.Lock()

#: key: (MER flux column, label, estimator)
Q1_VIS_APERTURES = {
    "f1": ("flux_vis_1fwhm_aper", "VIS · 1 FWHM", "1-FWHM diameter aperture"),
    "f2": ("flux_vis_2fwhm_aper", "VIS · 2 FWHM", "2-FWHM diameter aperture"),
    "f3": ("flux_vis_3fwhm_aper", "VIS · 3 FWHM", "3-FWHM diameter aperture"),
    "f4": ("flux_vis_4fwhm_aper", "VIS · 4 FWHM", "4-FWHM diameter aperture"),
}

#: The finished bins, by aperture key and bin index.
CountBins = dict[tuple[str, int], dict[str, Any]]


def q1_galaxy_counts_path() -> Path:
    """File of the counts."""
    return population_dir() / "q1_galaxy_aperture_counts.json"


def q1_galaxy_fit_path() -> Path:
    """File of the straight line fitted to the counts."""
    return population_dir() / "q1_galaxy_aperture_fit.json"


@dataclass(frozen=True)
class CountBinning:
    """The magnitude bins and the order of their queries.

    The bins are queried in phases, every ``stride_bins``-th bin first, so an interrupted run already covers
    the whole magnitude range.
    """

    bright: float
    faint: float
    width: float
    stride: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.bright) and math.isfinite(self.faint) and self.faint > self.bright):
            raise ValueError("Q1 galaxy magnitude limits must be finite and ordered")
        if not math.isfinite(self.width) or self.width <= 0.0:
            raise ValueError("Q1 galaxy magnitude-bin width must be positive")
        if not math.isfinite(self.stride) or self.stride < self.width:
            raise ValueError("Q1 galaxy progressive stride must be at least one bin wide")
        if self.count <= 0 or not math.isclose(
                self.bright + self.count * self.width, self.faint, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Q1 galaxy magnitude range must be divisible by bin width")
        if not math.isclose(self.stride_bins * self.width, self.stride, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Q1 galaxy progressive stride must be divisible by bin width")

    @property
    def count(self) -> int:
        """Number of bins."""
        return int(round((self.faint - self.bright) / self.width))

    @property
    def stride_bins(self) -> int:
        """Number of bins in one stride."""
        return int(round(self.stride / self.width))

    @property
    def phases(self) -> int:
        """Number of passes over the range."""
        return min(self.stride_bins, self.count)

    @property
    def edges(self) -> list[float]:
        """The bin edges."""
        return [self.bright + index * self.width for index in range(self.count + 1)]

    def phase_bins(self, phase: int) -> range:
        """The bins of one pass."""
        return range(phase, self.count, self.stride_bins)

    def index_of(self, item: dict[str, Any]) -> int | None:
        """The index of a saved bin, or ``None`` when its edges are not edges of this binning."""
        low, high = float(item["mag_lo"]), float(item["mag_hi"])
        index = int(round((low - self.bright) / self.width))
        edges = self.edges
        if not 0 <= index < self.count:
            return None
        same = (math.isclose(edges[index], low, rel_tol=0.0, abs_tol=1e-9)
                and math.isclose(edges[index + 1], high, rel_tol=0.0, abs_tol=1e-9))
        return index if same else None


def aperture_bin_query(column: str, lower: float, upper: float) -> str:
    """ADQL of the PHZ-weighted galaxy count of one magnitude bin in one aperture."""
    release = active_release()
    return f"""
    SELECT
        COUNT(*) AS selected_galaxies,
        SUM(cls.phz_gal_prob) AS expected_galaxies,
        SUM(cls.phz_gal_prob * (1.0 - cls.phz_gal_prob))
            AS classification_variance
    FROM {release.table('mer')} AS mer
    JOIN {release.table('phz_class')} AS cls
      ON mer.object_id = cls.object_id
    WHERE {release.footprint_predicate('mer')}
      AND {magnitude_range(column, lower, upper)}
      AND mer.point_like_flag IS NULL
      AND cls.phz_gal_prob IS NOT NULL
      AND cls.phz_gal_prob >= 0.5
      AND cls.phz_gal_prob <= 1.0
    """


def _saved_bins(binning: CountBinning) -> CountBins:
    """The bins of an earlier run that this run can keep."""
    try:
        saved = read_q1_galaxy_aperture_counts()
    except ValueError:
        return {}
    if not (
        math.isclose(float(saved["bright"]), binning.bright, abs_tol=1e-9)
        and math.isclose(float(saved["bin_width"]), binning.width, abs_tol=1e-9)
        and int(saved.get("stride_bins") or 0) == binning.stride_bins
    ):
        return {}
    bins: CountBins = {}
    for key, aperture in saved["apertures"].items():
        for item in aperture["bins"]:
            index = binning.index_of(item)
            if index is not None:
                bins[key, index] = {**item, "bin_index": index}
    return bins


def _counted_bin(
    column: str, binning: CountBinning, index: int, phase: int, relogin: Relogin | None,
) -> dict[str, Any]:
    """Query one bin of one aperture."""
    low, high = binning.edges[index], binning.edges[index + 1]
    row = query_row(aperture_bin_query(column, low, high), "galaxy-count", relogin)
    selected = number(row, "selected_galaxies")
    if selected is None or selected < 0.0:
        raise RuntimeError("Q1 galaxy query returned an invalid row count")
    # The archive's SUM over no rows is NULL.
    expected = number(row, "expected_galaxies") or 0.0
    variance = number(row, "classification_variance") or 0.0
    if expected < 0.0 or variance < 0.0:
        raise RuntimeError("Q1 galaxy query returned invalid PHZ probabilities")
    count, area = int(selected), active_release().area_arcmin2
    return {
        "bin_index": index,
        "phase": phase,
        "mag_lo": low,
        "mag_hi": high,
        "selected_galaxies": count,
        "expected_galaxies": expected,
        "classification_variance": variance,
        "density_arcmin2_mag": expected / area / binning.width,
        "classification_sigma_arcmin2_mag": math.sqrt(variance) / area / binning.width,
        "poisson_sigma_arcmin2_mag": math.sqrt(count) / area / binning.width,
    }


def _aperture_payload(key: str, binning: CountBinning, finished: CountBins) -> dict[str, Any]:
    column, label, estimator = Q1_VIS_APERTURES[key]
    bins = [finished[key, index] for index in range(binning.count) if (key, index) in finished]
    return {
        "label": label,
        "flux_field": f"MER {column.upper()}",
        "estimator": estimator,
        "bins": bins,
        "queried_bins": len(bins),
        "selected_galaxies": int(sum(item["selected_galaxies"] for item in bins)),
        "expected_galaxies": float(sum(item["expected_galaxies"] for item in bins)),
    }


def _counts_payload(binning: CountBinning, finished: CountBins) -> dict[str, Any]:
    """The artifact that holds the finished bins."""
    release = active_release()
    apertures = {key: _aperture_payload(key, binning, finished) for key in Q1_VIS_APERTURES}
    total = binning.count * len(Q1_VIS_APERTURES)
    phases_completed = sum(
        all((key, index) in finished for index in binning.phase_bins(phase) for key in Q1_VIS_APERTURES)
        for phase in range(binning.phases)
    )
    return {
        "version": Q1_GALAXY_COUNT_VERSION,
        "selection_version": Q1_GALAXY_SELECTION_VERSION,
        "release": release.name,
        "survey": release.survey,
        "fields": list(release.fields),
        "footprint_area_deg2": release.area_deg2,
        "footprint_area_arcmin2": release.area_arcmin2,
        "magnitude_system": "AB",
        "bright": binning.bright,
        "faint": binning.faint,
        "bin_width": binning.width,
        "progressive_stride": binning.stride,
        "stride_bins": binning.stride_bins,
        "phase_count": binning.phases,
        "phases_completed": phases_completed,
        "edges": binning.edges,
        "selection": (
            f"{release.footprint_text()}; POINT_LIKE_FLAG IS NULL; "
            "PHZ_GAL_PROB >= 0.5; positive flux in the aperture being "
            "binned; no additional MER quality cut"
        ),
        "count_definition": "sum of PHZ_GAL_PROB among non-point-like PHZ galaxies",
        "apertures": apertures,
        "query_count": len(finished),
        "completed_queries": len(finished),
        "total_queries": total,
        "complete": len(finished) == total,
        "fit_ready": any(aperture["queried_bins"] >= 4 for aperture in apertures.values()),
    }


def query_q1_galaxy_aperture_counts(
    *,
    bright: float = Q1_GALAXY_MAG_BRIGHT,
    faint: float = Q1_GALAXY_MAG_FAINT,
    bin_width: float = Q1_GALAXY_MAG_BIN_WIDTH,
    progressive_stride: float = Q1_GALAXY_PROGRESSIVE_STRIDE,
    relogin: Relogin | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Query the galaxy counts of every magnitude bin and aperture; save after each one.

    Bins that an earlier run with the same binning saved are not queried again.

    Parameters
    ----------
    bright, faint : float
        Limits of the VIS AB magnitude.
    bin_width, progressive_stride : float
        Width of a bin, and the distance between the bins of one pass, in magnitudes.
    relogin : callable, optional
        Signs in again after a refused query.
    progress : callable, optional
        Told the finished queries, all queries and the current step.

    Returns
    -------
    dict
        The artifact in :func:`q1_galaxy_counts_path`.
    """
    binning = CountBinning(float(bright), float(faint), float(bin_width), float(progressive_stride))
    total = binning.count * len(Q1_VIS_APERTURES)
    tell = progress or (lambda _done, _total, _label: None)
    with _QUERY_LOCK:
        finished = _saved_bins(binning)
        payload = _counts_payload(binning, finished)
        if finished:
            tell(len(finished), total, f"resume {len(finished)}/{total} cached MER + PHZ counts")
        for phase in range(binning.phases):
            for index in binning.phase_bins(phase):
                low, high = binning.edges[index], binning.edges[index + 1]
                for key, (column, label, _estimator) in Q1_VIS_APERTURES.items():
                    if (key, index) in finished:
                        continue
                    tell(len(finished), total,
                         f"phase {phase + 1}/{binning.phases} · {label} · {low:g} <= VIS < {high:g}")
                    finished[key, index] = _counted_bin(column, binning, index, phase, relogin)
                    payload = _counts_payload(binning, finished)
                    write_artifact(q1_galaxy_counts_path(), payload)
                    tell(len(finished), total, f"cached {len(finished)}/{total} MER + PHZ counts")
        tell(total, total, "Q1 MER + PHZ aperture counts cached")
        return payload


def _valid_bin_count(aperture: dict[str, Any], bin_count: int) -> int:
    """Number of bins of a saved aperture; raises when an index is repeated or out of range."""
    indices = [int(item.get("bin_index", -1)) for item in aperture.get("bins", [])]
    if len(indices) != len(set(indices)) or any(not 0 <= index < bin_count for index in indices):
        raise ValueError("Q1 galaxy aperture-count cache is malformed")
    return len(indices)


def read_q1_galaxy_aperture_counts() -> dict[str, Any]:
    """Read and check the saved counts; ``ValueError`` when they are absent, outdated or damaged."""
    try:
        payload = json.loads(q1_galaxy_counts_path().read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Query Q1 galaxy aperture counts first") from exc
    try:
        edges = np.asarray(payload["edges"], dtype=np.float64)
        apertures = payload["apertures"]
        area = float(payload["footprint_area_arcmin2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Q1 galaxy aperture-count cache is malformed") from exc
    if (
        payload.get("version") != Q1_GALAXY_COUNT_VERSION
        or payload.get("selection_version") != Q1_GALAXY_SELECTION_VERSION
        or not np.all(np.isfinite(edges))
        or edges.size < 2
        or area <= 0.0
        or set(apertures) != set(Q1_VIS_APERTURES)
    ):
        raise ValueError("Q1 galaxy aperture-count cache is stale or malformed")
    completed = sum(_valid_bin_count(aperture, edges.size - 1) for aperture in apertures.values())
    if completed != int(payload.get("completed_queries", -1)):
        raise ValueError("Q1 galaxy aperture-count cache is malformed")
    return payload


def _fitted_law(payload: dict[str, Any]) -> tuple[StraightMagnitudeLaw, int, int]:
    """The straight line through the 2-FWHM counts, and the first and end index of the fitted bins."""
    bins = payload["apertures"]["f2"]["bins"]
    centers = np.asarray(
        [0.5 * (float(item["mag_lo"]) + float(item["mag_hi"])) for item in bins], dtype=np.float64)
    density = np.asarray([float(item["density_arcmin2_mag"]) for item in bins], dtype=np.float64)
    area, width = float(payload["footprint_area_arcmin2"]), float(payload["bin_width"])
    sigma = np.asarray([
        math.sqrt(
            max(float(item["selected_galaxies"]), 0.0) + max(float(item["classification_variance"]), 0.0)
        ) / area / width
        for item in bins
    ], dtype=np.float64)
    region = fit_straight_region(
        centers, density, sigma, minimum_span_mag=4.0, minimum_r_squared=0.998)
    covariance = region.covariance
    law = StraightMagnitudeLaw(
        slope=region.slope,
        intercept=region.intercept,
        mag_bright=Q1_GALAXY_MAG_BRIGHT,
        mag_faint=Q1_GALAXY_LAW_FAINT,
        fit_bright=float(centers[region.start]),
        fit_faint=float(centers[region.stop - 1]),
        covariance=(
            (float(covariance[0][0]), float(covariance[0][1])),
            (float(covariance[1][0]), float(covariance[1][1])),
        ),
        r_squared=region.r_squared,
        rms_log10_density=region.rms,
        source=f"Euclid {active_release().name.upper()} MER FLUX_VIS_2FWHM_APER + PHZ_GAL_PROB",
    )
    return law, region.start, region.stop


def fit_q1_galaxy_aperture_counts() -> dict[str, Any]:
    """Fit a straight line to the logarithm of the saved 2-FWHM counts, and save it.

    The counts say nothing about redshift, size, mass or the response of the generator, so neither does the
    fit.
    """
    payload = read_q1_galaxy_aperture_counts()
    aperture = payload["apertures"]["f2"]
    law, start, stop = _fitted_law(payload)
    grid = np.linspace(Q1_GALAXY_MAG_BRIGHT, Q1_GALAXY_LAW_FAINT, 301)
    fitted = {
        "version": Q1_GALAXY_FIT_VERSION,
        "kind": "q1_mer_phz_aperture_density_fit",
        "source_counts_sha256": file_sha256(q1_galaxy_counts_path()),
        "bin_width": float(payload["bin_width"]),
        "footprint_area_deg2": float(payload["footprint_area_deg2"]),
        "method": (
            "widest consecutive positive-count window spanning at least 4 mag "
            "with inverse-variance weighted R^2 >= 0.998; one straight line "
            "in log10 differential density, evaluated over VIS 14-29"
        ),
        "scope": (
            "apparent-brightness aperture curves only; no cone catalogue, "
            "redshift, radius, stellar-mass, or generator-response fit"
        ),
        "apertures": {"f2": {
            "label": aperture["label"],
            "estimator": aperture["estimator"],
            "law": law.to_payload(),
            "x": grid.tolist(),
            "density": law.density(grid).tolist(),
            "input_bins": int(stop - start),
            "fit_bin_start": int(start),
            "fit_bin_stop": int(stop),
            "extrapolated_faint_interval": [float(payload["faint"]), Q1_GALAXY_LAW_FAINT],
        }},
    }
    write_artifact(q1_galaxy_fit_path(), fitted)
    return fitted


def read_q1_galaxy_aperture_fit() -> dict[str, Any]:
    """Read the saved line; ``ValueError`` when it is absent, damaged or fitted to other counts."""
    try:
        payload = json.loads(q1_galaxy_fit_path().read_text())
        counts_sha256 = file_sha256(q1_galaxy_counts_path())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Fit the cached Q1 aperture counts first") from exc
    if (
        payload.get("version") != Q1_GALAXY_FIT_VERSION
        or payload.get("source_counts_sha256") != counts_sha256
        or not isinstance(payload.get("apertures"), dict)
        or not payload["apertures"]
    ):
        raise ValueError("Q1 aperture-count fit is stale or malformed")
    for curve in payload["apertures"].values():
        x = np.asarray(curve.get("x", []), dtype=np.float64)
        density = np.asarray(curve.get("density", []), dtype=np.float64)
        if (
            x.size < 2
            or x.shape != density.shape
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(density) & (density > 0.0))
        ):
            raise ValueError("Q1 aperture-count fit is stale or malformed")
        StraightMagnitudeLaw.from_payload(curve.get("law") or {})
    return payload
