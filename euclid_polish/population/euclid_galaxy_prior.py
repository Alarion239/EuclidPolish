"""Euclid VIS brightness/radius prior laws for the joint galaxy artifact.

Redshift left this model in v15: synthetic galaxy colours come from the
empirical conditional colour+SFR forest
(:mod:`euclid_polish.population.conditional_color_sfr`) instead of a
per-galaxy redshift draw, so the conditional PHZ redshift distribution that
lived here through v14 was deleted with the version bump.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import product
from typing import cast

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from euclid_polish.population.magnitude_law import (
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    StraightMagnitudeLaw,
)

JOINT_EUCLID_GALAXY_VERSION = 15
JOINT_EUCLID_GALAXY_KIND = (
    "euclid_vis2fwhm_circularized_sersic_re_joint"
)
RADIUS_MODEL_VERSION = 5
APERTURE_FWHM_MODEL_VERSION = 1
RADIUS_PIVOT_MAG = 23.0
RADIUS_FIT_MIN_SELECTED_PER_MAG_BIN = 20
RADIUS_FIT_EFFECTIVE_WEIGHT_CAP = 1000.0
RADIUS_FIT_FAINT_MAGNITUDE = 25.5
BRIGHT_BRIDGE_JOIN_MAGNITUDES = (16.4, 19.0, 20.9)

type _Covariance2x2 = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class _BrightCounts:
    """Galaxy counts in consecutive magnitude bins over a footprint."""

    lower: np.ndarray
    upper: np.ndarray
    expected: np.ndarray
    area_arcmin2: float

    @classmethod
    def over_bridge(cls, bins: list[dict], *, area_arcmin2: float, mag_bright: float) -> _BrightCounts:
        """The bins from ``mag_bright`` to the faint end of the bridge."""
        if not bins:
            raise ValueError("Q1 bright-count bins are required")
        try:
            lower, upper, expected = (
                np.asarray([float(item[key]) for item in bins], dtype=np.float64)
                for key in ("mag_lo", "mag_hi", "expected_galaxies")
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Q1 bright-count bins are malformed") from exc
        bridge_end = BRIGHT_BRIDGE_JOIN_MAGNITUDES[-1] - 1e-10
        if (
            lower.size < 30
            or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or not np.all(np.isfinite(expected) & (expected >= 0.0))
            or not np.all(upper > lower)
            or not np.allclose(lower[1:], upper[:-1], atol=1e-10, rtol=0.0)
            or not np.isclose(lower[0], mag_bright)
            or upper[-1] < bridge_end
            or not np.isfinite(area_arcmin2)
            or area_arcmin2 <= 0.0
        ):
            raise ValueError("Q1 bright-count bins are malformed")
        in_bridge = lower < bridge_end
        counts = cls(lower[in_bridge], upper[in_bridge], expected[in_bridge], area_arcmin2)
        if counts.lower.size < 30 or counts.upper[-1] < bridge_end:
            raise ValueError("Q1 bright-count bins do not cover the bridge")
        return counts

    def modeled(self, law: ContinuousBrightBridgeFaintCappedMagnitudeLaw) -> np.ndarray:
        """The counts that ``law`` predicts in each bin."""
        return self.area_arcmin2 * np.asarray([
            law.mass_before_break(lo, hi) for lo, hi in zip(self.lower, self.upper, strict=True)
        ], dtype=np.float64)

    def deviance(self, modeled: np.ndarray) -> float:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.where(
                self.expected > 0.0,
                np.log(self.expected / np.maximum(modeled, 1e-300)),
                0.0,
            )
        return float(2.0 * np.sum(modeled - self.expected + self.expected * log_ratio))


#: Bounds and starting points of the three bridge slopes, bright to faint.
_BRIDGE_SLOPE_BOUNDS = ((0.05, 3.0), (0.01, 1.0), (0.05, 1.0))
_BRIDGE_SLOPE_STARTS = ((1.0, 1.5, 2.0), (0.2, 0.35), (0.4, 0.6))


def _best_bridge_slopes(objective: Callable[[np.ndarray], float]) -> tuple[float, float, float]:
    """Minimize from every starting point and keep the best converged fit."""
    fits = [
        minimize(
            objective, np.asarray(start), method="L-BFGS-B", bounds=_BRIDGE_SLOPE_BOUNDS,
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 3000},
        )
        for start in product(*_BRIDGE_SLOPE_STARTS)
    ]
    best = min(
        [fit for fit in fits if fit.success] or fits,
        key=lambda fit: float(fit.fun),
    )
    if not best.success or not np.all(np.isfinite(best.x)):
        raise ValueError(f"Continuous bright-count fit failed: {best.message}")
    return float(best.x[0]), float(best.x[1]), float(best.x[2])


def fit_continuous_generation_magnitude_law(
    fitted_law: StraightMagnitudeLaw,
    bright_bins: list[dict],
    *,
    footprint_area_arcmin2: float,
    density_cap_arcmin2_mag: float,
) -> tuple[
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    dict[str, float | int | list[float]],
]:
    """Fit a three-slope continuous bridge into the trusted main Q1 law.

    The very bright 0.1-mag bins contain only a handful of objects, so they
    are not retained as independent generation parameters.  Three log-linear
    slopes cover fixed, interpretable intervals ending at VIS 16.4, 19.0, and
    20.9, then join the well-measured main line continuously.  Bin-integrated
    Poisson deviance includes empty bins through their finite modeled-count
    penalty and therefore needs no logarithmic pseudo-count.  The caller
    supplies the faint cap from the observed Q1 differential-count peak so
    this law cannot silently extrapolate to a fixed project-wide ceiling.
    """
    density_cap = float(density_cap_arcmin2_mag)
    if not np.isfinite(density_cap) or density_cap <= 0.0:
        raise ValueError(f"The faint density cap must be positive, got {density_cap}")
    counts = _BrightCounts.over_bridge(
        bright_bins, area_arcmin2=float(footprint_area_arcmin2), mag_bright=fitted_law.mag_bright)

    def bridge(slopes: tuple[float, float, float]) -> ContinuousBrightBridgeFaintCappedMagnitudeLaw:
        return ContinuousBrightBridgeFaintCappedMagnitudeLaw(
            straight_law=fitted_law,
            bright_slopes=slopes,
            bright_join_magnitudes=BRIGHT_BRIDGE_JOIN_MAGNITUDES,
            density_cap_arcmin2_mag=density_cap,
        )

    def objective(parameters: np.ndarray) -> float:
        modeled = counts.modeled(
            bridge((float(parameters[0]), float(parameters[1]), float(parameters[2]))))
        return float(np.sum(
            modeled - counts.expected * np.log(np.maximum(modeled, 1e-300))
        ))

    law = bridge(_best_bridge_slopes(objective))
    deviance = counts.deviance(counts.modeled(law))
    bin_count = int(counts.lower.size)
    return law, {
        "bright_fit_bin_count": bin_count,
        "bright_fit_zero_bin_count": int(np.sum(counts.expected <= 0.0)),
        "bright_fit_expected_galaxies": float(np.sum(counts.expected)),
        "bright_fit_poisson_deviance": deviance,
        "bright_fit_deviance_per_bin": deviance / float(bin_count),
        "bright_fit_parameter_count": 3,
        "bright_bridge_join_magnitudes": list(BRIGHT_BRIDGE_JOIN_MAGNITUDES),
        "bright_bridge_slopes": list(law.bright_slopes),
    }


@dataclass(frozen=True)
class ConditionalRadiusLaw:
    """Current bounded conditional law for circularized Euclid Sersic radius."""

    version: int
    pivot_mag: float
    intercept_log10_arcsec: float
    slope_log10_arcsec_per_mag: float
    scatter_dex: float
    log_radius_min: float
    log_radius_max: float
    fitted_rows: int
    clipped_rows: int
    weighted_rows: float
    residual_rms_dex: float
    r_squared: float
    covariance: tuple[tuple[float, float], tuple[float, float]]
    selection: str
    fit_min_selected_per_magnitude_bin: int
    fit_effective_weight_cap: float
    fit_faint_magnitude: float

    @classmethod
    def from_payload(cls, payload: dict) -> ConditionalRadiusLaw:
        """Load the current radius law, ignoring any surplus payload keys."""
        try:
            covariance = tuple(
                tuple(float(item) for item in row)
                for row in payload["covariance"]
            )
            law = cls(
                version=int(payload["version"]),
                pivot_mag=float(payload["pivot_mag"]),
                intercept_log10_arcsec=float(
                    payload["intercept_log10_arcsec"]
                ),
                slope_log10_arcsec_per_mag=float(
                    payload["slope_log10_arcsec_per_mag"]
                ),
                scatter_dex=float(payload["scatter_dex"]),
                log_radius_min=float(payload["log_radius_min"]),
                log_radius_max=float(payload["log_radius_max"]),
                fitted_rows=int(payload["fitted_rows"]),
                clipped_rows=int(payload["clipped_rows"]),
                weighted_rows=float(payload["weighted_rows"]),
                residual_rms_dex=float(payload["residual_rms_dex"]),
                r_squared=float(payload["r_squared"]),
                covariance=cast(_Covariance2x2, covariance),
                selection=str(payload["selection"]),
                fit_min_selected_per_magnitude_bin=int(
                    payload["fit_min_selected_per_magnitude_bin"]
                ),
                fit_effective_weight_cap=float(
                    payload["fit_effective_weight_cap"]
                ),
                fit_faint_magnitude=float(payload["fit_faint_magnitude"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Euclid radius law payload is malformed") from exc
        covariance = np.asarray(law.covariance, dtype=np.float64)
        if not (
            law.version == RADIUS_MODEL_VERSION
            and np.isfinite(law.pivot_mag)
            and np.isfinite(law.intercept_log10_arcsec)
            and np.isfinite(law.slope_log10_arcsec_per_mag)
            and np.isfinite(law.scatter_dex)
            and law.scatter_dex > 0.0
            and np.isfinite(law.log_radius_min)
            and np.isfinite(law.log_radius_max)
            and law.log_radius_min < law.log_radius_max
            and law.fitted_rows >= 100
            and law.clipped_rows >= 0
            and np.isfinite(law.weighted_rows)
            and law.weighted_rows > 0.0
            and np.isfinite(law.residual_rms_dex)
            and law.residual_rms_dex >= 0.0
            and np.isfinite(law.r_squared)
            and covariance.shape == (2, 2)
            and np.all(np.isfinite(covariance))
            and bool(law.selection.strip())
            and law.fit_min_selected_per_magnitude_bin >= 1
            and law.fit_effective_weight_cap > 0.0
            and np.isfinite(law.fit_faint_magnitude)
        ):
            raise ValueError("Euclid radius law is invalid")
        return law

    def to_payload(self) -> dict:
        return asdict(self)

    def mean(self, magnitude: np.ndarray | float) -> np.ndarray:
        """Return the conditional mean log10 circularized radius."""
        values = np.asarray(magnitude, dtype=np.float64)
        return (
            self.intercept_log10_arcsec
            + self.slope_log10_arcsec_per_mag
            * (values - self.pivot_mag)
        )

    def bin_probability(
        self, magnitude: np.ndarray, log_radius_edges: np.ndarray,
    ) -> np.ndarray:
        """Return bounded conditional probability in each log-radius bin."""
        values = np.atleast_1d(np.asarray(magnitude, dtype=np.float64))
        edges = np.asarray(log_radius_edges, dtype=np.float64)
        mean = self.mean(values)
        upper = (edges[None, 1:] - mean[:, None]) / self.scatter_dex
        lower = (edges[None, :-1] - mean[:, None]) / self.scatter_dex
        probability = ndtr(upper) - ndtr(lower)
        return probability / np.sum(probability, axis=1, keepdims=True)


@dataclass(frozen=True)
class ConditionalApertureFWHMDistribution:
    """Empirical MER photometric FWHM distribution conditioned on brightness."""

    version: int
    magnitude_edges: tuple[float, ...]
    fwhm_edges_arcsec: tuple[float, ...]
    probability: tuple[tuple[float, ...], ...]
    source_magnitude_bin: tuple[int, ...]
    selection: str
    out_of_support_policy: str

    @classmethod
    def from_payload(
        cls, payload: dict,
    ) -> ConditionalApertureFWHMDistribution:
        try:
            distribution = cls(
                version=int(payload["version"]),
                magnitude_edges=tuple(
                    float(value) for value in payload["magnitude_edges"]
                ),
                fwhm_edges_arcsec=tuple(
                    float(value) for value in payload["fwhm_edges_arcsec"]
                ),
                probability=tuple(
                    tuple(float(value) for value in row)
                    for row in payload["probability"]
                ),
                source_magnitude_bin=tuple(
                    int(value) for value in payload["source_magnitude_bin"]
                ),
                selection=str(payload["selection"]),
                out_of_support_policy=str(payload["out_of_support_policy"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "MER aperture-FWHM distribution payload is malformed"
            ) from exc
        magnitude_edges = np.asarray(
            distribution.magnitude_edges, dtype=np.float64,
        )
        fwhm_edges = np.asarray(
            distribution.fwhm_edges_arcsec, dtype=np.float64,
        )
        probability = np.asarray(
            distribution.probability, dtype=np.float64,
        )
        source = np.asarray(
            distribution.source_magnitude_bin, dtype=np.int64,
        )
        expected_shape = (magnitude_edges.size - 1, fwhm_edges.size - 1)
        if not (
            distribution.version == APERTURE_FWHM_MODEL_VERSION
            and magnitude_edges.size >= 2
            and fwhm_edges.size >= 2
            and probability.shape == expected_shape
            and source.shape == (expected_shape[0],)
            and np.all(np.isfinite(magnitude_edges))
            and np.all(np.diff(magnitude_edges) > 0.0)
            and np.all(np.isfinite(fwhm_edges) & (fwhm_edges > 0.0))
            and np.all(np.diff(fwhm_edges) > 0.0)
            and np.all(np.isfinite(probability) & (probability >= 0.0))
            and np.allclose(
                np.sum(probability, axis=1), 1.0, rtol=0.0, atol=1e-10,
            )
            and np.all((source >= 0) & (source < expected_shape[0]))
            and bool(distribution.selection.strip())
            and distribution.out_of_support_policy
            == "nearest_observed_magnitude_bin"
        ):
            raise ValueError("MER aperture-FWHM distribution is invalid")
        return distribution

    def to_payload(self) -> dict:
        return asdict(self)

    @property
    def minimum_arcsec(self) -> float:
        return float(self.fwhm_edges_arcsec[0])

    @property
    def maximum_arcsec(self) -> float:
        return float(self.fwhm_edges_arcsec[-1])

    def _magnitude_bin(self, magnitude: float) -> int:
        value = float(magnitude)
        if not math.isfinite(value):
            raise ValueError("VIS 2FWHM magnitude must be finite")
        return int(np.clip(
            np.searchsorted(self.magnitude_edges, value, side="right") - 1,
            0,
            len(self.magnitude_edges) - 2,
        ))

    def sample(
        self, magnitude: float, rng: np.random.Generator,
    ) -> float:
        """Draw the MER FWHM paired with a sampled VIS-2FWHM magnitude."""
        magnitude_bin = self._magnitude_bin(magnitude)
        probability = np.asarray(
            self.probability[magnitude_bin], dtype=np.float64,
        )
        fwhm_bin = int(rng.choice(probability.size, p=probability))
        return float(rng.uniform(
            self.fwhm_edges_arcsec[fwhm_bin],
            self.fwhm_edges_arcsec[fwhm_bin + 1],
        ))

    def mean(self, magnitude: np.ndarray | float) -> np.ndarray:
        values = np.atleast_1d(np.asarray(magnitude, dtype=np.float64))
        if not np.all(np.isfinite(values)):
            raise ValueError("VIS 2FWHM magnitudes must be finite")
        indices = np.clip(
            np.searchsorted(self.magnitude_edges, values, side="right") - 1,
            0,
            len(self.magnitude_edges) - 2,
        )
        centres = 0.5 * (
            np.asarray(self.fwhm_edges_arcsec[:-1])
            + np.asarray(self.fwhm_edges_arcsec[1:])
        )
        probability = np.asarray(self.probability, dtype=np.float64)
        return probability[indices] @ centres


def fit_conditional_aperture_fwhm_distribution(
    magnitude_edges: np.ndarray,
    fwhm_edges_arcsec: np.ndarray,
    expected_counts: np.ndarray,
    *,
    selection: str,
) -> ConditionalApertureFWHMDistribution:
    """Normalize grouped Q1 magnitude-FWHM counts without breaking pairing."""
    mag_edges = np.asarray(magnitude_edges, dtype=np.float64)
    fwhm_edges = np.asarray(fwhm_edges_arcsec, dtype=np.float64)
    counts = np.asarray(expected_counts, dtype=np.float64)
    expected_shape = (mag_edges.size - 1, fwhm_edges.size - 1)
    if not (
        mag_edges.size >= 2
        and fwhm_edges.size >= 2
        and counts.shape == expected_shape
        and np.all(np.isfinite(mag_edges))
        and np.all(np.diff(mag_edges) > 0.0)
        and np.all(np.isfinite(fwhm_edges) & (fwhm_edges > 0.0))
        and np.all(np.diff(fwhm_edges) > 0.0)
        and np.all(np.isfinite(counts) & (counts >= 0.0))
        and bool(str(selection).strip())
    ):
        raise ValueError("MER aperture-FWHM fit inputs are malformed")
    weight = np.sum(counts, axis=1)
    populated = np.flatnonzero(weight > 0.0)
    if not populated.size or float(np.sum(weight)) <= 0.0:
        raise ValueError("MER aperture-FWHM histogram is empty")
    source = np.arange(weight.size, dtype=np.int64)
    for index in np.flatnonzero(weight <= 0.0):
        source[index] = int(populated[np.argmin(np.abs(populated - index))])
    probability = counts[source] / weight[source, None]
    return ConditionalApertureFWHMDistribution(
        version=APERTURE_FWHM_MODEL_VERSION,
        magnitude_edges=tuple(float(value) for value in mag_edges),
        fwhm_edges_arcsec=tuple(float(value) for value in fwhm_edges),
        probability=tuple(
            tuple(float(value) for value in row) for row in probability
        ),
        source_magnitude_bin=tuple(int(value) for value in source),
        selection=str(selection),
        out_of_support_policy="nearest_observed_magnitude_bin",
    )



@dataclass(frozen=True)
class _RadiusHistogram:
    """Weighted log-radius counts of the magnitude bins that enter the radius fit."""

    offset_mag: np.ndarray
    radius_edges: np.ndarray
    counts: np.ndarray
    effective_weight: np.ndarray
    selected_rows: int

    @classmethod
    def select(
        cls, magnitude_edges: np.ndarray, radius_edges: np.ndarray,
        selected: np.ndarray, expected: np.ndarray,
        *, minimum_selected_per_bin: int, effective_weight_cap: float, fit_faint_magnitude: float,
    ) -> _RadiusHistogram:
        """Keep the well-populated bins down to the faint limit."""
        shape = (magnitude_edges.size - 1, radius_edges.size - 1)
        if (
            magnitude_edges.ndim != 1
            or radius_edges.ndim != 1
            or min(shape) < 2
            or selected.shape != shape
            or expected.shape != shape
            or not np.all(np.isfinite(magnitude_edges))
            or not np.all(np.isfinite(radius_edges))
            or not np.all(np.diff(magnitude_edges) > 0.0)
            or not np.all(np.diff(radius_edges) > 0.0)
            or not np.all(np.isfinite(selected) & (selected >= 0.0))
            or not np.all(np.isfinite(expected) & (expected >= 0.0))
            or minimum_selected_per_bin < 1
            or not np.isfinite(effective_weight_cap)
            or effective_weight_cap <= 0.0
            or not np.isfinite(fit_faint_magnitude)
        ):
            raise ValueError("Linear binned radius-fit inputs are malformed")
        magnitude = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
        fitted = (
            (np.sum(selected, axis=1) >= minimum_selected_per_bin)
            & (np.sum(expected, axis=1) > 0.0)
            & (magnitude <= fit_faint_magnitude)
        )
        counts = expected[fitted]
        histogram = cls(
            offset_mag=magnitude[fitted] - RADIUS_PIVOT_MAG,
            radius_edges=radius_edges,
            counts=counts,
            effective_weight=np.minimum(np.sum(counts, axis=1), effective_weight_cap),
            selected_rows=int(round(float(np.sum(selected[fitted])))),
        )
        if histogram.offset_mag.size < 20 or histogram.selected_rows < 100 or histogram.total_weight <= 0.0:
            raise ValueError(
                "At least 20 populated magnitude bins and 100 bounded PHZ/MER "
                "Sersic radii are required"
            )
        return histogram

    @property
    def total_weight(self) -> float:
        return float(np.sum(self.counts))

    @property
    def effective_counts(self) -> np.ndarray:
        """The counts after the cap on the weight of one magnitude bin."""
        return self.counts * (self.effective_weight / np.sum(self.counts, axis=1))[:, None]

    @property
    def radius_center(self) -> np.ndarray:
        return 0.5 * (self.radius_edges[:-1] + self.radius_edges[1:])

    @property
    def mean_radius(self) -> np.ndarray:
        """Mean log radius of each magnitude bin."""
        return np.sum(
            self.counts * self.radius_center[None, :], axis=1,
        ) / np.sum(self.counts, axis=1)

    @property
    def weighted_design(self) -> np.ndarray:
        """Design matrix of a straight line, each row scaled by the root of its weight."""
        design = np.column_stack((np.ones_like(self.offset_mag), self.offset_mag))
        return design * np.sqrt(self.effective_weight)[:, None]

    def starting_point(self) -> np.ndarray:
        """Intercept, slope and log scatter from a weighted straight line through the bin means."""
        coefficients, *_ = np.linalg.lstsq(
            self.weighted_design,
            self.mean_radius * np.sqrt(self.effective_weight),
            rcond=None,
        )
        design = np.column_stack((np.ones_like(self.offset_mag), self.offset_mag))
        mean = design @ coefficients
        effective_counts = self.effective_counts
        scatter = float(np.sqrt(
            np.sum(
                effective_counts
                * np.square(self.radius_center[None, :] - mean[:, None])
            )
            / float(np.sum(effective_counts))
        ))
        return np.asarray([
            float(coefficients[0]),
            float(coefficients[1]),
            math.log(min(max(scatter, 0.05), 1.0)),
        ])

    def probabilities(self, parameters: np.ndarray) -> np.ndarray:
        """Probability of each radius bin under a Gaussian cut at the edges of the histogram."""
        intercept, slope, log_scatter = parameters
        scatter = math.exp(float(log_scatter))
        mean = intercept + slope * self.offset_mag
        upper = (self.radius_edges[None, 1:] - mean[:, None]) / scatter
        lower = (self.radius_edges[None, :-1] - mean[:, None]) / scatter
        probability = ndtr(upper) - ndtr(lower)
        return probability / np.maximum(
            np.sum(probability, axis=1, keepdims=True), 1e-300,
        )

    def fit(self) -> tuple[float, float, float]:
        """Maximum-likelihood intercept, slope and scatter."""
        effective_counts = self.effective_counts
        effective_total = float(np.sum(effective_counts))

        def objective(parameters: np.ndarray) -> float:
            probability = self.probabilities(parameters)
            return -float(
                np.sum(
                    effective_counts
                    * np.log(np.maximum(probability, 1e-300))
                )
                / effective_total
            )

        result = minimize(
            objective,
            self.starting_point(),
            method="L-BFGS-B",
            bounds=(
                (float(self.radius_edges[0] - 1.0), float(self.radius_edges[-1] + 1.0)),
                (-1.0, 1.0),
                (math.log(0.03), math.log(1.5)),
            ),
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 5000},
        )
        if not result.success or not np.all(np.isfinite(result.x)):
            raise ValueError(f"Linear conditional-radius fit failed: {result.message}")
        intercept, slope, log_scatter = (float(value) for value in result.x)
        return intercept, slope, math.exp(log_scatter)


def fit_linear_conditional_radius_law_from_binned_counts(
    magnitude_edges: np.ndarray,
    log_radius_edges: np.ndarray,
    selected_counts: np.ndarray,
    expected_counts: np.ndarray,
    *,
    minimum_selected_per_bin: int = RADIUS_FIT_MIN_SELECTED_PER_MAG_BIN,
    effective_weight_cap: float = RADIUS_FIT_EFFECTIVE_WEIGHT_CAP,
    fit_faint_magnitude: float = RADIUS_FIT_FAINT_MAGNITUDE,
) -> ConditionalRadiusLaw:
    """Fit one bounded Gaussian log-radius relation with no generated tail.

    The science-clean Q1 conditional means are almost exactly linear.  Each
    sufficiently populated magnitude bracket contributes at most
    ``effective_weight_cap`` to the likelihood, so the millions of faint
    measurements do not erase the sparse bright relation.  The distribution
    is integrated over the unchanged 0.03--10 arcsec support and has no
    separate broad component.
    """
    histogram = _RadiusHistogram.select(
        np.asarray(magnitude_edges, dtype=np.float64),
        np.asarray(log_radius_edges, dtype=np.float64),
        np.asarray(selected_counts, dtype=np.float64),
        np.asarray(expected_counts, dtype=np.float64),
        minimum_selected_per_bin=int(minimum_selected_per_bin),
        effective_weight_cap=float(effective_weight_cap),
        fit_faint_magnitude=float(fit_faint_magnitude),
    )
    intercept, slope, scatter = histogram.fit()

    weight = histogram.effective_weight
    row_mean = histogram.mean_radius
    residual = row_mean - (intercept + slope * histogram.offset_mag)
    centered = row_mean - float(np.average(row_mean, weights=weight))
    total = float(np.sum(weight * np.square(centered)))
    residual_total = float(np.sum(weight * np.square(residual)))
    # Two separate arrays: NumPy multiplies an array by its own transpose with another BLAS routine, and the
    # last digits of the covariance enter the fingerprint of the calibration.
    covariance = scatter**2 * np.linalg.pinv(histogram.weighted_design.T @ histogram.weighted_design)
    return ConditionalRadiusLaw(
        version=RADIUS_MODEL_VERSION,
        pivot_mag=RADIUS_PIVOT_MAG,
        intercept_log10_arcsec=intercept,
        slope_log10_arcsec_per_mag=slope,
        scatter_dex=scatter,
        log_radius_min=float(histogram.radius_edges[0]),
        log_radius_max=float(histogram.radius_edges[-1]),
        fitted_rows=histogram.selected_rows,
        clipped_rows=0,
        weighted_rows=histogram.total_weight,
        residual_rms_dex=float(np.sqrt(residual_total / float(np.sum(weight)))),
        r_squared=1.0 - residual_total / total if total > 0.0 else 0.0,
        covariance=(
            (float(covariance[0, 0]), float(covariance[0, 1])),
            (float(covariance[1, 0]), float(covariance[1, 1])),
        ),
        selection=(
            "bounded aggregate Q1 magnitude x log-radius bins; at least "
            f"{int(minimum_selected_per_bin)} selected radii per magnitude "
            f"bin; each magnitude bin capped at {effective_weight_cap:g} "
            f"effective PHZ weight; fit stops at VIS {fit_faint_magnitude:g}; "
            "straight truncated-Gaussian circularized Sersic radius with no "
            "generated broad tail; PHZ_GAL_PROB >= 0.5; literature-style "
            "MER quality and morphology-fit cuts; 0.03 <= circularized VIS "
            "Sersic R_e < 10 arcsec"
        ),
        fit_min_selected_per_magnitude_bin=int(minimum_selected_per_bin),
        fit_effective_weight_cap=float(effective_weight_cap),
        fit_faint_magnitude=float(fit_faint_magnitude),
    )


def joint_density_grid(
    magnitude_law: ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    radius_law: ConditionalRadiusLaw,
    *,
    magnitude_edges: np.ndarray | None = None,
    log_radius_edges: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return cell-integrated density for the simple Euclid joint law."""
    mag_edges = np.asarray(
        magnitude_edges
        if magnitude_edges is not None
        else np.linspace(magnitude_law.mag_bright, magnitude_law.mag_faint, 151),
        dtype=np.float64,
    )
    radius_edges = np.asarray(
        log_radius_edges
        if log_radius_edges is not None
        else np.linspace(radius_law.log_radius_min, radius_law.log_radius_max, 101),
        dtype=np.float64,
    )
    magnitude = 0.5 * (mag_edges[:-1] + mag_edges[1:])
    log_radius = 0.5 * (radius_edges[:-1] + radius_edges[1:])
    magnitude_density = magnitude_law.density(magnitude)
    probability = radius_law.bin_probability(magnitude, radius_edges)
    density = magnitude_density[:, None] * np.diff(mag_edges)[:, None] * probability
    return {
        "density": density,
        "magnitude": magnitude,
        "magnitude_edges": mag_edges,
        "log_radius": log_radius,
        "log_radius_edges": radius_edges,
    }
