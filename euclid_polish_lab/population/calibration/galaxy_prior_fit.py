"""Fit of the Euclid brightness, radius and aperture-FWHM laws of the galaxy prior to binned Q1 counts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from euclid_polish.sky.generation.priors.euclid_galaxy_prior import (
    APERTURE_FWHM_MODEL_VERSION,
    BRIGHT_BRIDGE_JOIN_MAGNITUDES,
    RADIUS_MODEL_VERSION,
    ConditionalApertureFWHMDistribution,
    ConditionalRadiusLaw,
)
from euclid_polish.sky.generation.priors.magnitude_law import (
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    StraightMagnitudeLaw,
)

RADIUS_PIVOT_MAG = 23.0
RADIUS_FIT_MIN_SELECTED_PER_MAG_BIN = 20
RADIUS_FIT_EFFECTIVE_WEIGHT_CAP = 1000.0
RADIUS_FIT_FAINT_MAGNITUDE = 25.5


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
