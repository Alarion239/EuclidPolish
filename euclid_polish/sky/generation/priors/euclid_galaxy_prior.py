"""Euclid VIS brightness/radius prior laws for the joint galaxy artifact.

The laws hold no redshift, because a synthetic galaxy has none: its colors
come from the empirical color+SFR forest
(:mod:`euclid_polish.sky.generation.priors.conditional_color_sfr`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import cast

import numpy as np
from scipy.special import ndtr

from euclid_polish.sky.generation.priors.magnitude_law import (
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
)

JOINT_EUCLID_GALAXY_VERSION = 15
JOINT_EUCLID_GALAXY_KIND = (
    "euclid_vis2fwhm_circularized_sersic_re_joint"
)
RADIUS_MODEL_VERSION = 5
APERTURE_FWHM_MODEL_VERSION = 1
BRIGHT_BRIDGE_JOIN_MAGNITUDES = (16.4, 19.0, 20.9)

type _Covariance2x2 = tuple[tuple[float, float], tuple[float, float]]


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
