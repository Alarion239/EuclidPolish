"""The stored Q1 counts and size histograms that the galaxy fit reads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish_lab.population.survey import galaxy_counts, galaxy_sizes


@dataclass(frozen=True)
class ObservedCounts:
    """Differential galaxy counts in the VIS 2FWHM aperture."""

    magnitude: np.ndarray
    density: np.ndarray

    @classmethod
    def from_bins(cls, bins: Sequence[Mapping[str, Any]]) -> ObservedCounts:
        try:
            magnitude = np.asarray(
                [0.5 * (float(item["mag_lo"]) + float(item["mag_hi"])) for item in bins], dtype=np.float64)
            density = np.asarray([float(item["density_arcmin2_mag"]) for item in bins], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Q1 VIS 2FWHM count bins are malformed") from exc
        if (
            magnitude.size == 0
            or not np.all(np.isfinite(magnitude))
            or not np.all(np.isfinite(density) & (density >= 0.0))
            or not np.any(density > 0.0)
        ):
            raise ValueError("Q1 VIS 2FWHM count bins are malformed")
        return cls(magnitude, density)

    @property
    def peak_magnitude(self) -> float:
        return float(self.magnitude[int(np.argmax(self.density))])

    @property
    def peak_density(self) -> float:
        return float(self.density[int(np.argmax(self.density))])


@dataclass(frozen=True)
class SizeHistograms:
    """Galaxies per magnitude and size bin; rows are magnitudes.

    ``selected_radii`` counts sources, the two ``expected`` grids sum their probabilities of being a galaxy.
    """

    magnitude_edges: np.ndarray
    radius_edges: np.ndarray
    fwhm_edges: np.ndarray
    selected_radii: np.ndarray
    expected_radii: np.ndarray
    expected_fwhm: np.ndarray

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SizeHistograms:
        magnitude, radius, fwhm = (
            np.asarray(payload[name], dtype=np.float64)
            for name in ("magnitude_edges", "radius_edges_arcsec", "fwhm_edges_arcsec")
        )

        def grid(bins: str, column: str, value: str, columns: int) -> np.ndarray:
            counts = np.zeros((magnitude.size - 1, columns), dtype=np.float64)
            for item in payload[bins]:
                counts[int(item["magnitude_bin"]), int(item[column])] = float(item[value])
            return counts

        return cls(
            magnitude_edges=magnitude,
            radius_edges=radius,
            fwhm_edges=fwhm,
            selected_radii=grid("joint_bins", "radius_bin", "selected_radii", radius.size - 1),
            expected_radii=grid("joint_bins", "radius_bin", "expected_radii", radius.size - 1),
            expected_fwhm=grid("magnitude_fwhm_bins", "fwhm_bin", "expected_fwhm", fwhm.size - 1),
        )

    @property
    def log_radius_edges(self) -> np.ndarray:
        return np.log10(self.radius_edges)

    @property
    def magnitude(self) -> np.ndarray:
        """Centers of the magnitude bins."""
        return 0.5 * (self.magnitude_edges[:-1] + self.magnitude_edges[1:])


@dataclass(frozen=True)
class GalaxySurvey:
    """Everything that the galaxy fit takes from the stored Q1 queries."""

    fitted_magnitude_law: StraightMagnitudeLaw
    #: Curve of the fitted law as the count fit stored it, with ``x`` and ``density``.
    fitted_curve: Mapping[str, Any]
    count_payload: Mapping[str, Any]
    size_payload: Mapping[str, Any]
    counts: ObservedCounts
    sizes: SizeHistograms

    @classmethod
    def read(cls) -> GalaxySurvey:
        """Read the stored queries; a ``ValueError`` when one is absent, incomplete or malformed."""
        fit: Any = galaxy_counts.read_q1_galaxy_aperture_fit()
        counts: Any = galaxy_counts.read_q1_galaxy_aperture_counts()
        sizes: Any = galaxy_sizes.read_q1_galaxy_radius_statistics()
        try:
            curve = fit["apertures"]["f2"]
            law = StraightMagnitudeLaw.from_payload(curve["law"])
            count_bins = counts["apertures"]["f2"]["bins"]
            for name in _SIZE_PARTS:
                sizes[name]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Query the complete Q1 VIS 2FWHM and Sersic-radius brackets first"
            ) from exc
        if not counts.get("complete") or not sizes.get("complete"):
            raise ValueError(
                "Complete all Q1 VIS 2FWHM and Sersic-radius brackets before fitting"
            )
        return cls(
            fitted_magnitude_law=law,
            fitted_curve=curve,
            count_payload=counts,
            size_payload=sizes,
            counts=ObservedCounts.from_bins(count_bins),
            sizes=SizeHistograms.from_payload(sizes),
        )

    @property
    def count_bins(self) -> Sequence[dict[str, Any]]:
        return self.count_payload["apertures"]["f2"]["bins"]


_SIZE_PARTS = (
    "magnitude_bins",
    "joint_bins",
    "magnitude_fwhm_bins",
    "magnitude_edges",
    "radius_bins",
    "radius_edges_arcsec",
    "fwhm_bins",
    "fwhm_edges_arcsec",
)
