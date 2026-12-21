"""Stellar mass and star-formation activity at fixed redshift and VIS magnitude."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr

from euclid_polish.sky.generation.priors.conditional_color_sfr import QUENCHED_BELOW_LOGSSFR
from euclid_polish_lab.population.joint_galaxy.euclid_response import vis_magnitude
from euclid_polish_lab.population.joint_galaxy.results import EuclidResponseFit

#: The two activity classes, split at :data:`QUENCHED_BELOW_LOGSSFR`.
ACTIVITIES = ("quenched", "star_forming")
#: Rates above this are failures of the physical fits, not galaxies.
PATHOLOGICAL_LOGSSFR = -8.2

CONDITIONAL_Z_EDGES = np.asarray([0.05, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5])
CONDITIONAL_MAG_EDGES = np.asarray([18.0, 20.0, 22.0, 23.0, 24.0, 24.5, 26.0, 28.0, 30.0])

#: PHZ gives way to COSMOS linearly between these VIS magnitudes.
BLEND_START_MAG = 24.0
BLEND_END_MAG = 24.5
BLEND_WIDTH_MAG = 0.5

#: The sampler check passes when no marginal is off by more than this.
MAXIMUM_SAMPLING_ERROR = 0.02


def _effective_weight(weight: np.ndarray) -> float:
    total = float(np.sum(weight))
    squared = float(np.sum(weight * weight))
    return total * total / squared if squared > 0.0 else 0.0


def _weighted_location_scale(
    values: np.ndarray, weights: np.ndarray,
) -> tuple[float, float]:
    total = float(np.sum(weights))
    if total <= 0.0:
        return float("nan"), float("nan")
    mean = float(np.sum(weights * values) / total)
    variance = float(np.sum(weights * (values - mean) ** 2) / total)
    return mean, max(math.sqrt(max(variance, 0.0)), 0.05)


@dataclass(frozen=True)
class PhysicalSample:
    """Galaxies with a mass, a specific star-formation rate and a weight, one array element each."""

    magnitude: np.ndarray
    redshift: np.ndarray
    mass: np.ndarray
    ssfr: np.ndarray
    weight: np.ndarray

    @property
    def rows(self) -> int:
        return int(self.magnitude.size)

    def followed_by(self, other: PhysicalSample) -> PhysicalSample:
        return PhysicalSample(
            magnitude=np.concatenate([self.magnitude, other.magnitude]),
            redshift=np.concatenate([self.redshift, other.redshift]),
            mass=np.concatenate([self.mass, other.mass]),
            ssfr=np.concatenate([self.ssfr, other.ssfr]),
            weight=np.concatenate([self.weight, other.weight]),
        )


def _ordered_percentiles(phz: Mapping[str, np.ndarray | int], name: str) -> np.ndarray:
    """Rows whose 16th percentile, median and 84th percentile are finite and in order."""
    low, median, high = (
        np.asarray(phz[key], dtype=np.float64) for key in (f"{name}_p16", name, f"{name}_p84")
    )
    return (
        np.isfinite(low) & np.isfinite(median) & np.isfinite(high)
        & (low <= median) & (median <= high)
    )


def _phz_sample(phz: Mapping[str, np.ndarray | int]) -> PhysicalSample:
    """The trusted PHZ galaxies, with a weight that fades out toward :data:`BLEND_END_MAG`."""
    magnitude = np.asarray(phz["magnitude"], dtype=np.float64)
    redshift = np.asarray(phz["physical_redshift"], dtype=np.float64)
    mass = np.asarray(phz["logmass"], dtype=np.float64)
    ssfr = np.asarray(phz["logsfr"], dtype=np.float64) - mass
    weight = np.asarray(phz["galaxy_probability"], dtype=np.float64)
    blend = np.clip((BLEND_END_MAG - magnitude) / BLEND_WIDTH_MAG, 0.0, 1.0)
    valid = (
        np.isfinite(magnitude) & np.isfinite(redshift)
        & _ordered_percentiles(phz, "logmass")
        & _ordered_percentiles(phz, "logsfr")
        & _ordered_percentiles(phz, "sfhage")
        & np.isfinite(weight) & (weight >= 0.0) & (weight <= 1.0)
        & (np.asarray(phz["physical_flags"], dtype=np.float64) == 0.0)
        & (np.asarray(phz["quality_flag"], dtype=np.float64) == 0.0)
        & (ssfr < PATHOLOGICAL_LOGSSFR) & (magnitude < BLEND_END_MAG)
    )
    return PhysicalSample(
        magnitude[valid], redshift[valid], mass[valid], ssfr[valid], weight[valid] * blend[valid],
    )


def _cosmos_sample(cosmos: Mapping[str, np.ndarray], response: EuclidResponseFit) -> PhysicalSample:
    """The COSMOS galaxies at their expected VIS magnitude, weighted up past :data:`BLEND_START_MAG`."""
    magnitude = vis_magnitude(
        np.asarray(cosmos["magnitude"], dtype=np.float64),
        slope=response.magnitude_slope, offset=response.vis_minus_f814w_mag,
    )
    redshift = np.asarray(cosmos["redshift"], dtype=np.float64)
    mass = np.asarray(cosmos["logmass"], dtype=np.float64)
    ssfr = np.asarray(cosmos["logssfr"], dtype=np.float64)
    blend = np.clip((magnitude - BLEND_START_MAG) / BLEND_WIDTH_MAG, 0.0, 1.0)
    valid = (
        np.isfinite(magnitude) & np.isfinite(redshift)
        & np.isfinite(mass) & np.isfinite(ssfr)
        & (ssfr < PATHOLOGICAL_LOGSSFR) & (blend > 0.0)
    )
    return PhysicalSample(
        magnitude[valid], redshift[valid], mass[valid], ssfr[valid], blend[valid],
    )


@dataclass(frozen=True)
class _Pool:
    """The galaxies that describe one redshift-magnitude cell: its own and, if few, its neighbors'."""

    all: np.ndarray
    by_activity: dict[str, np.ndarray]
    radius: int
    enough: bool


class _CellPools:
    """Find the smallest neighborhood of a cell in which both activity classes are well sampled."""

    def __init__(self, sample: PhysicalSample, minimum_effective_weight: float) -> None:
        self.shape = (CONDITIONAL_Z_EDGES.size - 1, CONDITIONAL_MAG_EDGES.size - 1)
        self.minimum_effective_weight = minimum_effective_weight
        self.weight = sample.weight
        quenched = sample.ssfr < QUENCHED_BELOW_LOGSSFR
        self.members = {"quenched": quenched, "star_forming": ~quenched}
        self._z_bin = np.searchsorted(CONDITIONAL_Z_EDGES, sample.redshift, side="right") - 1
        self._magnitude_bin = (
            np.searchsorted(CONDITIONAL_MAG_EDGES, sample.magnitude, side="right") - 1
        )

    def pool(self, z_index: int, magnitude_index: int) -> _Pool:
        widest = max(self.shape)
        for radius in range(widest + 1):
            near = (
                (np.abs(self._z_bin - z_index) <= radius)
                & (np.abs(self._magnitude_bin - magnitude_index) <= radius)
                & (self._z_bin >= 0) & (self._magnitude_bin >= 0)
            )
            by_activity = {label: near & self.members[label] for label in ACTIVITIES}
            if all(
                _effective_weight(self.weight[selected]) >= self.minimum_effective_weight
                for selected in by_activity.values()
            ):
                return _Pool(near, by_activity, radius, enough=True)
        everything = np.ones(self.weight.shape, dtype=bool)
        return _Pool(everything, dict(self.members), widest, enough=False)


def _class_statistics(sample: PhysicalSample, selected: np.ndarray) -> dict[str, float]:
    weight = sample.weight[selected]
    mass_mean, mass_sigma = _weighted_location_scale(sample.mass[selected], weight)
    ssfr_mean, ssfr_sigma = _weighted_location_scale(sample.ssfr[selected], weight)
    return {
        "mass_mean": mass_mean, "mass_sigma": mass_sigma,
        "ssfr_mean": ssfr_mean, "ssfr_sigma": ssfr_sigma,
        "effective_weight": _effective_weight(weight),
    }


def _class_payload(
    sample: PhysicalSample, label: str, members: np.ndarray, pools: list[list[_Pool]],
) -> dict[str, Any]:
    """Statistics of one activity class: of the whole sample, then per redshift and magnitude cell."""
    mass_mean, mass_sigma = _weighted_location_scale(sample.mass[members], sample.weight[members])
    cells = [[_class_statistics(sample, pool.by_activity[label]) for pool in row] for row in pools]
    return {
        "global_mass_mean": mass_mean,
        "global_mass_sigma": mass_sigma,
        "global_effective_weight": _effective_weight(sample.weight[members]),
        **{key: [[cell[key] for cell in row] for row in cells] for key in cells[0][0]},
    }


def _quenched_fraction(weight: np.ndarray, pool: _Pool) -> float:
    total = float(np.sum(weight[pool.all]))
    if total <= 0.0:
        return 0.5
    return float(np.sum(weight[pool.by_activity["quenched"]])) / total


def fit_physical_conditionals(
    cosmos: dict[str, np.ndarray], phz: dict[str, np.ndarray | int],
    response: EuclidResponseFit,
    *, minimum_effective_weight: float = 64.0,
) -> dict[str, Any]:
    """Fit compact mass/activity conditionals, blending PHZ into COSMOS."""
    trusted, deep = _phz_sample(phz), _cosmos_sample(cosmos, response)
    sample = trusted.followed_by(deep)
    cells = _CellPools(sample, minimum_effective_weight)
    z_cells, magnitude_cells = cells.shape
    pools = [[cells.pool(zi, mi) for mi in range(magnitude_cells)] for zi in range(z_cells)]
    classes = {
        label: _class_payload(sample, label, cells.members[label], pools) for label in ACTIVITIES
    }
    return {
        "version": 1,
        "z_edges": CONDITIONAL_Z_EDGES.tolist(),
        "vis_magnitude_edges": CONDITIONAL_MAG_EDGES.tolist(),
        "activity_threshold_logssfr": QUENCHED_BELOW_LOGSSFR,
        "pathological_upper_logssfr": PATHOLOGICAL_LOGSSFR,
        "minimum_effective_weight": minimum_effective_weight,
        "phz_rows": trusted.rows,
        "cosmos_rows": deep.rows,
        "quenched_fraction": [[_quenched_fraction(sample.weight, pool) for pool in row] for row in pools],
        "pooled_radius": [[pool.radius for pool in row] for row in pools],
        "classes": classes,
        "all_cells_valid": (
            all(pool.enough for row in pools for pool in row)
            and all(payload["global_effective_weight"] >= minimum_effective_weight
                    for payload in classes.values())
        ),
    }


@dataclass(frozen=True)
class _ConditionalLookup:
    """The fitted conditionals at the cells of the finer draw cube."""

    quenched_fraction: np.ndarray
    mass_mean: dict[str, np.ndarray]
    mass_sigma: dict[str, np.ndarray]

    @classmethod
    def at(cls, conditionals: Mapping[str, Any], draw: Mapping[str, np.ndarray]) -> _ConditionalLookup:
        cell = np.ix_(
            _nearest_bin(conditionals["z_edges"], draw["z_edges"]),
            _nearest_bin(conditionals["vis_magnitude_edges"], draw["vis_magnitude_edges"]),
        )
        classes = conditionals["classes"]
        return cls(
            quenched_fraction=np.asarray(conditionals["quenched_fraction"], dtype=np.float64)[cell],
            mass_mean={label: np.asarray(classes[label]["mass_mean"])[cell] for label in ACTIVITIES},
            mass_sigma={label: np.asarray(classes[label]["mass_sigma"])[cell] for label in ACTIVITIES},
        )


def _nearest_bin(coarse_edges: np.ndarray, fine_edges: np.ndarray) -> np.ndarray:
    """The coarse bin that holds the center of each fine bin, or the closest one outside the range."""
    edges = np.asarray(coarse_edges, dtype=np.float64)
    centers = 0.5 * (np.asarray(fine_edges[:-1]) + np.asarray(fine_edges[1:]))
    return np.clip(np.searchsorted(edges, centers, side="right") - 1, 0, edges.size - 2)


@dataclass(frozen=True)
class _Marginals:
    """What the check compares between the analytical model and the sampler."""

    quenched_fraction: float
    mean_logmass: float
    redshift: np.ndarray
    mass: np.ndarray


_CHECK_MASS_EDGES = np.linspace(6.0, 13.0, 29)


def _expected_marginals(density: np.ndarray, lookup: _ConditionalLookup) -> _Marginals:
    total = float(np.sum(density))
    quenched_fraction = 0.0
    mean_logmass = 0.0
    mass_probability = np.zeros(_CHECK_MASS_EDGES.size - 1, dtype=np.float64)
    for cell in np.ndindex(density.shape):
        cell_weight = float(density[cell]) / total
        quenched = float(lookup.quenched_fraction[cell])
        quenched_fraction += cell_weight * quenched
        mean_logmass += cell_weight * (
            quenched * float(lookup.mass_mean["quenched"][cell])
            + (1.0 - quenched) * float(lookup.mass_mean["star_forming"][cell])
        )
        for label, class_probability in (("quenched", quenched), ("star_forming", 1.0 - quenched)):
            mean = float(lookup.mass_mean[label][cell])
            sigma = max(float(lookup.mass_sigma[label][cell]), 1e-6)
            mass_probability += (
                cell_weight * class_probability
                * np.diff(ndtr((_CHECK_MASS_EDGES - mean) / sigma))
            )
    return _Marginals(
        quenched_fraction, mean_logmass, np.sum(density, axis=1) / total, mass_probability,
    )


def _sampled_marginals(
    density: np.ndarray, lookup: _ConditionalLookup, *, samples: int, seed: int,
) -> _Marginals:
    rng = np.random.default_rng(seed)
    probability = density.ravel() / float(np.sum(density))
    flat = rng.choice(probability.size, size=samples, p=probability)
    cell = np.unravel_index(flat, density.shape)
    is_quenched = rng.random(samples) < lookup.quenched_fraction[cell]
    mass = np.empty(samples, dtype=np.float64)
    for label, members in (("quenched", is_quenched), ("star_forming", ~is_quenched)):
        mass[members] = rng.normal(
            lookup.mass_mean[label][cell][members], lookup.mass_sigma[label][cell][members],
        )
    redshift_counts = np.bincount(cell[0], minlength=density.shape[0])
    return _Marginals(
        quenched_fraction=float(np.mean(is_quenched)),
        mean_logmass=float(np.mean(mass)),
        redshift=redshift_counts.astype(np.float64) / samples,
        mass=np.histogram(mass, bins=_CHECK_MASS_EDGES)[0] / samples,
    )


def validate_physical_conditionals(
    draw: dict[str, np.ndarray], correction: dict[str, Any],
    conditionals: dict[str, Any], *, samples: int = 20_000, seed: int = 731,
) -> dict[str, Any]:
    """Fixed-seed Monte Carlo check of the compact physical sampler."""
    factor = np.asarray(correction["factor"], dtype=np.float64)
    density = np.sum(np.asarray(draw["density"], dtype=np.float64) * factor[:, :, None], axis=2)
    lookup = _ConditionalLookup.at(conditionals, draw)
    expected = _expected_marginals(density, lookup)
    sampled = _sampled_marginals(density, lookup, samples=samples, seed=seed)
    errors = {
        "quenched_fraction_error": abs(sampled.quenched_fraction - expected.quenched_fraction),
        "mean_logmass_fractional_error": (
            abs(sampled.mean_logmass - expected.mean_logmass) / max(abs(expected.mean_logmass), 1.0)
        ),
        "redshift_marginal_maximum_error": float(np.max(np.abs(sampled.redshift - expected.redshift))),
        "mass_marginal_maximum_error": float(np.max(np.abs(sampled.mass - expected.mass))),
    }
    maximum_error = max(errors.values())
    return {
        "samples": int(samples),
        "seed": int(seed),
        "expected_quenched_fraction": expected.quenched_fraction,
        "sampled_quenched_fraction": sampled.quenched_fraction,
        "expected_mean_logmass": expected.mean_logmass,
        "sampled_mean_logmass": sampled.mean_logmass,
        **errors,
        "redshift_expected_probability": expected.redshift.tolist(),
        "redshift_sampled_probability": sampled.redshift.tolist(),
        "mass_edges": _CHECK_MASS_EDGES.tolist(),
        "mass_expected_probability": expected.mass.tolist(),
        "mass_sampled_probability": sampled.mass.tolist(),
        "maximum_error": maximum_error,
        "valid": maximum_error <= MAXIMUM_SAMPLING_ERROR,
    }
