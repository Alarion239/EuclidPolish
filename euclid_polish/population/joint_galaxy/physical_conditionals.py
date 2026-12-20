"""Stellar mass and star-formation activity at fixed redshift and VIS magnitude."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtr

from euclid_polish.population.joint_galaxy.results import EuclidResponseFit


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


def fit_physical_conditionals(
    cosmos: dict[str, np.ndarray], phz: dict[str, np.ndarray | int],
    response: EuclidResponseFit,
    *, minimum_effective_weight: float = 64.0,
) -> dict[str, Any]:
    """Fit compact mass/activity conditionals, blending PHZ into COSMOS."""
    z_edges = np.asarray([0.05, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5])
    magnitude_edges = np.asarray([18.0, 20.0, 22.0, 23.0, 24.0, 24.5, 26.0, 28.0, 30.0])
    phz_magnitude = np.asarray(phz["magnitude"], dtype=np.float64)
    phz_redshift = np.asarray(phz["physical_redshift"], dtype=np.float64)
    phz_mass = np.asarray(phz["logmass"], dtype=np.float64)
    phz_ssfr = np.asarray(phz["logsfr"], dtype=np.float64) - phz_mass
    phz_mass_p16 = np.asarray(phz["logmass_p16"], dtype=np.float64)
    phz_mass_p84 = np.asarray(phz["logmass_p84"], dtype=np.float64)
    phz_sfr_p16 = np.asarray(phz["logsfr_p16"], dtype=np.float64)
    phz_sfr_p84 = np.asarray(phz["logsfr_p84"], dtype=np.float64)
    phz_age = np.asarray(phz["sfhage"], dtype=np.float64)
    phz_age_p16 = np.asarray(phz["sfhage_p16"], dtype=np.float64)
    phz_age_p84 = np.asarray(phz["sfhage_p84"], dtype=np.float64)
    phz_weight = np.asarray(phz["galaxy_probability"], dtype=np.float64)
    phz_flags = np.asarray(phz["physical_flags"], dtype=np.float64)
    phz_quality = np.asarray(phz["quality_flag"], dtype=np.float64)
    phz_blend = np.clip((24.5 - phz_magnitude) / 0.5, 0.0, 1.0)
    phz_valid = (
        np.isfinite(phz_magnitude) & np.isfinite(phz_redshift)
        & np.isfinite(phz_mass) & np.isfinite(phz_ssfr)
        & np.isfinite(phz_mass_p16) & np.isfinite(phz_mass_p84)
        & np.isfinite(phz_sfr_p16) & np.isfinite(phz_sfr_p84)
        & np.isfinite(phz_age) & np.isfinite(phz_age_p16)
        & np.isfinite(phz_age_p84)
        & (phz_mass_p16 <= phz_mass) & (phz_mass <= phz_mass_p84)
        & (phz_sfr_p16 <= np.asarray(phz["logsfr"], dtype=np.float64))
        & (np.asarray(phz["logsfr"], dtype=np.float64) <= phz_sfr_p84)
        & (phz_age_p16 <= phz_age) & (phz_age <= phz_age_p84)
        & np.isfinite(phz_weight) & (phz_weight >= 0.0) & (phz_weight <= 1.0)
        & (phz_flags == 0.0) & (phz_quality == 0.0)
        & (phz_ssfr < -8.2) & (phz_magnitude < 24.5)
    )
    pivot = 24.0
    cosmos_magnitude = (
        pivot
        + response.magnitude_slope
        * (np.asarray(cosmos["magnitude"], dtype=np.float64) - pivot)
        + response.vis_minus_f814w_mag
    )
    cosmos_redshift = np.asarray(cosmos["redshift"], dtype=np.float64)
    cosmos_mass = np.asarray(cosmos["logmass"], dtype=np.float64)
    cosmos_ssfr = np.asarray(cosmos["logssfr"], dtype=np.float64)
    cosmos_blend = np.clip((cosmos_magnitude - 24.0) / 0.5, 0.0, 1.0)
    cosmos_valid = (
        np.isfinite(cosmos_magnitude) & np.isfinite(cosmos_redshift)
        & np.isfinite(cosmos_mass) & np.isfinite(cosmos_ssfr)
        & (cosmos_ssfr < -8.2) & (cosmos_blend > 0.0)
    )
    magnitude = np.concatenate([
        phz_magnitude[phz_valid], cosmos_magnitude[cosmos_valid],
    ])
    redshift = np.concatenate([
        phz_redshift[phz_valid], cosmos_redshift[cosmos_valid],
    ])
    mass = np.concatenate([phz_mass[phz_valid], cosmos_mass[cosmos_valid]])
    ssfr = np.concatenate([phz_ssfr[phz_valid], cosmos_ssfr[cosmos_valid]])
    weight = np.concatenate([
        phz_weight[phz_valid] * phz_blend[phz_valid],
        cosmos_blend[cosmos_valid],
    ])
    activity = np.where(ssfr < -11.0, "quenched", "star_forming")
    z_bin = np.searchsorted(z_edges, redshift, side="right") - 1
    magnitude_bin = np.searchsorted(magnitude_edges, magnitude, side="right") - 1
    shape = (z_edges.size - 1, magnitude_edges.size - 1)
    quenched_fraction = np.zeros(shape, dtype=np.float64)
    pooled_radius = np.zeros(shape, dtype=np.int64)
    class_payload: dict[str, dict[str, Any]] = {}
    class_stats: dict[str, dict[str, np.ndarray]] = {}
    all_cells_valid = True
    for label in ("quenched", "star_forming"):
        global_selected = activity == label
        global_effective = _effective_weight(weight[global_selected])
        if global_effective < minimum_effective_weight:
            all_cells_valid = False
        global_mass_mean, global_mass_sigma = _weighted_location_scale(
            mass[global_selected], weight[global_selected],
        )
        class_payload[label] = {
            "global_mass_mean": global_mass_mean,
            "global_mass_sigma": global_mass_sigma,
            "global_effective_weight": global_effective,
        }
        class_stats[label] = {
            key: np.full(shape, np.nan, dtype=np.float64)
            for key in (
                "mass_mean", "mass_sigma", "ssfr_mean", "ssfr_sigma",
                "effective_weight",
            )
        }
    for zi in range(shape[0]):
        for mi in range(shape[1]):
            selected_by_class: dict[str, np.ndarray] = {}
            selected_all = np.zeros(magnitude.shape, dtype=bool)
            selected_radius = max(shape)
            for radius in range(max(shape) + 1):
                local = (
                    (np.abs(z_bin - zi) <= radius)
                    & (np.abs(magnitude_bin - mi) <= radius)
                    & (z_bin >= 0) & (magnitude_bin >= 0)
                )
                candidate = {
                    label: local & (activity == label)
                    for label in ("quenched", "star_forming")
                }
                if all(
                    _effective_weight(weight[mask]) >= minimum_effective_weight
                    for mask in candidate.values()
                ):
                    selected_by_class = candidate
                    selected_all = local
                    selected_radius = radius
                    break
            if not selected_by_class:
                all_cells_valid = False
                selected_by_class = {
                    label: activity == label
                    for label in ("quenched", "star_forming")
                }
                selected_all = np.ones(magnitude.shape, dtype=bool)
            pooled_radius[zi, mi] = selected_radius
            total_weight = float(np.sum(weight[selected_all]))
            quenched_fraction[zi, mi] = (
                float(np.sum(weight[selected_by_class["quenched"]]))
                / total_weight if total_weight > 0.0 else 0.5
            )
            for label, selected in selected_by_class.items():
                mass_mean, mass_sigma = _weighted_location_scale(
                    mass[selected], weight[selected],
                )
                ssfr_mean, ssfr_sigma = _weighted_location_scale(
                    ssfr[selected], weight[selected],
                )
                class_stats[label]["mass_mean"][zi, mi] = mass_mean
                class_stats[label]["mass_sigma"][zi, mi] = mass_sigma
                class_stats[label]["ssfr_mean"][zi, mi] = ssfr_mean
                class_stats[label]["ssfr_sigma"][zi, mi] = ssfr_sigma
                class_stats[label]["effective_weight"][zi, mi] = (
                    _effective_weight(weight[selected])
                )
    for label in class_payload:
        class_payload[label].update({
            key: value.tolist() for key, value in class_stats[label].items()
        })
    return {
        "version": 1,
        "z_edges": z_edges.tolist(),
        "vis_magnitude_edges": magnitude_edges.tolist(),
        "activity_threshold_logssfr": -11.0,
        "pathological_upper_logssfr": -8.2,
        "minimum_effective_weight": minimum_effective_weight,
        "phz_rows": int(np.sum(phz_valid)),
        "cosmos_rows": int(np.sum(cosmos_valid)),
        "quenched_fraction": quenched_fraction.tolist(),
        "pooled_radius": pooled_radius.tolist(),
        "classes": class_payload,
        "all_cells_valid": all_cells_valid,
    }


def validate_physical_conditionals(
    draw: dict[str, np.ndarray], correction: dict[str, Any],
    conditionals: dict[str, Any], *, samples: int = 20_000, seed: int = 731,
) -> dict[str, Any]:
    """Fixed-seed Monte Carlo check of the compact physical sampler."""
    density = np.asarray(draw["density"], dtype=np.float64)
    factor = np.asarray(correction["factor"], dtype=np.float64)
    density = density * factor[:, :, None]
    marginal = np.sum(density, axis=2)
    fine_z = 0.5 * (
        np.asarray(draw["z_edges"][:-1]) + np.asarray(draw["z_edges"][1:])
    )
    fine_magnitude = 0.5 * (
        np.asarray(draw["vis_magnitude_edges"][:-1])
        + np.asarray(draw["vis_magnitude_edges"][1:])
    )
    z_edges = np.asarray(conditionals["z_edges"], dtype=np.float64)
    magnitude_edges = np.asarray(
        conditionals["vis_magnitude_edges"], dtype=np.float64,
    )
    z_lookup = np.clip(
        np.searchsorted(z_edges, fine_z, side="right") - 1,
        0, z_edges.size - 2,
    )
    magnitude_lookup = np.clip(
        np.searchsorted(magnitude_edges, fine_magnitude, side="right") - 1,
        0, magnitude_edges.size - 2,
    )
    quenched = np.asarray(conditionals["quenched_fraction"], dtype=np.float64)
    class_payload = conditionals["classes"]
    expected_quenched = 0.0
    expected_mass = 0.0
    total = float(np.sum(marginal))
    expected_redshift = np.sum(marginal, axis=1) / total
    mass_edges = np.linspace(6.0, 13.0, 29)
    expected_mass_probability = np.zeros(mass_edges.size - 1, dtype=np.float64)
    for zi in range(marginal.shape[0]):
        for mi in range(marginal.shape[1]):
            cell_weight = marginal[zi, mi] / total
            q = quenched[z_lookup[zi], magnitude_lookup[mi]]
            expected_quenched += cell_weight * q
            expected_mass += cell_weight * (
                q * class_payload["quenched"]["mass_mean"][z_lookup[zi]][magnitude_lookup[mi]]
                + (1.0 - q)
                * class_payload["star_forming"]["mass_mean"][z_lookup[zi]][magnitude_lookup[mi]]
            )
            for label, class_probability in (
                ("quenched", q), ("star_forming", 1.0 - q),
            ):
                payload = class_payload[label]
                mean = float(payload["mass_mean"][z_lookup[zi]][magnitude_lookup[mi]])
                sigma = max(
                    float(payload["mass_sigma"][z_lookup[zi]][magnitude_lookup[mi]]),
                    1e-6,
                )
                expected_mass_probability += (
                    cell_weight * class_probability
                    * np.diff(ndtr((mass_edges - mean) / sigma))
                )
    rng = np.random.default_rng(seed)
    flat_probability = marginal.ravel() / total
    flat = rng.choice(flat_probability.size, size=samples, p=flat_probability)
    z_index, magnitude_index = np.unravel_index(flat, marginal.shape)
    coarse_z = z_lookup[z_index]
    coarse_magnitude = magnitude_lookup[magnitude_index]
    q_probability = quenched[coarse_z, coarse_magnitude]
    is_quenched = rng.random(samples) < q_probability
    mass_draw = np.empty(samples, dtype=np.float64)
    for label, class_mask in (
        ("quenched", is_quenched), ("star_forming", ~is_quenched),
    ):
        payload = class_payload[label]
        mean = np.asarray(payload["mass_mean"])[coarse_z, coarse_magnitude]
        sigma = np.asarray(payload["mass_sigma"])[coarse_z, coarse_magnitude]
        mass_draw[class_mask] = rng.normal(mean[class_mask], sigma[class_mask])
    sampled_redshift = np.bincount(
        z_index, minlength=marginal.shape[0],
    ).astype(np.float64) / samples
    sampled_mass_probability = np.histogram(mass_draw, bins=mass_edges)[0] / samples
    quenched_error = abs(float(np.mean(is_quenched)) - expected_quenched)
    mass_error = abs(float(np.mean(mass_draw)) - expected_mass) / max(
        abs(expected_mass), 1.0,
    )
    redshift_marginal_error = float(np.max(np.abs(
        sampled_redshift - expected_redshift,
    )))
    mass_marginal_error = float(np.max(np.abs(
        sampled_mass_probability - expected_mass_probability,
    )))
    maximum_error = max(
        quenched_error, mass_error, redshift_marginal_error,
        mass_marginal_error,
    )
    return {
        "samples": int(samples),
        "seed": int(seed),
        "expected_quenched_fraction": expected_quenched,
        "sampled_quenched_fraction": float(np.mean(is_quenched)),
        "expected_mean_logmass": expected_mass,
        "sampled_mean_logmass": float(np.mean(mass_draw)),
        "quenched_fraction_error": quenched_error,
        "mean_logmass_fractional_error": mass_error,
        "redshift_marginal_maximum_error": redshift_marginal_error,
        "mass_marginal_maximum_error": mass_marginal_error,
        "redshift_expected_probability": expected_redshift.tolist(),
        "redshift_sampled_probability": sampled_redshift.tolist(),
        "mass_edges": mass_edges.tolist(),
        "mass_expected_probability": expected_mass_probability.tolist(),
        "mass_sampled_probability": sampled_mass_probability.tolist(),
        "maximum_error": maximum_error,
        "valid": maximum_error <= 0.02,
    }
