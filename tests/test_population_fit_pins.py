"""The population fits return the recorded values on small synthetic samples.

``population_fit_pins.json`` holds the fitted numbers. They compare up to 0.3%: an optimizer stops somewhere
near the minimum, and a change in the last digit of the inputs already moves some values by 0.06%. Standard
errors compare up to 3%: they come from numerical derivatives at that point and differ by 0.5% between CPUs.
Record the file again only for an intended change of a fit::

    python -m tests.test_population_fit_pins
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import ndtr

from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish_lab.population import joint_galaxy
from euclid_polish_lab.population.calibration.galaxy_prior_fit import (
    fit_continuous_generation_magnitude_law,
    fit_linear_conditional_radius_law_from_binned_counts,
)
from euclid_polish_lab.population.conditional_color_sfr_fit import fit_conditional_color_sfr_payload
from tests.test_conditional_color_sfr import fixture_radius_law, synthetic_rows, write_fixture_catalog

PINS = Path(__file__).with_name("population_fit_pins.json")
VALUE_TOLERANCE = 3e-3
ERROR_TOLERANCE = 3e-2


def cosmos_sample() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    rows = 6000
    magnitude = 18.2 + 9.0 * np.sqrt(rng.random(rows))
    redshift = np.clip(rng.gamma(2.5, 0.45, rows), 0.06, 5.4)
    radius = 10.0 ** rng.normal(-0.55 - 0.05 * (magnitude - 24.0), 0.2)
    return {
        "magnitude": magnitude,
        "redshift": redshift,
        "radius_arcsec": radius,
        "logmass": rng.normal(9.5, 0.6, rows),
        "logssfr": np.where(rng.random(rows) < 0.3, rng.normal(-11.8, 0.3, rows), rng.normal(-9.4, 0.3, rows)),
    }


def phz_sample() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(12)
    rows = 1500
    mass = rng.normal(9.8, 0.5, rows)
    sfr = mass + np.where(rng.random(rows) < 0.35, -11.6, -9.3) + rng.normal(0.0, 0.2, rows)
    edges = joint_galaxy.LF_Z_EDGES
    redshift = rng.uniform(0.1, 4.0, rows)
    center = 0.5 * (edges[:-1] + edges[1:])
    pdf = np.exp(-0.5 * ((center[None, :] - redshift[:, None]) / 0.2) ** 2)
    return {
        "magnitude": rng.uniform(18.5, 24.8, rows),
        "physical_redshift": redshift,
        "logmass": mass, "logmass_p16": mass - 0.1, "logmass_p84": mass + 0.1,
        "logsfr": sfr, "logsfr_p16": sfr - 0.1, "logsfr_p84": sfr + 0.1,
        "sfhage": np.full(rows, 5.0), "sfhage_p16": np.full(rows, 4.0), "sfhage_p84": np.full(rows, 6.0),
        "galaxy_probability": rng.uniform(0.5, 1.0, rows),
        "physical_flags": np.zeros(rows), "quality_flag": (np.arange(rows) % 50 == 0).astype(float),
        "pdf_probability": pdf / pdf.sum(axis=1, keepdims=True),
        "pdf_z_edges": edges,
        "has_pdf": np.arange(rows) % 7 != 0,
        "cone_index": np.arange(rows) % 9,
    }


def euclid_sample() -> dict[str, Any]:
    rng = np.random.default_rng(13)
    rows = 5000
    magnitude = 20.0 + 6.0 * np.sqrt(rng.random(rows))
    return {
        "magnitude": magnitude,
        "radius_arcsec": 10.0 ** rng.normal(-0.6, 0.2, rows),
        "weight": rng.uniform(0.3, 1.0, rows),
        "flux_error_uJy": rng.lognormal(math.log(0.05), 0.2, rows),
    }


def joint_population() -> dict[str, Any]:
    cosmos, phz, euclid = cosmos_sample(), phz_sample(), euclid_sample()
    luminosity, observed, predicted = joint_galaxy.fit_schechter_evolution(
        cosmos["magnitude"], cosmos["redshift"], area_arcmin2=60.0)
    size = joint_galaxy.fit_size_evolution(cosmos["magnitude"], cosmos["redshift"], cosmos["radius_arcsec"])
    latent = joint_galaxy.latent_population_cube(luminosity, size)
    edges = np.unique(np.append(joint_galaxy.EUCLID_LOG_RE_EDGES, math.log10(0.10)))
    responses = {}
    for policy in ("keep", "drop", "censor"):
        response, plane, model = joint_galaxy.fit_euclid_response(
            latent, euclid, area_arcmin2=50.0, unresolved_policy=policy, log_radius_edges=edges)
        responses[policy] = {**asdict(response), "observed": plane.sum(axis=0), "predicted": model.sum(axis=0)}
    draw = joint_galaxy.tng_draw_population_cube(latent, response)
    correction = joint_galaxy.fit_phz_redshift_correction(draw, phz)
    conditionals = joint_galaxy.fit_physical_conditionals(cosmos, phz, response)
    check = joint_galaxy.validate_physical_conditionals(draw, correction, conditionals, samples=4000)
    return {
        "luminosity": {**asdict(luminosity), "observed": observed.sum(axis=1), "predicted": predicted.sum(axis=1)},
        "size": asdict(size),
        "latent": latent["density"].sum(axis=(0, 1)),
        "responses": responses,
        "draw": draw["density"].sum(axis=(0, 2)),
        "correction": {key: correction[key] for key in (
            "pdf_rebinned", "baseline_deviance", "corrected_deviance", "median_absolute_fractional_residual",
            "density_change_fraction", "cross_validation")} | {
                "factor": np.asarray(correction["factor"]).sum(axis=0)},
        "conditionals": conditionals,
        "check": {key: value for key, value in check.items() if key != "mass_edges"},
    }


def magnitude_law_fit() -> dict[str, Any]:
    main = StraightMagnitudeLaw(
        slope=0.4, intercept=-8.0, mag_bright=14.0, mag_faint=29.0, fit_bright=19.0, fit_faint=25.0,
        covariance=((1e-4, 0.0), (0.0, 1e-3)), r_squared=0.999, rms_log10_density=0.01, source="fixture")
    rng = np.random.default_rng(14)
    low = np.round(np.arange(14.0, 21.5, 0.1), 10)
    bins = [{"mag_lo": float(lo), "mag_hi": float(lo + 0.1),
             "expected_galaxies": float(rng.poisson(2e4 * 10.0 ** (0.45 * lo - 8.9)))} for lo in low]
    law, report = fit_continuous_generation_magnitude_law(
        main, bins, footprint_area_arcmin2=2e5, density_cap_arcmin2_mag=100.0)
    return {"law": law.to_payload(), "report": report}


def radius_law_fit() -> dict[str, Any]:
    magnitude_edges = np.linspace(14.0, 28.0, 71)
    radius_edges = np.linspace(np.log10(0.03), np.log10(10.0), 31)
    magnitude = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    edge = (radius_edges[None, :] - (-0.42 - 0.09 * (magnitude - 23.0))[:, None]) / 0.17
    probability = np.diff(ndtr(edge), axis=1)
    rows = np.minimum(3000.0, 10.0 ** (0.4 * (magnitude - 14.0)))[:, None]
    selected = np.random.default_rng(15).poisson(rows * probability).astype(float)
    return fit_linear_conditional_radius_law_from_binned_counts(
        magnitude_edges, radius_edges, selected, 0.8 * selected).to_payload()


def color_fit(folder: Path) -> dict[str, Any]:
    """What the color forest fit reports, without the numbers that depend on the scikit-learn release."""
    catalog, meta = write_fixture_catalog(
        folder, synthetic_rows(400, noise_sigma_ratio=0.1, intrinsic_sigma=0.1, sfr_missing_above_mag=23.5))
    payload, diagnostics = fit_conditional_color_sfr_payload(
        catalog, meta, radius_law=fixture_radius_law(), tree_count=4, min_leaf_weight=10.0)
    return {
        "payload_keys": sorted(payload),
        "row_keys": sorted(payload["rows"]),
        "tree_keys": sorted(payload["trees"][0]),
        "min_weight_fraction_leaf": payload["min_weight_fraction_leaf"],
        "diagnostics": {key: value for key, value in diagnostics.items() if key not in {
            "leaf_count_by_tree", "median_leaf_rows_by_tree", "mean_colors_by_magnitude"}},
    }


def measured(folder: Path) -> dict[str, Any]:
    values = {"joint": joint_population(), "magnitude_law": magnitude_law_fit(),
              "radius_law": radius_law_fit(), "colors": color_fit(folder)}
    return json.loads(json.dumps(values, default=lambda array: array.tolist()))


def assert_same(found: Any, pinned: Any, where: str) -> None:
    if isinstance(pinned, dict):
        assert sorted(found) == sorted(pinned), where
        for key, value in pinned.items():
            assert_same(found[key], value, f"{where}.{key}")
    elif isinstance(pinned, list):
        assert len(found) == len(pinned), where
        for index, value in enumerate(pinned):
            assert_same(found[index], value, f"{where}[{index}]")
    elif isinstance(pinned, float):
        tolerance = ERROR_TOLERANCE if ".standard_errors[" in where else VALUE_TOLERANCE
        assert found == pytest.approx(pinned, rel=tolerance, abs=1e-6), where
    else:
        assert found == pinned, where


@pytest.mark.slow
def test_the_fits_return_the_recorded_values(tmp_path):
    assert_same(measured(tmp_path), json.loads(PINS.read_text()), "pins")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        PINS.write_text(json.dumps(measured(Path(folder)), indent=1, sort_keys=True) + "\n")
