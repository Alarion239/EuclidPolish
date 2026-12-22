"""Fit of the galaxy population: brightness, size, aperture FWHM, colors and star formation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.tolerant import read_json
from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    AT_LIMIT,
    DEEPEST_ROWS,
    MEASURED_COLORS,
    ONE_GAUSSIAN,
)
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import (
    JOINT_EUCLID_GALAXY_KIND,
    JOINT_EUCLID_GALAXY_VERSION,
)
from euclid_polish_lab.population.archive import write_artifact
from euclid_polish_lab.population.calibration.artifacts import joint_galaxy_candidate_path
from euclid_polish_lab.population.calibration.galaxy_fit_report import GalaxyFit, plots
from euclid_polish_lab.population.calibration.galaxy_prior_fit import (
    fit_conditional_aperture_fwhm_distribution,
    fit_continuous_generation_magnitude_law,
    fit_linear_conditional_radius_law_from_binned_counts,
)
from euclid_polish_lab.population.calibration.galaxy_survey import GalaxySurvey
from euclid_polish_lab.population.census import files as census_files
from euclid_polish_lab.population.conditional_color_sfr_fit import fit_conditional_color_sfr_payload
from euclid_polish_lab.population.survey import galaxy_counts, galaxy_sizes

#: How the generator removes the noise from the colors, as the artifact names and describes it.
_COLOR_NOISE_REMOVAL = {
    ONE_GAUSSIAN: (
        "analytic_neighborhood_single_gaussian_extreme_deconvolution",
        "analytic neighbourhood deconvolution"),
    MEASURED_COLORS: (
        "measured_neighborhood_colors_with_maximum_likelihood_weights",
        "maximum-likelihood weights on the measured colours of the neighbourhood"),
}


def fit_euclid_joint_galaxy_candidate(
    *, color_noise_removal: str = ONE_GAUSSIAN, faint_colors: str = DEEPEST_ROWS,
) -> dict[str, Any]:
    """Fit the galaxy population to the stored Q1 queries and write it as the candidate.

    See :func:`euclid_joint_galaxy_payload`, which fits without writing.
    """
    payload = euclid_joint_galaxy_payload(color_noise_removal=color_noise_removal, faint_colors=faint_colors)
    write_artifact(joint_galaxy_candidate_path(), payload)
    return payload


def euclid_joint_galaxy_payload(
    *, color_noise_removal: str = ONE_GAUSSIAN, faint_colors: str = DEEPEST_ROWS,
) -> dict[str, Any]:
    """Fit the galaxy population to the stored Q1 queries.

    The VIS counts give the brightness, the joint bins of magnitude and Sersic radius give the sizes, and a
    forest over the sources of the census gives the NISP/VIS flux ratios with the star-formation rate.

    Parameters
    ----------
    color_noise_removal : {"one_gaussian", "measured_colors"}
        How the measurement noise is removed from the colors. ``measured_colors`` keeps the galaxies with
        rare colors, such as the red ones, which ``one_gaussian`` takes for noise.
    faint_colors : {"deepest_rows", "at_limit"}
        Where the colors come from beyond the magnitude at which half of the galaxies reach the VIS S/N of the
        color sample: the few rows beyond it, which are redder than the galaxies there, or the rows at it.

    Returns
    -------
    dict
        The candidate: the fitted laws, the curves of the
        calibration page, what the generator does with them, and where every number comes from.
    """
    survey = GalaxySurvey.read()
    fit = _fit(survey, color_noise_removal, faint_colors)
    core = {
        "version": JOINT_EUCLID_GALAXY_VERSION,
        "kind": JOINT_EUCLID_GALAXY_KIND,
        "valid": True,
        "validated": True,
        "fitted_magnitude_law": survey.fitted_magnitude_law.to_payload(),
        "magnitude_law": fit.magnitude_law.to_payload(),
        "radius_law": fit.radius_law.to_payload(),
        "aperture_fwhm_distribution": fit.aperture_fwhm.to_payload(),
        "color_sfr_model": fit.color_model,
        **plots(survey, fit),
        "generation": _generation(survey, fit),
        "provenance": _provenance(survey, fit),
    }
    fingerprint = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**core, "fingerprint": fingerprint, "active": False}


def _fit(survey: GalaxySurvey, color_noise_removal: str, faint_colors: str) -> GalaxyFit:
    sizes = survey.sizes
    radius_law = fit_linear_conditional_radius_law_from_binned_counts(
        sizes.magnitude_edges, sizes.log_radius_edges, sizes.selected_radii, sizes.expected_radii)
    aperture_fwhm = fit_conditional_aperture_fwhm_distribution(
        sizes.magnitude_edges,
        sizes.fwhm_edges,
        sizes.expected_fwhm,
        selection=f"{survey.size_payload['selection']}; {survey.size_payload['fwhm_selection']}",
    )
    magnitude_law, bright_diagnostics = fit_continuous_generation_magnitude_law(
        survey.fitted_magnitude_law,
        list(survey.count_bins),
        footprint_area_arcmin2=float(survey.count_payload["footprint_area_arcmin2"]),
        density_cap_arcmin2_mag=survey.counts.peak_density,
    )
    color_model, color_diagnostics = fit_conditional_color_sfr_payload(
        census_files.euclid_catalog_path(),
        census_files.euclid_catalog_meta_path(),
        radius_law=radius_law,
        expected_catalog_version=census_files.CATALOG_VERSION,
        noise_removal=color_noise_removal,
        faint_colors=faint_colors,
    )
    return GalaxyFit(
        magnitude_law=magnitude_law,
        bright_diagnostics=bright_diagnostics,
        radius_law=radius_law,
        aperture_fwhm=aperture_fwhm,
        color_model=color_model,
        color_diagnostics=color_diagnostics,
    )


def _generation(survey: GalaxySurvey, fit: GalaxyFit) -> dict[str, Any]:
    """What the sky generator draws from the fit, and in which order."""
    magnitude_law, radius_law = fit.magnitude_law, fit.radius_law
    return {
        "surface_density_arcmin2": magnitude_law.integrated_density(),
        "differential_density_cap_arcmin2_mag": magnitude_law.density_cap_arcmin2_mag,
        "differential_density_cap_source": "maximum_observed_q1_vis_2fwhm_differential_density",
        "density_cap_observed_magnitude": survey.counts.peak_magnitude,
        "break_magnitude": magnitude_law.break_magnitude,
        "fitted_surface_density_arcmin2": survey.fitted_magnitude_law.integrated_density(),
        "vis_magnitude_min": magnitude_law.mag_bright,
        "vis_magnitude_max": magnitude_law.mag_faint,
        "fitted_vis_magnitude_max": survey.fitted_magnitude_law.mag_faint,
        "faint_end_policy": (
            "continuous_three_slope_bright_bridge_then_fitted_main_then_flat_at_observed_q1_peak"),
        "faint_radius_policy": "straight_truncated_gaussian_at_all_magnitudes_no_tail",
        "radius_semantics": "circularized_sersic_half_light_radius",
        "radius_min_arcsec": 10.0 ** radius_law.log_radius_min,
        "radius_max_arcsec": 10.0 ** radius_law.log_radius_max,
        "sampling_order": (
            "radius_marginal_then_brightness_given_radius_then_colors_sfr_given_brightness_and_radius"),
        "color_sampling": "empirical_forest_row_resampling_given_vis_2fwhm_and_re",
        "color_deconvolution": _COLOR_NOISE_REMOVAL[_color_noise_removal(fit)][0],
        "color_rendering": (
            "preserve_sampled_observed_Re_then_exact_VIS_2FWHM_"
            "normalization_then_per_band_nisp_over_vis_ratio_scalars"),
        "redshift_sampling": "none_redshift_enters_implicitly_through_empirical_colors",
        "sfr_morphology_matching": "global_log_sfr_rank_kernel_ess64_balanced",
        "lens_color_policy": "achromatic_tolman_dimming_plus_class_conditioned_empirical_colors",
        "aperture_fwhm_sampling": "MER_FWHM_given_sampled_VIS_2FWHM_magnitude",
        "aperture_fwhm_min_arcsec": fit.aperture_fwhm.minimum_arcsec,
        "aperture_fwhm_max_arcsec": fit.aperture_fwhm.maximum_arcsec,
        "morphology_assignment": "sfr_rank_matched_tng_atlas",
        "position_process": "homogeneous_poisson",
    }


def _provenance(survey: GalaxySurvey, fit: GalaxyFit) -> dict[str, Any]:
    """Where each part of the fit comes from."""
    sizes = survey.size_payload
    return {
        "brightness": (
            "Q1 MER + PHZ VIS 2FWHM continuous three-slope bright "
            "bridge with fixed joins, fitted main count line, and a "
            "faint tail held at the maximum observed Q1 differential "
            "density"
        ),
        "radius": (
            "Q1 MER morphology circularized VIS Sersic radius "
            "R_e,major sqrt(q), bounded joint magnitude x log-radius "
            "bins joined to PHZ"
        ),
        "radius_model": (
            "one straight magnitude-dependent truncated Gaussian in "
            "log10 circularized Sersic radius over 0.03--10 arcsec; "
            "no bright break and no generated broad tail"
        ),
        "aperture_fwhm": (
            "Q1 MER catalogue FWHM used by A-PHOT, sampled from the "
            "aggregate magnitude x FWHM histogram conditional on the "
            "same VIS 2FWHM brightness assigned to the synthetic galaxy"
        ),
        "aperture_fwhm_model": (
            "empirical 0.025-arcsec bins with nearest observed "
            "magnitude-bin continuation outside populated support"
        ),
        **_color_provenance(fit),
        "radius_selection": str(sizes["selection"]),
        "radius_acquisition": str(sizes["acquisition"]),
        "cosmos_used": False,
        "object_catalog_used": True,
        "random_cones_used": bool((read_json(census_files.euclid_catalog_meta_path()) or {}).get("cones")),
        "q1_counts_sha256": file_sha256(galaxy_counts.q1_galaxy_counts_path()),
        "q1_brightness_fit_sha256": file_sha256(galaxy_counts.q1_galaxy_fit_path()),
        "q1_radius_statistics_sha256": file_sha256(galaxy_sizes.q1_galaxy_radius_statistics_path()),
        "radius_magnitude_bins": len(sizes["magnitude_bins"]),
        "radius_histogram_bins": len(sizes["radius_bins"]),
        "joint_populated_bins": len(sizes["joint_bins"]),
        "fwhm_histogram_bins": len(sizes["fwhm_bins"]),
        "magnitude_fwhm_populated_bins": len(sizes["magnitude_fwhm_bins"]),
    }


def _color_noise_removal(fit: GalaxyFit) -> str:
    """The noise removal of the fitted color model; a model that names none uses one Gaussian."""
    return str(fit.color_model.get("noise_removal", ONE_GAUSSIAN))


def _color_provenance(fit: GalaxyFit) -> dict[str, Any]:
    model, diagnostics = fit.color_model, fit.color_diagnostics
    beyond = (f"galaxies fainter than VIS {model['faint_limit_mag']:.1f} take the colours at that magnitude; "
              if model.get("faint_colors") == AT_LIMIT else "")
    return {
        "colors": (
            "empirical NISP/VIS 2FWHM flux ratios plus PHZ SFR "
            "resampled from real Q1 rows through a conditional forest; "
            f"measurement noise removed by {_COLOR_NOISE_REMOVAL[_color_noise_removal(fit)][1]}; {beyond}"
            "no per-galaxy redshift is assigned"
        ),
        "color_selection": model["selection"],
        "color_weight_policy": model["weight_policy"],
        "color_catalog_version": model["catalog_version"],
        "color_catalog_sha256": model["catalog_sha256"],
        "color_calibration_fingerprint": model["calibration_fingerprint"],
        "color_catalog_rows": diagnostics["catalog_rows"],
        "color_selected_rows": diagnostics["selected_rows"],
        "color_selected_galaxy_weight": diagnostics["selected_galaxy_weight"],
        "color_sfr_valid_weight_fraction": diagnostics["sfr_valid_weight_fraction"],
        "color_resolved_radius_weight_fraction": diagnostics["resolved_radius_weight_fraction"],
        "color_negative_ratio_row_fraction": diagnostics["negative_ratio_row_fraction"],
        "color_quenched_weight_fraction": diagnostics["quenched_weight_fraction"],
        "color_sklearn_version": model["sklearn_version"],
    }
