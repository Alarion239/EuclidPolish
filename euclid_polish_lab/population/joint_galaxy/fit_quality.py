"""The fitted parameters as a table, and whether the fit may be used."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from euclid_polish_lab.population.joint_galaxy.survey_fit import SurveyFit

#: A reduced deviance above this is a mismatch of the model, not noise.
_MAX_REDUCED_DEVIANCE = 5.0
_MAX_COSMIC_VARIANCE_SCATTER = 0.20

#: Key, label and unit of the fitted values, in the order of their errors.
_LUMINOSITY_PARAMETERS = (
    ("log_phi_star", "ln phi* at z=0", "ln(Mpc^-3 mag^-1)"),
    ("m_star_0", "effective M* at z=0", "mag"),
    ("alpha", "faint-end slope alpha", ""),
    ("m_star_log1pz_slope", "M* evolution Q", "mag / log10(1+z)"),
    ("log_phi_log1pz_slope", "density evolution P", "power of (1+z)"),
    ("alpha_log1pz_slope", "alpha evolution", "per log10(1+z)"),
    ("m_star_log1pz_quadratic", "M* evolution Q2", "mag / log10(1+z)^2"),
    ("log_phi_log1pz_quadratic", "density evolution P2", "power / log10(1+z)"),
)
_SIZE_PARAMETERS = (
    ("log10_r0_kpc", "log10 R0", "kpc"),
    ("size_magnitude_slope", "size-luminosity slope", "dex / mag"),
    ("size_log1pz_slope", "size evolution", "dex / log10(1+z)"),
    ("size_magnitude_curvature", "size-luminosity curvature", "dex / mag^2"),
    ("size_magnitude_redshift_interaction", "size luminosity-redshift interaction",
     "dex / mag / log10(1+z)"),
    ("size_scatter_dex", "intrinsic log-size scatter", "dex"),
    ("size_scatter_magnitude_slope", "log-size scatter magnitude slope", "per mag"),
)
_RESPONSE_PARAMETERS = (
    ("population_scale", "Euclid field normalization", "ratio"),
    ("vis_minus_f814w_mag", "VIS-F814W offset", "mag"),
    ("magnitude_slope", "VIS magnitude slope", ""),
    ("scatter_mag", "intrinsic F814W-to-VIS scatter", "mag"),
    ("size_scale", "MER size-proxy scale", "ratio"),
    ("size_floor_arcsec", "MER size-proxy floor", "arcsec"),
    ("completeness_m50", "point-source m50", "AB mag"),
    ("completeness_width_mag", "completeness width", "mag"),
    ("surface_brightness_penalty", "surface-brightness penalty", "logit / mag arcsec^-2"),
)


def parameter_rows(fit: SurveyFit) -> list[dict[str, Any]]:
    """One row per fitted value, with its label, unit and 1-sigma error where the fit gives one."""
    luminosity, size, response = fit.luminosity, fit.size, fit.response
    response_group = "Euclid observation response"
    return [
        *_rows("intrinsic luminosity function", _LUMINOSITY_PARAMETERS,
               luminosity.parameters, luminosity.standard_errors),
        {
            "group": "count covariance",
            "key": "cosmic_variance_fractional_scatter",
            "label": "extra-Poisson fractional scatter tau",
            "value": float(luminosity.cosmic_variance_fractional_scatter),
            "standard_error": None,
            "unit": "fraction per COSMOS z-m cell",
        },
        *_rows("intrinsic size relation", _SIZE_PARAMETERS, (
            size.log10_r0_kpc, size.magnitude_slope, size.log1pz_slope, size.magnitude_curvature,
            size.magnitude_redshift_interaction, size.scatter_dex, size.scatter_magnitude_slope,
        ), size.standard_errors),
        *_rows(response_group, _RESPONSE_PARAMETERS,
               [getattr(response, key) for key, _label, _unit in _RESPONSE_PARAMETERS],
               response.standard_errors),
        {
            "group": response_group,
            "key": "measurement_flux_error_uJy",
            "label": "catalogue VIS aperture-flux error",
            "value": float(response.measurement_flux_error_uJy),
            "standard_error": None,
            "unit": "microJy; empirical weighted median",
        },
    ]


def _rows(
    group: str, names: Sequence[tuple[str, str, str]], values: Sequence[float], errors: Sequence[float],
) -> list[dict[str, Any]]:
    return [{
        "group": group, "key": key, "label": label, "value": float(value),
        "standard_error": float(error) if np.isfinite(error) else None, "unit": unit,
    } for (key, label, unit), value, error in zip(names, values, errors, strict=True)]


def fit_quality(
    fit: SurveyFit, cross_validation: dict[str, Any], checks: dict[str, bool],
) -> dict[str, Any]:
    """Deviances, warnings and the verdict of a fit.

    Parameters
    ----------
    fit : SurveyFit
    cross_validation : dict
        The result of :func:`cross_validate_euclid_response`.
    checks : dict
        The checks of :func:`redshift_checks`. The fit is valid only when all of them pass and the
        smooth model matches both surveys.
    """
    luminosity, response = fit.luminosity, fit.response
    cosmos_overdispersed = luminosity.negative_binomial_deviance / max(1, luminosity.dof)
    euclid = response.poisson_deviance / max(1, response.dof)
    bright = response.bright_poisson_deviance / max(1, response.bright_dof)
    held_out = cross_validation["mean_reduced_poisson_deviance"]
    gates = {**checks, "existing_joint_fit": bool(
        cosmos_overdispersed <= _MAX_REDUCED_DEVIANCE and euclid <= _MAX_REDUCED_DEVIANCE)}
    valid = all(gates.values())
    warnings = [text for wrong, text in (
        (cosmos_overdispersed > _MAX_REDUCED_DEVIANCE,
         "a single smooth Schechter component does not capture all COSMOS "
         "redshift-magnitude structure"),
        (luminosity.cosmic_variance_fractional_scatter > _MAX_COSMIC_VARIANCE_SCATTER,
         "extra-Poisson COSMOS scatter is too large to interpret as pure "
         "cosmic variance; it also absorbs selection and model mismatch"),
        (euclid > _MAX_REDUCED_DEVIANCE,
         "the Euclid magnitude-size plane retains structure beyond the "
         "single lognormal size and selection response"),
        (bright > _MAX_REDUCED_DEVIANCE,
         "the frozen bright F814W-to-VIS transfer matches integrated counts "
         "but not every high-S/N magnitude bin"),
        (held_out > _MAX_REDUCED_DEVIANCE,
         "held-out Euclid cones confirm that the remaining magnitude-size "
         "structure is predictive mismatch, not only training overfit"),
        (True, "M_eff is F814W-DM(z); mean K-correction is absorbed by M* evolution"),
        (True, "Euclid SEMIMAJOR_AXIS is a detection-size proxy, not a half-light radius"),
        (True, "Euclid MER radii below 0.10 arcsec are left-censored; their exact "
               "proxy values do not enter the response likelihood"),
        (not valid, "PHZ activation gates failed: "
         + ", ".join(name for name, passed in gates.items() if not passed)),
    ) if wrong]
    return {
        "valid": valid,
        "cosmos_poisson_deviance": luminosity.poisson_deviance,
        "cosmos_dof": luminosity.dof,
        "cosmos_reduced_poisson_deviance": luminosity.poisson_deviance / max(1, luminosity.dof),
        "cosmos_negative_binomial_deviance": luminosity.negative_binomial_deviance,
        "cosmos_reduced_negative_binomial_deviance": cosmos_overdispersed,
        "euclid_poisson_deviance": response.poisson_deviance,
        "euclid_dof": response.dof,
        "euclid_reduced_poisson_deviance": euclid,
        "euclid_bright_transfer_poisson_deviance": response.bright_poisson_deviance,
        "euclid_bright_transfer_dof": response.bright_dof,
        "euclid_bright_transfer_reduced_poisson_deviance": bright,
        "euclid_cross_validated_reduced_poisson_deviance": held_out,
        "warnings": warnings,
        "phz_valid": valid,
        "phz_quality_gates": gates,
    }


def redshift_checks(
    euclid_meta: dict[str, Any], redshift_correction: dict[str, Any],
    conditionals: dict[str, Any], monte_carlo: dict[str, Any],
) -> dict[str, bool]:
    """The checks of the PHZ redshifts and of the mass and activity conditionals.

    Parameters
    ----------
    euclid_meta : dict
        The sidecar of the Euclid census, which counts the objects with PHZ values.
    redshift_correction, conditionals, monte_carlo : dict
        The results of :func:`fit_phz_redshift_correction`, :func:`fit_physical_conditionals` and
        :func:`validate_physical_conditionals`.
    """
    coverage = euclid_meta.get("phz_coverage") or {}
    improvement = (redshift_correction.get("cross_validation") or {}).get("mean_improvement_fraction")
    return {
        "classification_coverage": float(coverage.get("classification_fraction") or 0.0) >= 0.90,
        "redshift_pdf_coverage": float(coverage.get("valid_pdf_fraction") or 0.0) >= 0.80,
        "archive_pdf_provenance": bool(euclid_meta.get("phz_pdf_activation_eligible", True)),
        "pdf_normalization": bool(
            (euclid_meta.get("phz_quality") or {}).get("all_retained_pdfs_normalized")),
        "cross_validated_improvement": float(improvement or 0.0) >= 0.10,
        "redshift_cell_residual": (
            float(redshift_correction["median_absolute_fractional_residual"]) <= 0.20),
        "physical_effective_weight": bool(conditionals.get("all_cells_valid")),
        "physical_posterior_inputs": float(coverage.get("valid_physical_fraction") or 0.0) > 0.0,
        "monte_carlo_reproduction": bool(monte_carlo.get("valid")),
        "density_preservation": float(redshift_correction["density_change_fraction"]) <= 0.01,
    }
