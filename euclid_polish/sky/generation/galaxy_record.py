"""What the source catalog and the field metadata say about a drawn galaxy and its population."""

from __future__ import annotations

import math
from typing import Any

from euclid_polish.config import Config
from euclid_polish.sky.generation.cosmos_tng_prior import (
    CosmosTngDraw,
    CosmosTngPrior,
    JointGalaxyPopulationPrior,
)
from euclid_polish.sky.generation.phz_galaxy_prior import PhzGalaxyPopulationPrior
from euclid_polish.sky.generation.tng_donors import DonorPick
from euclid_polish.tng.types import RenderedTNG

_NAN = float("nan")

#: The populations that a scene can draw its galaxies from.
GalaxyPrior = CosmosTngPrior | JointGalaxyPopulationPrior | PhzGalaxyPopulationPrior


def population_fields(prior: GalaxyPrior | None, galaxy_density_arcmin2: float) -> dict[str, float]:
    """Density and magnitude law of the galaxies. Fields that the prior does not have are NaN."""
    law = getattr(prior, "magnitude_law", None)
    return {
        "galaxy_density_arcmin2": float(galaxy_density_arcmin2),
        "galaxy_prior_density_arcmin2": float(
            getattr(prior, "surface_density_arcmin2", galaxy_density_arcmin2)),
        "galaxy_vis_magnitude_max": float(getattr(law, "mag_faint", _NAN)),
        "galaxy_magnitude_break": float(getattr(law, "break_magnitude", _NAN)),
        "galaxy_faint_density_cap_arcmin2_mag": float(getattr(law, "density_cap_arcmin2_mag", _NAN)),
    }


def population_label(prior: GalaxyPrior) -> str:
    """Name of the population in the records."""
    return getattr(prior, "population_label", "cosmos2025_joint")


def galaxy_record(draw: CosmosTngDraw, pick: DonorPick, rendered: RenderedTNG, *,
                  position: tuple[float, float], off_field: bool, prior: GalaxyPrior,
                  galaxy_density_arcmin2: float) -> dict[str, Any]:
    """The record of one galaxy on the scene. Its keys are the columns of the source catalog and more."""
    trace = rendered.record_fields()
    return {
        "type": "galaxy",
        "render": "tng",
        "off_field": bool(off_field),
        "x_pix": float(position[0]),
        "y_pix": float(position[1]),
        "subhalo_id": trace["subhalo_id"],
        "orientation": trace["orientation"],
        "rebin_factor": trace["rebin_factor"],
        "rot_angle": trace["rot_angle"],
        "arbitrary_rotation": trace["arbitrary_rotation"],
        "catalog_id": draw.catalog_id,
        "z": draw.z,
        "mass_scale": 1.0,
        **_morphology_fields(draw, pick),
        **_color_fields(draw, trace),
        **population_fields(prior, galaxy_density_arcmin2),
        "population_prior": population_label(prior),
        "mag_hst_f814w": draw.mag_hst_f814w,
        "target_vis_mag": draw.target_vis_mag,
        "magnitude_fit_fingerprint": str(getattr(prior, "fingerprint", "")),
        **_floats(trace, "target_vis_2fwhm_mag", "target_vis_2fwhm_flux_e", "achieved_vis_2fwhm_mag",
                  "achieved_vis_2fwhm_flux_e", "mer_photometric_fwhm_arcsec", "aperture_radius_arcsec",
                  "aperture_diameter_arcsec", "aperture_psf_fwhm_arcsec"),
        "aperture_psf_source": str(trace.get("aperture_psf_source", "")),
        "brightness_transfer": draw.brightness_transfer,
        **_floats(trace, "brightness_scale", "drift_eps", "target_re_arcsec", "apparent_re_arcsec",
                  "achieved_re_arcsec", "native_halflight_px", "radius_scale_factor"),
        "radius_rendering": str(trace.get("radius_rendering", "")),
        "radius_renderer_fingerprint": str(trace.get("radius_renderer_fingerprint", "")),
        "radius_manifest_fingerprint": str(trace.get("radius_manifest_fingerprint", "")),
        "render_support_clipped": bool(trace.get("render_support_clipped", False)),
        "tng_render_trace": trace,
        "re_arcsec": draw.re_arcsec,
        "imputed_size": draw.imputed_size,
        "flux_e_per_band": [float(trace["flux_e_per_band"][band]) for band in Config.LR_INPUT_BAND_NAMES],
    }


def _floats(trace: dict[str, Any], *names: str) -> dict[str, float]:
    return {name: float(trace.get(name, _NAN)) for name in names}


def _morphology_fields(draw: CosmosTngDraw, pick: DonorPick) -> dict[str, Any]:
    by_sfr = math.isfinite(pick.target_sfr_rank)
    return {
        "native_tng_logmass": pick.native_tng_logmass,
        "native_tng_sfr": pick.native_tng_sfr,
        "native_tng_logssfr": pick.native_tng_logssfr,
        "native_tng_zero_sfr": pick.native_tng_zero_sfr,
        "morphology_proxy_logmass": pick.proxy_logmass,
        "target_mass_quantile": pick.target_mass_quantile,
        "target_ssfr_quantile": pick.target_ssfr_quantile,
        "target_logmass": draw.logmass,
        "target_logssfr": draw.logssfr,
        "logmass": draw.logmass,
        "physical_model_fingerprint": draw.physical_model_fingerprint,
        "tng_mass_quantile": pick.tng_mass_quantile,
        "tng_ssfr_quantile": pick.tng_ssfr_quantile,
        "morphology_mass_quantile_delta": pick.tng_mass_quantile - pick.target_mass_quantile,
        "morphology_ssfr_quantile_delta": pick.tng_ssfr_quantile - pick.target_ssfr_quantile,
        "morphology_selection_probability": pick.selection_probability,
        "morphology_effective_donors": pick.effective_donors,
        "morphology_kernel_bandwidth_quantile": pick.sfr_bandwidth if by_sfr else pick.mass_bandwidth,
        "morphology_mass_kernel_bandwidth_quantile": pick.mass_bandwidth,
        "morphology_ssfr_kernel_bandwidth_quantile": pick.ssfr_bandwidth,
        # Picks of this donor since the last reset_donor_balance (this
        # generation shard or serial split), including this one.
        "morphology_worker_use_count": pick.use_count,
        "morphology_activity_class": pick.activity_class,
        "morphology_target_sfr_rank": pick.target_sfr_rank,
        # The donor's own rank is recorded only where it decided the pick.
        "morphology_tng_sfr_rank": pick.tng_sfr_rank if by_sfr else _NAN,
        "morphology_sfr_rank_delta": pick.tng_sfr_rank - pick.target_sfr_rank,
        "morphology_sfr_kernel_bandwidth_quantile": pick.sfr_bandwidth,
    }


def _color_fields(draw: CosmosTngDraw, trace: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_ratio_y": float(draw.ratio_y),
        "target_ratio_j": float(draw.ratio_j),
        "target_ratio_h": float(draw.ratio_h),
        "vis_minus_y_mag": float(draw.vis_minus_y),
        "y_j_color_mag": float(draw.y_minus_j),
        "j_h_color_mag": float(draw.j_minus_h),
        "sfr_log10": float(draw.sfr_log10),
        "sfr_rank": float(draw.sfr_rank),
        "sfr_class": str(draw.sfr_class),
        "sfr_borrowed": bool(draw.sfr_borrowed),
        "color_pooling": str(draw.color_pooling),
        "color_neighborhood_rows": int(draw.color_neighborhood_rows),
        "color_calibration_fingerprint": str(trace.get("color_calibration_fingerprint", "")),
    }
