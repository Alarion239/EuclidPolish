"""The fitted galaxy population, read back and checked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.population.active_calibration import read_calibration
from euclid_polish.population.calibration.artifacts import joint_galaxy_candidate_path
from euclid_polish.population.conditional_color_sfr import (
    COLOR_SFR_SUPPORTED_VERSIONS,
    ConditionalColorSFRSampler,
)
from euclid_polish.population.euclid_galaxy_prior import (
    APERTURE_FWHM_MODEL_VERSION,
    BRIGHT_BRIDGE_JOIN_MAGNITUDES,
    JOINT_EUCLID_GALAXY_KIND,
    JOINT_EUCLID_GALAXY_VERSION,
    RADIUS_MODEL_VERSION,
    ConditionalApertureFWHMDistribution,
    ConditionalRadiusLaw,
)
from euclid_polish.population.magnitude_law import (
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    StraightMagnitudeLaw,
)

# The v15 candidate carries the exported colour+SFR forest (~20 MB), so the
# dashboard cannot afford to re-read and re-validate it on every poll. The
# cache key is the file identity; ``_write`` replaces atomically, so a refit
# always changes it.
_JOINT_CANDIDATE_CACHE: dict[str, Any] = {"key": None, "value": None}


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except OSError:
        return None
    return (status.st_mtime_ns, status.st_size)


def joint_galaxy_candidate() -> dict[str, Any] | None:
    """Return the persisted, structurally validated joint-galaxy candidate."""
    identity = _file_identity(joint_galaxy_candidate_path())
    if identity is not None and _JOINT_CANDIDATE_CACHE["key"] == identity:
        return _JOINT_CANDIDATE_CACHE["value"]
    value = _validated_joint_galaxy_candidate()
    _JOINT_CANDIDATE_CACHE["key"] = identity
    _JOINT_CANDIDATE_CACHE["value"] = value
    return value


def _validated_joint_galaxy_candidate() -> dict[str, Any] | None:
    source = read_calibration(joint_galaxy_candidate_path())
    if not source:
        return None
    try:
        fitted_magnitude_law = StraightMagnitudeLaw.from_payload(
            source["fitted_magnitude_law"]
        )
        magnitude_law = (
            ContinuousBrightBridgeFaintCappedMagnitudeLaw.from_payload(
                source["magnitude_law"]
            )
        )
        radius_law = ConditionalRadiusLaw.from_payload(source["radius_law"])
        aperture_fwhm = ConditionalApertureFWHMDistribution.from_payload(
            source["aperture_fwhm_distribution"]
        )
        color_sampler = ConditionalColorSFRSampler(source["color_sfr_model"])
        density = float(source["generation"]["surface_density_arcmin2"])
        density_cap = float(
            source["generation"]["differential_density_cap_arcmin2_mag"]
        )
        break_magnitude = float(source["generation"]["break_magnitude"])
        magnitude_plot = source["magnitude_plot"]
        radius_plot = source["plots"]["radius"]
        relation_plot = source["plots"]["conditional_radius"]
        magnitude_x = np.asarray(magnitude_plot["law"]["x"], dtype=np.float64)
        magnitude_density = np.asarray(
            magnitude_plot["law"]["density"], dtype=np.float64,
        )
        generation_x = np.asarray(
            magnitude_plot["generation_law"]["x"], dtype=np.float64,
        )
        generation_density = np.asarray(
            magnitude_plot["generation_law"]["density"], dtype=np.float64,
        )
        radius_x = np.asarray(radius_plot["x"], dtype=np.float64)
        radius_density = np.asarray(radius_plot["density"], dtype=np.float64)
        q1_weighted_radius_density = np.asarray(
            radius_plot["q1_weighted_density"], dtype=np.float64,
        )
        relation_x = np.asarray(relation_plot["magnitude"], dtype=np.float64)
        relation_mean = np.asarray(
            relation_plot["model_mean_log10_arcsec"], dtype=np.float64,
        )
        fwhm_plot = source["plots"]["conditional_aperture_fwhm"]
        fwhm_magnitude = np.asarray(
            fwhm_plot["magnitude"], dtype=np.float64,
        )
        fwhm_mean = np.asarray(
            fwhm_plot["model_mean_arcsec"], dtype=np.float64,
        )
        colors_plot = source["plots"]["conditional_colors"]
        color_magnitude = np.asarray(
            colors_plot["magnitude"], dtype=np.float64,
        )
        color_mean_vis_minus_y = np.asarray(
            colors_plot["model_mean_vis_minus_y"], dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError):
        return None
    if (
        source.get("version") != JOINT_EUCLID_GALAXY_VERSION
        or source.get("kind") != JOINT_EUCLID_GALAXY_KIND
        or radius_law.version != RADIUS_MODEL_VERSION
        or aperture_fwhm.version != APERTURE_FWHM_MODEL_VERSION
        or int(source["color_sfr_model"].get("version") or 0)
        not in COLOR_SFR_SUPPORTED_VERSIONS
        or color_sampler.row_count < 2
        or len(str(source.get("fingerprint") or "")) != 64
        or not source.get("valid")
        or not np.isclose(density, magnitude_law.integrated_density())
        or not np.isclose(
            density_cap,
            magnitude_law.density_cap_arcmin2_mag,
        )
        or not np.isclose(break_magnitude, magnitude_law.break_magnitude)
        or magnitude_law.straight_law != fitted_magnitude_law
        or not np.allclose(
            magnitude_law.bright_join_magnitudes,
            BRIGHT_BRIDGE_JOIN_MAGNITUDES,
            rtol=0.0,
            atol=1e-12,
        )
        or magnitude_x.size < 2
        or magnitude_x.shape != magnitude_density.shape
        or generation_x.size < 3
        or generation_x.shape != generation_density.shape
        or radius_x.size < 2
        or radius_x.shape != radius_density.shape
        or radius_x.shape != q1_weighted_radius_density.shape
        or relation_x.size < 2
        or relation_x.shape != relation_mean.shape
        or fwhm_magnitude.size < 2
        or fwhm_magnitude.shape != fwhm_mean.shape
        or color_magnitude.size < 2
        or color_magnitude.shape != color_mean_vis_minus_y.shape
        or not np.all(np.isfinite(magnitude_x))
        or not np.all(np.isfinite(magnitude_density) & (magnitude_density > 0.0))
        or not np.all(np.isfinite(generation_x))
        or not np.all(
            np.isfinite(generation_density) & (generation_density >= 0.0)
        )
        or not np.any(generation_density > 0.0)
        or not np.allclose(generation_density, magnitude_law.density(generation_x))
        or not np.all(np.isfinite(radius_x))
        or not np.all(np.isfinite(radius_density) & (radius_density >= 0.0))
        or not np.all(
            np.isfinite(q1_weighted_radius_density)
            & (q1_weighted_radius_density >= 0.0)
        )
        or not np.all(np.isfinite(relation_x))
        or not np.all(np.isfinite(relation_mean))
        or not np.all(np.isfinite(fwhm_magnitude))
        or not np.all(np.isfinite(fwhm_mean) & (fwhm_mean > 0.0))
        or not np.all(np.isfinite(color_magnitude))
        or not np.all(np.isfinite(color_mean_vis_minus_y))
    ):
        return None
    return source
