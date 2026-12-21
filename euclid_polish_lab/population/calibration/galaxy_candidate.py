"""The fitted galaxy population, read back and checked."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    COLOR_SFR_SUPPORTED_VERSIONS,
    ConditionalColorSFRSampler,
)
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import (
    APERTURE_FWHM_MODEL_VERSION,
    BRIGHT_BRIDGE_JOIN_MAGNITUDES,
    JOINT_EUCLID_GALAXY_KIND,
    JOINT_EUCLID_GALAXY_VERSION,
    RADIUS_MODEL_VERSION,
    ConditionalApertureFWHMDistribution,
    ConditionalRadiusLaw,
)
from euclid_polish.sky.generation.priors.magnitude_law import (
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    StraightMagnitudeLaw,
)
from euclid_polish_lab.io import fs_stamp
from euclid_polish_lab.population.active_calibration import read_calibration
from euclid_polish_lab.population.calibration.artifacts import (
    active_joint_galaxy_path,
    joint_galaxy_candidate_path,
)


def joint_galaxy_candidate() -> dict[str, Any] | None:
    """The fitted galaxy population, or ``None`` when there is none that this code can use."""
    path = joint_galaxy_candidate_path()
    return _checked_candidate(fs_stamp.stat_key(path)) if path.is_file() else None


@lru_cache(maxsize=1)
def _checked_candidate(state: tuple) -> dict[str, Any] | None:
    """Read and check one state of the file.

    The file carries the color forest (about 20 MB) and the console asks for it at every poll.
    """
    source = read_calibration(Path(state[0]))
    if not source:
        return None
    try:
        usable = _is_current(source) and _laws_agree(source) and _curves_are_usable(source)
    except (KeyError, TypeError, ValueError):
        return None
    return source if usable else None


def _is_current(source: Mapping[str, Any]) -> bool:
    """Whether the artifact and each of its models have the versions that the generator reads."""
    return bool(
        source.get("version") == JOINT_EUCLID_GALAXY_VERSION
        and source.get("kind") == JOINT_EUCLID_GALAXY_KIND
        and source.get("valid")
        and len(str(source.get("fingerprint") or "")) == 64
        and ConditionalRadiusLaw.from_payload(source["radius_law"]).version == RADIUS_MODEL_VERSION
        and ConditionalApertureFWHMDistribution.from_payload(
            source["aperture_fwhm_distribution"]).version == APERTURE_FWHM_MODEL_VERSION
        and int(source["color_sfr_model"].get("version") or 0) in COLOR_SFR_SUPPORTED_VERSIONS
        and ConditionalColorSFRSampler(source["color_sfr_model"]).row_count >= 2
    )


def _laws_agree(source: Mapping[str, Any]) -> bool:
    """Whether the generation settings and the drawn curve follow from the stored magnitude laws."""
    law = ContinuousBrightBridgeFaintCappedMagnitudeLaw.from_payload(source["magnitude_law"])
    generation = source["generation"]
    curve = source["magnitude_plot"]["generation_law"]
    return bool(
        np.isclose(float(generation["surface_density_arcmin2"]), law.integrated_density())
        and np.isclose(
            float(generation["differential_density_cap_arcmin2_mag"]), law.density_cap_arcmin2_mag)
        and np.isclose(float(generation["break_magnitude"]), law.break_magnitude)
        and law.straight_law == StraightMagnitudeLaw.from_payload(source["fitted_magnitude_law"])
        and np.allclose(law.bright_join_magnitudes, BRIGHT_BRIDGE_JOIN_MAGNITUDES, rtol=0.0, atol=1e-12)
        and np.shape(curve["x"]) == np.shape(curve["density"])
        and np.allclose(
            np.asarray(curve["density"], dtype=np.float64),
            law.density(np.asarray(curve["x"], dtype=np.float64)))
    )


def _curves_are_usable(source: Mapping[str, Any]) -> bool:
    """Whether every curve that the calibration page draws has finite points of a possible size."""
    brightness, plots = source["magnitude_plot"], source["plots"]
    generated = _curve(brightness["generation_law"], "x", "density", points=3)
    radius = plots["radius"]
    return bool(
        np.all(_curve(brightness["law"], "x", "density") > 0.0)
        and np.all(generated >= 0.0)
        and np.any(generated > 0.0)
        and np.all(_curve(radius, "x", "density") >= 0.0)
        and np.all(_curve(radius, "x", "q1_weighted_density") >= 0.0)
        and _curve(plots["conditional_radius"], "magnitude", "model_mean_log10_arcsec").size
        and np.all(_curve(plots["conditional_aperture_fwhm"], "magnitude", "model_mean_arcsec") > 0.0)
        and _curve(plots["conditional_colors"], "magnitude", "model_mean_vis_minus_y").size
    )


def _curve(plot: Mapping[str, Any], x_name: str, y_name: str, *, points: int = 2) -> np.ndarray:
    """The heights of one curve; a ``ValueError`` unless it has enough finite points."""
    x = np.asarray(plot[x_name], dtype=np.float64)
    y = np.asarray(plot[y_name], dtype=np.float64)
    if x.size < points or x.shape != y.shape or not np.all(np.isfinite(x) & np.isfinite(y)):
        raise ValueError(f"the curve {y_name} of {x_name} is not usable")
    return y


def joint_galaxy_state() -> dict[str, Any]:
    candidate = joint_galaxy_candidate()
    active = read_calibration(active_joint_galaxy_path())
    return {
        "candidate": candidate,
        "active": active,
        "is_active": bool(
            candidate and active and candidate.get("valid")
            and candidate.get("fingerprint") == active.get("fingerprint")
        ),
    }
