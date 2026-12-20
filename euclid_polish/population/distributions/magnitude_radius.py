"""Maps of magnitude and size for the survey, the synthetic fields and the fitted population."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from euclid_polish.population.calibration.galaxy_candidate import joint_galaxy_candidate
from euclid_polish.population.distributions.contours import mass_fraction_contours
from euclid_polish.population.euclid_galaxy_prior import ConditionalRadiusLaw, joint_density_grid
from euclid_polish.population.magnitude_law import ContinuousBrightBridgeFaintCappedMagnitudeLaw
from euclid_polish.population.survey.galaxy_sizes import read_q1_galaxy_radius_statistics

JOINT_CONTOUR_MASS_FRACTIONS = (
    0.999, 0.995, 0.99, 0.95, 0.80, 0.50, 0.10,
)


def _joint_contours(
    density: np.ndarray,
    cell_mass: np.ndarray,
    magnitude_center: np.ndarray,
    log_radius_center: np.ndarray,
) -> list[dict[str, Any]]:
    """Trace plot-ready 10/50/80/95/99/99.5/99.9-percent contours."""
    return mass_fraction_contours(
        density, cell_mass, magnitude_center, log_radius_center,
        JOINT_CONTOUR_MASS_FRACTIONS,
    )


def _joint_map(
    *,
    key: str,
    label: str,
    detail: str,
    color: str,
    magnitude_edges: np.ndarray,
    log_radius_edges: np.ndarray,
    cell_mass_arcmin2: np.ndarray,
    rows: int | None = None,
    contour_smoothing_sigma_bins: float = 0.0,
) -> dict[str, Any]:
    """Convert one joint population histogram to a common map contract."""
    mass = np.asarray(cell_mass_arcmin2, dtype=np.float64)
    expected_shape = (
        magnitude_edges.size - 1,
        log_radius_edges.size - 1,
    )
    if mass.shape != expected_shape or not np.all(
        np.isfinite(mass) & (mass >= 0.0)
    ):
        raise ValueError(f"{key} joint magnitude-radius grid is malformed")
    magnitude_width = np.diff(magnitude_edges)
    log_radius_width = np.diff(log_radius_edges)
    density = np.divide(
        mass,
        magnitude_width[:, None] * log_radius_width[None, :],
        out=np.zeros_like(mass),
        where=(
            magnitude_width[:, None] * log_radius_width[None, :]
        ) > 0.0,
    )
    contour_mass = mass
    contour_density = density
    if contour_smoothing_sigma_bins > 0.0:
        contour_mass = gaussian_filter(
            mass,
            sigma=float(contour_smoothing_sigma_bins),
            mode="constant",
            cval=0.0,
        )
        smoothed_total = float(np.sum(contour_mass))
        if smoothed_total <= 0.0 or not np.isfinite(smoothed_total):
            raise ValueError(f"{key} smoothed contour grid is malformed")
        contour_mass *= float(np.sum(mass)) / smoothed_total
        contour_density = np.divide(
            contour_mass,
            magnitude_width[:, None] * log_radius_width[None, :],
            out=np.zeros_like(contour_mass),
            where=(
                magnitude_width[:, None] * log_radius_width[None, :]
            ) > 0.0,
        )
    magnitude_center = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    log_radius_center = 0.5 * (
        log_radius_edges[:-1] + log_radius_edges[1:]
    )
    return {
        "key": key,
        "label": label,
        "detail": detail,
        "color": color,
        "density": density.tolist(),
        "surface_density_arcmin2": float(np.sum(mass)),
        "rows": rows,
        "contour_smoothing_sigma_bins": contour_smoothing_sigma_bins,
        "contours": _joint_contours(
            contour_density,
            contour_mass,
            magnitude_center,
            log_radius_center,
        ),
    }


def magnitude_radius_maps(
    synthetic: dict[str, Any],
) -> dict[str, Any]:
    """Build Q1, current-field, and active-model maps on the native Q1 grid."""
    try:
        q1 = read_q1_galaxy_radius_statistics()
        magnitude_edges = np.asarray(q1["magnitude_edges"], dtype=np.float64)
        radius_edges = np.asarray(q1["radius_edges_arcsec"], dtype=np.float64)
        area_arcmin2 = float(q1["footprint_area_arcmin2"])
        joint_bins = q1["joint_bins"]
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "available": False,
            "detail": f"Q1 joint magnitude-radius aggregate unavailable: {exc}",
        }
    log_radius_edges = np.log10(radius_edges)
    shape = (magnitude_edges.size - 1, radius_edges.size - 1)
    q1_mass = np.zeros(shape, dtype=np.float64)
    try:
        for item in joint_bins:
            q1_mass[
                int(item["magnitude_bin"]), int(item["radius_bin"]),
            ] += float(item["expected_radii"]) / area_arcmin2
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        return {
            "available": False,
            "detail": f"Q1 joint magnitude-radius aggregate is malformed: {exc}",
        }

    maps = [
        _joint_map(
            key="q1",
            label="Q1 MER + PHZ",
            detail=(
                "Aggregate PHZ-weighted VIS 2FWHM magnitude × clean "
                "circularized VIS Sérsic Rₑ brackets"
            ),
            color="#737373",
            magnitude_edges=magnitude_edges,
            log_radius_edges=log_radius_edges,
            cell_mass_arcmin2=q1_mass,
        ),
    ]

    synthetic_magnitude = np.asarray(
        synthetic.pop("_joint_vis_2fwhm_mag", []), dtype=np.float64,
    )
    synthetic_radius = np.asarray(
        synthetic.pop("_joint_re_arcsec", []), dtype=np.float64,
    )
    synthetic_area = float(
        synthetic.get("_joint_area_arcmin2")
        or synthetic.get("area_arcmin2")
        or 0.0
    )
    valid = (
        np.isfinite(synthetic_magnitude)
        & np.isfinite(synthetic_radius)
        & (synthetic_radius > 0.0)
    )
    if synthetic_area > 0.0 and np.any(valid):
        synthetic_count = np.histogram2d(
            synthetic_magnitude[valid],
            np.log10(synthetic_radius[valid]),
            bins=(magnitude_edges, log_radius_edges),
        )[0]
        maps.append(_joint_map(
            key="synthetic",
            label=str(
                synthetic.get("_joint_label")
                or "Current generated galaxies"
            ),
            detail=(
                str(
                    synthetic.get("_joint_detail")
                    or (
                        "Actual test + validation VIS 2FWHM source-record "
                        "magnitude × requested circularized Sérsic Rₑ draws"
                    )
                )
                + "; contours use one-bin smoothing to resolve the sparse "
                "empirical outskirts"
            ),
            color="#0072b2",
            magnitude_edges=magnitude_edges,
            log_radius_edges=log_radius_edges,
            cell_mass_arcmin2=synthetic_count / synthetic_area,
            rows=int(np.count_nonzero(valid)),
            contour_smoothing_sigma_bins=1.0,
        ))

    candidate = joint_galaxy_candidate()
    if candidate:
        try:
            magnitude_law = (
                ContinuousBrightBridgeFaintCappedMagnitudeLaw.from_payload(
                    candidate["magnitude_law"],
                )
            )
            radius_law = ConditionalRadiusLaw.from_payload(
                candidate["radius_law"],
            )
            model_mass = joint_density_grid(
                magnitude_law,
                radius_law,
                magnitude_edges=magnitude_edges,
                log_radius_edges=log_radius_edges,
            )["density"]
            maps.append(_joint_map(
                key="model",
                label="Active generation law",
                detail=(
                    "Analytical VIS 2FWHM count law × conditional "
                    "circularized Sérsic Rₑ probability"
                ),
                color="#d55e00",
                magnitude_edges=magnitude_edges,
                log_radius_edges=log_radius_edges,
                cell_mass_arcmin2=model_mass,
            ))
        except (KeyError, TypeError, ValueError):
            pass

    positive = np.concatenate([
        np.asarray(item["density"], dtype=np.float64).ravel()
        for item in maps
    ])
    positive = positive[np.isfinite(positive) & (positive > 0.0)]
    return {
        "available": len(maps) >= 2,
        "magnitude_edges": magnitude_edges.tolist(),
        "log_radius_edges": log_radius_edges.tolist(),
        "density_unit": "objects arcmin⁻² mag⁻¹ dex⁻¹",
        "contour_mass_fractions": list(JOINT_CONTOUR_MASS_FRACTIONS),
        "shared_density_max": float(np.max(positive)) if positive.size else 1.0,
        "maps": maps,
        "detail": (
            "All maps use the Q1 bin grid; contours enclose 10%, 50%, 80%, "
            "95%, 99%, 99.5%, and 99.9% of each map's own surface-density "
            "mass."
        ),
    }
