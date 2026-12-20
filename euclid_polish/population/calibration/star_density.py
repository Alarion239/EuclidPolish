"""Comparison of measured, modeled and generated star densities."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish.population.calibration.star_counts_fit import GAIA_BIN_WIDTH_MAG, fixed_width_edges
from euclid_polish.population.calibration.star_noise import (
    COLOR_WINDOW_QUANTILES,
    MIN_NOISE_DONORS,
    noisy_magnitudes,
    star_noise_donors,
)
from euclid_polish.population.calibration.star_sample import GAIA_G_AB_MINUS_VEGA_MAG
from euclid_polish.population.magnitude_law import StraightMagnitudeLaw
from euclid_polish.population.survey.star_counts import read_q1_phz_star_counts
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior

_STAR_COLOR_PAIRS = (
    ("vis_y", "VIS − Y", "mag_vis", "mag_y_e"),
    ("vis_j", "VIS − J", "mag_vis", "mag_j_e"),
    ("vis_h", "VIS − H", "mag_vis", "mag_h_e"),
    ("y_j", "Y − J", "mag_y_e", "mag_j_e"),
    ("y_h", "Y − H", "mag_y_e", "mag_h_e"),
    ("j_h", "J − H", "mag_j_e", "mag_h_e"),
)


def _density_series(
    values: np.ndarray,
    bins: np.ndarray,
    *,
    area_arcmin2: float | None = None,
    total_density_arcmin2: float | None = None,
) -> list[float]:
    """Histogram values as an area density or a density-scaled model draw."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    counts, _ = np.histogram(finite, bins=bins)
    widths = np.diff(bins)
    if total_density_arcmin2 is not None:
        scale = float(total_density_arcmin2) / max(finite.size, 1)
    else:
        scale = 1.0 / max(float(area_arcmin2 or 0.0), 1e-20)
    return (counts.astype(np.float64) * scale / widths).tolist()


def _shared_color_edges(
    populations: list[np.ndarray], *, bin_count: int = 40,
) -> np.ndarray:
    finite = [
        values[np.isfinite(values)]
        for values in populations
        if values.size
    ]
    combined = np.concatenate(finite) if finite else np.asarray([], dtype=np.float64)
    if combined.size < 2:
        return np.linspace(-1.0, 1.0, bin_count + 1)
    lower, upper = np.quantile(combined, [0.005, 0.995])
    if not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
        lower, upper = float(np.min(combined)), float(np.max(combined))
    if upper <= lower:
        lower, upper = lower - 0.5, upper + 0.5
    padding = 0.03 * (upper - lower)
    return np.linspace(lower - padding, upper + padding, bin_count + 1)


def stellar_density_comparison(
    euclid_rows: list[dict[str, str]],
    gaia_rows: list[dict[str, str]],
    stellar_model: dict[str, Any],
    *,
    euclid_area_arcmin2: float,
    gaia_area_arcmin2: float,
    synthetic_rows: list[dict[str, str]] | None = None,
    synthetic_area_arcmin2: float = 0.0,
    synthetic_scope: str = "test + validation",
    sample_count: int = 50_000,
) -> dict[str, Any] | None:
    """Compare measured and generator stellar densities.

    The VIS panel shows the Q1 counts, the fitted law, the generated stars
    and, for comparison, the native Gaia G_AB counts with their own
    straight-region fit (``gaia_x`` / ``gaia`` / ``gaia_fit``). The colour
    panels carry no Gaia series.
    """
    if (
        euclid_area_arcmin2 <= 0.0 or gaia_area_arcmin2 <= 0.0
        or sample_count <= 0
    ):
        return None
    try:
        prior = EmpiricalStellarPrior.from_payload(stellar_model)
        model_density = float(stellar_model["population"]["density_arcmin2"])
        model_magnitude_law = StraightMagnitudeLaw.from_payload(
            stellar_model["population"]["magnitude_distribution"]
        )
        bright = float(stellar_model["population"]["mag_bright"])
        faint = float(stellar_model["population"]["mag_faint"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(model_density) or model_density <= 0.0 or faint <= bright:
        return None

    fingerprint = str(stellar_model.get("fingerprint") or "stellar-density")
    seed = int(hashlib.sha256(fingerprint.encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    model_vis = np.asarray([
        prior.sample_magnitude(rng)
        for _ in range(sample_count)
    ], dtype=np.float64)
    model_seds = [prior.sample(rng, magnitude) for magnitude in model_vis]
    model_bands = {
        name: np.asarray([sed.magnitudes[name] for sed in model_seds])
        for name in ("VIS", "Y_E", "J_E", "H_E")
    }

    euclid_fields = {
        "VIS": "mag_vis", "Y_E": "mag_y_e",
        "J_E": "mag_j_e", "H_E": "mag_h_e",
    }
    euclid_vis: list[float] = []
    euclid_color_rows: list[dict[str, float]] = []
    for row in euclid_rows:
        probability = finite(row.get("point_like_prob"))
        vis = finite(row.get("mag_vis"))
        if (
            row.get("type") != "star" or probability is None
            or probability < 0.9 or vis is None
        ):
            continue
        euclid_vis.append(vis)
        magnitudes = {
            name: finite(row.get(field))
            for name, field in euclid_fields.items()
        }
        if all(value is not None for value in magnitudes.values()):
            euclid_color_rows.append({
                name: float(value) for name, value in magnitudes.items()
                if value is not None
            })

    euclid_colors = {
        "vis_y": np.asarray([row["VIS"] - row["Y_E"] for row in euclid_color_rows]),
        "vis_j": np.asarray([row["VIS"] - row["J_E"] for row in euclid_color_rows]),
        "vis_h": np.asarray([row["VIS"] - row["H_E"] for row in euclid_color_rows]),
        "y_j": np.asarray([row["Y_E"] - row["J_E"] for row in euclid_color_rows]),
        "y_h": np.asarray([row["Y_E"] - row["H_E"] for row in euclid_color_rows]),
        "j_h": np.asarray([row["J_E"] - row["H_E"] for row in euclid_color_rows]),
    }
    synthetic_bands = {
        name: np.asarray([
            value
            for row in (synthetic_rows or [])
            if str(row.get("type", "")).strip().lower() == "star"
            if (value := finite(row.get(field))) is not None
        ], dtype=np.float64)
        for name, field in euclid_fields.items()
    }
    synthetic_complete = []
    for row in synthetic_rows or []:
        if str(row.get("type", "")).strip().lower() != "star":
            continue
        magnitudes = {
            name: finite(row.get(field))
            for name, field in euclid_fields.items()
        }
        if all(value is not None for value in magnitudes.values()):
            synthetic_complete.append({
                name: float(value) for name, value in magnitudes.items()
                if value is not None
            })
    # The Q1 colours are measured: noisy, and only over the VIS range of the
    # Euclid colour sample. The model's colour draws and the generated
    # stars are compared the same way: restricted to that VIS window and
    # given the Q1 flux errors (forward noised), so the widths compare. The
    # VIS law panel stays intrinsic.
    donor_vis, donor_sigma = star_noise_donors(euclid_rows)
    color_bands = model_bands
    color_model_density = model_density
    synthetic_color_bands = {
        name: np.asarray([row[name] for row in synthetic_complete], dtype=np.float64)
        for name in euclid_fields
    }
    if donor_vis.size >= MIN_NOISE_DONORS:
        window = np.quantile(donor_vis, COLOR_WINDOW_QUANTILES)
        in_window = (model_bands["VIS"] >= window[0]) & (model_bands["VIS"] <= window[1])
        color_bands = noisy_magnitudes(
            {name: values[in_window] for name, values in model_bands.items()},
            donor_vis, donor_sigma, rng,
        )
        color_model_density = model_density * float(np.mean(in_window))
        synthetic_in = (
            (synthetic_color_bands["VIS"] >= window[0])
            & (synthetic_color_bands["VIS"] <= window[1])
        )
        synthetic_color_bands = noisy_magnitudes(
            {name: values[synthetic_in] for name, values in synthetic_color_bands.items()},
            donor_vis, donor_sigma, rng,
        )
        model_color_noise: dict[str, Any] = {
            "applied": True, "donors": int(donor_vis.size),
            "vis_window": [round(float(window[0]), 2), round(float(window[1]), 2)],
        }
    else:
        model_color_noise = {
            "applied": False,
            "detail": (
                f"only {int(donor_vis.size)} Q1 colour stars carry flux errors in all "
                f"four bands (at least {MIN_NOISE_DONORS} are needed)"
            ),
        }
    synthetic_colors = {
        "vis_y": synthetic_color_bands["VIS"] - synthetic_color_bands["Y_E"],
        "vis_j": synthetic_color_bands["VIS"] - synthetic_color_bands["J_E"],
        "vis_h": synthetic_color_bands["VIS"] - synthetic_color_bands["H_E"],
        "y_j": synthetic_color_bands["Y_E"] - synthetic_color_bands["J_E"],
        "y_h": synthetic_color_bands["Y_E"] - synthetic_color_bands["H_E"],
        "j_h": synthetic_color_bands["J_E"] - synthetic_color_bands["H_E"],
    }
    model_colors = {
        "vis_y": color_bands["VIS"] - color_bands["Y_E"],
        "vis_j": color_bands["VIS"] - color_bands["J_E"],
        "vis_h": color_bands["VIS"] - color_bands["H_E"],
        "y_j": color_bands["Y_E"] - color_bands["J_E"],
        "y_h": color_bands["Y_E"] - color_bands["H_E"],
        "j_h": color_bands["J_E"] - color_bands["H_E"],
    }
    labels = {key: label for key, label, _left, _right in _STAR_COLOR_PAIRS}

    try:
        q1_counts = read_q1_phz_star_counts(bright=bright, faint=faint)
    except ValueError:
        q1_counts = None
    magnitude_edges = (
        np.asarray(q1_counts["edges"], dtype=np.float64)
        if q1_counts is not None
        else fixed_width_edges(bright, faint, 0.5)
    )
    q1_density = (
        [float(item["density_arcmin2_mag"]) for item in q1_counts["bins"]]
        if q1_counts is not None else None
    )
    q1_point_source_density = (
        [
            float(item["point_source_density_arcmin2_mag"])
            for item in q1_counts["bins"]
        ]
        if q1_counts is not None else None
    )
    magnitude_diagnostics = (
        stellar_model["population"]["magnitude_distribution"].get(
            "fit_diagnostics", {}
        )
    )
    q1_fit_diagnostics = magnitude_diagnostics.get("q1") or {}
    # Native Gaia G_AB counts (Vega→AB) over the fixed Q1 Gaia fields, with
    # Gaia's own straight-region line, for comparison with the Q1 law.
    gaia_g_ab = np.asarray([
        float(value) + GAIA_G_AB_MINUS_VEGA_MAG
        for row in gaia_rows
        if str(row.get("central_selected_star") or "0").strip() != "1"
        and (value := finite(row.get("g_mag"))) is not None
    ], dtype=np.float64)
    gaia_fit_diagnostics = magnitude_diagnostics.get("gaia") or {}
    gaia_bin_width = float(
        gaia_fit_diagnostics.get("bin_width_mag") or GAIA_BIN_WIDTH_MAG
    )
    gaia_edges = fixed_width_edges(bright, faint, gaia_bin_width)
    gaia_centres = 0.5 * (gaia_edges[:-1] + gaia_edges[1:])
    gaia_counts, _ = np.histogram(gaia_g_ab, bins=gaia_edges)
    gaia_density = (
        gaia_counts / (gaia_area_arcmin2 * np.diff(gaia_edges))
    ).tolist()
    # Gaia's own straight-region line (a comparison; it is not the law).
    gaia_intercept = finite(gaia_fit_diagnostics.get("intercept"))
    gaia_slope = finite(gaia_fit_diagnostics.get("slope"))
    gaia_fit = (
        np.power(10.0, gaia_slope * gaia_centres + gaia_intercept).tolist()
        if gaia_intercept is not None and gaia_slope is not None else None
    )
    parameters: dict[str, Any] = {
        "vis": {
            "label": "VIS brightness",
            "gaia_x": gaia_centres.tolist(),
            "gaia": gaia_density,
            "gaia_fit": gaia_fit,
            "x_label": "apparent magnitude [AB]",
            "x": (0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])).tolist(),
            "x_domain": [bright, faint],
            "euclid": q1_density if q1_density is not None else _density_series(
                np.asarray(euclid_vis), magnitude_edges,
                area_arcmin2=euclid_area_arcmin2,
            ),
            "point_sources": q1_point_source_density,
            "model": model_magnitude_law.density(
                0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
            ).tolist(),
            "synthetic": _density_series(
                synthetic_bands["VIS"], magnitude_edges,
                area_arcmin2=synthetic_area_arcmin2,
            ) if synthetic_area_arcmin2 > 0.0 else [],
            "fit_ranges": {
                "q1": [
                    q1_fit_diagnostics.get("fit_bright"),
                    q1_fit_diagnostics.get("fit_faint"),
                ],
            },
        },
    }
    for key in ("vis_y", "vis_j", "vis_h", "y_j", "y_h", "j_h"):
        edges = _shared_color_edges([
            euclid_colors[key], model_colors[key], synthetic_colors[key],
        ])
        parameters[key] = {
            "label": labels[key],
            "x_label": f"{labels[key]} [AB mag]",
            "x": (0.5 * (edges[:-1] + edges[1:])).tolist(),
            "x_domain": [float(edges[0]), float(edges[-1])],
            "euclid": _density_series(
                euclid_colors[key], edges,
                area_arcmin2=euclid_area_arcmin2,
            ),
            "model": _density_series(
                model_colors[key], edges, total_density_arcmin2=color_model_density,
            ),
            "synthetic": _density_series(
                synthetic_colors[key], edges,
                area_arcmin2=synthetic_area_arcmin2,
            ) if synthetic_area_arcmin2 > 0.0 else [],
        }
    return {
        "area_arcmin2": euclid_area_arcmin2,
        "gaia_area_arcmin2": gaia_area_arcmin2,
        "model_density_arcmin2": model_density,
        "model_sample_count": sample_count,
        "model_color_noise": model_color_noise,
        "euclid_vis_count": len(euclid_vis),
        "q1_phz_expected_stars": (
            float(q1_counts["expected_stars"])
            if q1_counts is not None else None
        ),
        "q1_expected_point_sources": (
            float(q1_counts["expected_point_sources"])
            if q1_counts is not None else None
        ),
        "q1_selected_point_sources": (
            int(q1_counts["selected_point_sources"])
            if q1_counts is not None else None
        ),
        "q1_area_arcmin2": (
            float(q1_counts["footprint_area_arcmin2"])
            if q1_counts is not None else None
        ),
        "euclid_color_count": len(euclid_color_rows),
        "synthetic_area_arcmin2": synthetic_area_arcmin2 or None,
        "synthetic_star_count": int(synthetic_bands["VIS"].size),
        "synthetic_color_count": len(synthetic_complete),
        "parameters": parameters,
        "note": (
            (
                "The VIS curves show the Q1-wide sums of POINT_LIKE_PROB "
                "and PHZ_STAR_PROB, each divided by the 63.1 deg² "
                "deep-field footprint and magnitude-bin width. "
                if q1_counts is not None else
                "The Q1 count cache is not available; the VIS curve is "
                "only the local high-purity Euclid diagnostic. "
            )
            + "The 12–25 VIS generator is the straight region of the Q1 "
            "PHZ-weighted counts alone. For comparison only, the magnitude "
            "panel also shows native Gaia G, converted from the archive Vega "
            "magnitude to AB with the Gaia (E)DR3 zero-point offset and divided "
            "by the fixed Q1 Gaia-field area, with its own straight-region "
            "line. Colour curves are fixed-field Euclid diagnostics; "
            + (
                "the model colour draws and the generated stars are taken over "
                "the VIS range of the Q1 colour sample and carry Q1 measurement "
                "noise, with flux errors borrowed from VIS-nearest Q1 stars. "
                if model_color_noise["applied"] else
                "the model colour draws are intrinsic, without Q1 measurement "
                "noise (too few Q1 stars carry flux errors). "
            )
            + "Magenta points are "
            "the actual stars stored in the selected synthetic "
            f"{synthetic_scope} source catalogues, normalized by their "
            "rendered field area."
        ),
    }
