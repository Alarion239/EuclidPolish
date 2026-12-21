"""Comparison of measured, modeled and generated star densities."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish.photometry import MAGNITUDE_COLUMNS
from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior
from euclid_polish_lab.population.calibration.star_counts_fit import GaiaCounts, fixed_width_edges
from euclid_polish_lab.population.calibration.star_noise import (
    COLOR_WINDOW_QUANTILES,
    MIN_NOISE_DONORS,
    Magnitudes,
    is_point_star,
    noisy_magnitudes,
    star_noise_donors,
)
from euclid_polish_lab.population.calibration.star_sample import Row, StarRows
from euclid_polish_lab.population.survey.star_counts import read_q1_phz_star_counts

#: Key, label and the two bands of every color panel.
_COLOR_PANELS = (
    ("vis_y", "VIS − Y", "VIS", "Y_E"),
    ("vis_j", "VIS − J", "VIS", "J_E"),
    ("vis_h", "VIS − H", "VIS", "H_E"),
    ("y_j", "Y − J", "Y_E", "J_E"),
    ("y_h", "Y − H", "Y_E", "H_E"),
    ("j_h", "J − H", "J_E", "H_E"),
)


@dataclass(frozen=True)
class _StellarModel:
    """The stellar population that the generator samples."""

    prior: EmpiricalStellarPrior
    law: StraightMagnitudeLaw
    density_arcmin2: float
    bright: float
    faint: float
    #: The straight regions of the count fit, per survey.
    count_fits: dict[str, Any]
    seed: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> _StellarModel | None:
        """``None`` when the payload is not a usable population."""
        try:
            population = payload["population"]
            distribution = population["magnitude_distribution"]
            fingerprint = str(payload.get("fingerprint") or "stellar-density")
            model = cls(
                prior=EmpiricalStellarPrior.from_payload(payload),
                law=StraightMagnitudeLaw.from_payload(distribution),
                density_arcmin2=float(population["density_arcmin2"]),
                bright=float(population["mag_bright"]),
                faint=float(population["mag_faint"]),
                count_fits=distribution.get("fit_diagnostics") or {},
                seed=int(hashlib.sha256(fingerprint.encode()).hexdigest()[:16], 16),
            )
        except (KeyError, TypeError, ValueError):
            return None
        usable = math.isfinite(model.density_arcmin2) and model.density_arcmin2 > 0.0
        return model if usable and model.faint > model.bright else None

    def draw(self, count: int, rng: np.random.Generator) -> Magnitudes:
        """Magnitudes of ``count`` generated stars; every magnitude is drawn before the first color."""
        vis = np.asarray([self.prior.sample_magnitude(rng) for _ in range(count)], dtype=np.float64)
        stars = [self.prior.sample(rng, magnitude).magnitudes for magnitude in vis]
        return {band: np.asarray([star[band] for star in stars]) for band in MAGNITUDE_COLUMNS}


def stellar_density_comparison(
    euclid: StarRows,
    gaia: StarRows,
    synthetic: StarRows,
    stellar_model: dict[str, Any],
    *,
    synthetic_scope: str,
    sample_count: int = 50_000,
) -> dict[str, Any] | None:
    """Compare the stars that were measured, that the fitted model draws, and that are in synthetic fields.

    The VIS panel shows the Q1 counts, the fitted law, the generated stars
    and, for comparison, the native Gaia G_AB counts with their own
    straight-region fit (``gaia_x`` / ``gaia`` / ``gaia_fit``). The color
    panels carry no Gaia series.

    Parameters
    ----------
    euclid, gaia : StarRows
        The stored Q1 color sample and the Gaia stars of the same fields.
    synthetic : StarRows
        Sources of the synthetic fields; without fields its area is zero and its series are empty.
    stellar_model : dict
        The fitted stellar population; its fingerprint seeds the draws.
    synthetic_scope : str
        Names the splits of the synthetic fields in the note under the figure.
    sample_count : int
        Number of stars to draw from the model.

    Returns
    -------
    dict or None
        The panels with their curves and the numbers behind them; ``None`` without a survey area or a usable
        model.
    """
    model = _StellarModel.from_payload(stellar_model)
    if model is None or euclid.area_arcmin2 <= 0.0 or gaia.area_arcmin2 <= 0.0:
        return None
    measured = _magnitudes(row for row in euclid.rows if is_point_star(row))
    generated = _magnitudes(
        row for row in synthetic.rows if str(row.get("type", "")).strip().lower() == "star")
    samples = _ColorSamples.compare(model, euclid, measured, generated, sample_count)
    q1_counts = _q1_counts(model)
    vis_panel = _vis_panel(
        model,
        q1_counts,
        GaiaCounts.of(gaia, bright=model.bright, faint=model.faint),
        _Survey(measured["VIS"], euclid.area_arcmin2),
        _Survey(generated["VIS"], synthetic.area_arcmin2),
    )
    return {
        "area_arcmin2": euclid.area_arcmin2,
        "gaia_area_arcmin2": gaia.area_arcmin2,
        "model_density_arcmin2": model.density_arcmin2,
        "model_sample_count": sample_count,
        "model_color_noise": samples.noise,
        "euclid_vis_count": int(np.isfinite(measured["VIS"]).sum()),
        "euclid_color_count": int(samples.measured["VIS"].size),
        **_q1_totals(q1_counts),
        "synthetic_area_arcmin2": synthetic.area_arcmin2 or None,
        "synthetic_star_count": int(np.isfinite(generated["VIS"]).sum()),
        "synthetic_color_count": int(_complete(generated)["VIS"].size),
        "parameters": {"vis": vis_panel} | {
            key: _color_panel(samples, label, left, right, euclid.area_arcmin2, synthetic.area_arcmin2)
            for key, label, left, right in _COLOR_PANELS
        },
        "note": _note(
            has_q1_counts=q1_counts is not None,
            has_noise=samples.noise["applied"],
            synthetic_scope=synthetic_scope),
    }


def _magnitudes(rows: Iterable[Row]) -> Magnitudes:
    """The magnitude of every row in every band; NaN where it has none."""
    kept = list(rows)
    return {
        band: np.asarray(
            [math.nan if (value := finite(row.get(column))) is None else value for row in kept],
            dtype=np.float64)
        for band, column in MAGNITUDE_COLUMNS.items()
    }


def _complete(stars: Magnitudes) -> Magnitudes:
    """The stars with a magnitude in every band."""
    return _select(stars, np.all([np.isfinite(values) for values in stars.values()], axis=0))


def _select(stars: Magnitudes, keep: np.ndarray) -> Magnitudes:
    return {band: values[keep] for band, values in stars.items()}


@dataclass(frozen=True)
class _ColorSamples:
    """Stars with colors that can be compared: measured, drawn from the model, and generated.

    The Q1 colors are noisy and cover only the VIS range of the color sample. So the other two are cut to that
    range and get the Q1 flux errors, which makes the widths comparable.
    """

    measured: Magnitudes
    modeled: Magnitudes
    generated: Magnitudes
    #: Density of the modeled stars inside the VIS range.
    model_density_arcmin2: float
    #: Whether noise was added, and what from.
    noise: dict[str, Any]

    @classmethod
    def compare(
        cls, model: _StellarModel, euclid: StarRows, measured: Magnitudes, generated: Magnitudes,
        sample_count: int,
    ) -> _ColorSamples:
        rng = np.random.default_rng(model.seed)
        modeled = model.draw(sample_count, rng)
        measured, generated = _complete(measured), _complete(generated)
        donor_vis, donor_sigma = star_noise_donors(euclid.rows)
        if donor_vis.size < MIN_NOISE_DONORS:
            return cls(measured, modeled, generated, model.density_arcmin2, {
                "applied": False,
                "detail": (
                    f"only {int(donor_vis.size)} Q1 colour stars carry flux errors in all "
                    f"four bands (at least {MIN_NOISE_DONORS} are needed)"
                ),
            })
        low, high = np.quantile(donor_vis, COLOR_WINDOW_QUANTILES)

        def inside(stars: Magnitudes) -> np.ndarray:
            return (stars["VIS"] >= low) & (stars["VIS"] <= high)

        def as_measured(stars: Magnitudes) -> Magnitudes:
            return noisy_magnitudes(_select(stars, inside(stars)), donor_vis, donor_sigma, rng)

        return cls(
            measured=measured,
            modeled=as_measured(modeled),
            generated=as_measured(generated),
            model_density_arcmin2=model.density_arcmin2 * float(np.mean(inside(modeled))),
            noise={
                "applied": True, "donors": int(donor_vis.size),
                "vis_window": [round(float(low), 2), round(float(high), 2)],
            },
        )


@dataclass(frozen=True)
class _Survey:
    """Some values of the stars in an area of sky."""

    values: np.ndarray
    area_arcmin2: float

    def density(self, edges: np.ndarray) -> list[float]:
        """Stars per area and unit of the value; empty without an area."""
        return _density(self.values, edges, 1.0 / self.area_arcmin2) if self.area_arcmin2 > 0.0 else []


def _density(values: np.ndarray, edges: np.ndarray, scale: float) -> list[float]:
    counts, _ = np.histogram(values[np.isfinite(values)], bins=edges)
    return (counts.astype(np.float64) * scale / np.diff(edges)).tolist()


def _q1_counts(model: _StellarModel) -> dict[str, Any] | None:
    """The stored counts over the magnitudes of the model; ``None`` when they are absent or do not fit."""
    try:
        return read_q1_phz_star_counts(bright=model.bright, faint=model.faint)
    except ValueError:
        return None


def _q1_totals(counts: dict[str, Any] | None) -> dict[str, float | int | None]:
    if counts is None:
        return dict.fromkeys((
            "q1_phz_expected_stars", "q1_expected_point_sources", "q1_selected_point_sources",
            "q1_area_arcmin2"))
    return {
        "q1_phz_expected_stars": float(counts["expected_stars"]),
        "q1_expected_point_sources": float(counts["expected_point_sources"]),
        "q1_selected_point_sources": int(counts["selected_point_sources"]),
        "q1_area_arcmin2": float(counts["footprint_area_arcmin2"]),
    }


def _vis_panel(
    model: _StellarModel, q1_counts: dict[str, Any] | None, gaia: GaiaCounts, euclid: _Survey,
    synthetic: _Survey,
) -> dict[str, Any]:
    """Counts by magnitude; without the Q1-wide counts the local color sample takes their place."""
    if q1_counts is None:
        edges = fixed_width_edges(model.bright, model.faint, 0.5)
        measured, point_sources = euclid.density(edges), None
    else:
        edges = np.asarray(q1_counts["edges"], dtype=np.float64)
        measured, point_sources = (
            [float(item[name]) for item in q1_counts["bins"]]
            for name in ("density_arcmin2_mag", "point_source_density_arcmin2_mag")
        )
    centers = 0.5 * (edges[:-1] + edges[1:])
    q1_fit = model.count_fits.get("q1") or {}
    return {
        "label": "VIS brightness",
        "gaia_x": gaia.magnitude.tolist(),
        "gaia": gaia.density.tolist(),
        "gaia_fit": gaia.line(model.count_fits.get("gaia")),
        "x_label": "apparent magnitude [AB]",
        "x": centers.tolist(),
        "x_domain": [model.bright, model.faint],
        "euclid": measured,
        "point_sources": point_sources,
        "model": model.law.density(centers).tolist(),
        "synthetic": synthetic.density(edges),
        "fit_ranges": {"q1": [q1_fit.get("fit_bright"), q1_fit.get("fit_faint")]},
    }


def _color_panel(
    samples: _ColorSamples, label: str, left: str, right: str, euclid_area: float, synthetic_area: float,
) -> dict[str, Any]:
    measured, modeled, generated = (
        stars[left] - stars[right] for stars in (samples.measured, samples.modeled, samples.generated))
    edges = _shared_color_edges([measured, modeled, generated])
    return {
        "label": label,
        "x_label": f"{label} [AB mag]",
        "x": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "x_domain": [float(edges[0]), float(edges[-1])],
        "euclid": _Survey(measured, euclid_area).density(edges),
        "model": _density(
            modeled, edges, samples.model_density_arcmin2 / max(int(np.isfinite(modeled).sum()), 1)),
        "synthetic": _Survey(generated, synthetic_area).density(edges),
    }


def _shared_color_edges(populations: Iterable[np.ndarray], *, bin_count: int = 40) -> np.ndarray:
    """Bins over the central 99% of all populations together, with a small margin."""
    combined = np.concatenate([values[np.isfinite(values)] for values in populations])
    if combined.size < 2:
        return np.linspace(-1.0, 1.0, bin_count + 1)
    lower, upper = np.quantile(combined, [0.005, 0.995])
    if upper <= lower:
        lower, upper = float(np.min(combined)), float(np.max(combined))
    if upper <= lower:
        lower, upper = lower - 0.5, upper + 0.5
    padding = 0.03 * (upper - lower)
    return np.linspace(lower - padding, upper + padding, bin_count + 1)


def _note(*, has_q1_counts: bool, has_noise: bool, synthetic_scope: str) -> str:
    counts = (
        "The VIS curves show the Q1-wide sums of POINT_LIKE_PROB "
        "and PHZ_STAR_PROB, each divided by the 63.1 deg² "
        "deep-field footprint and magnitude-bin width. "
        if has_q1_counts else
        "The Q1 count cache is not available; the VIS curve is "
        "only the local high-purity Euclid diagnostic. "
    )
    noise = (
        "the model colour draws and the generated stars are taken over "
        "the VIS range of the Q1 colour sample and carry Q1 measurement "
        "noise, with flux errors borrowed from VIS-nearest Q1 stars. "
        if has_noise else
        "the model colour draws are intrinsic, without Q1 measurement "
        "noise (too few Q1 stars carry flux errors). "
    )
    return (
        f"{counts}The 12–25 VIS generator is the straight region of the Q1 "
        "PHZ-weighted counts alone. For comparison only, the magnitude "
        "panel also shows native Gaia G, converted from the archive Vega "
        "magnitude to AB with the Gaia (E)DR3 zero-point offset and divided "
        "by the fixed Q1 Gaia-field area, with its own straight-region "
        "line. Colour curves are fixed-field Euclid diagnostics; "
        f"{noise}Magenta points are "
        "the actual stars stored in the selected synthetic "
        f"{synthetic_scope} source catalogues, normalized by their "
        "rendered field area."
    )
