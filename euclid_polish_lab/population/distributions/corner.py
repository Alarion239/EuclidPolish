"""Six-variable corner plot: Euclid Q1 catalog rows against model draws.

Variables: VIS 2FWHM magnitude, log10 SFR, log10 circularized Sérsic Rₑ, and
the three NISP/VIS colors. The lower triangle traces the Q1 rows the
color+SFR forest is trained on (raw forced-photometry colors); the upper
triangle traces draws from the fitted joint model, restricted to the Q1
VIS range so both describe the same population. The model's colors are
deconvolved, so each draw gets the flux-ratio measurement noise of a
VIS-nearest Q1 row before it is plotted: the contour widths then compare
with the raw Q1 colors. SFR and radius stay intrinsic. Every
off-diagonal cell plots the column variable on x against the row variable
on y; the diagonal holds both samples' unit-area distributions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from euclid_polish.sky.generation.cosmos_tng_prior import JointGalaxyPopulationPrior
from euclid_polish.sky.generation.priors.conditional_color_sfr import weighted_quantile
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import ConditionalRadiusLaw
from euclid_polish_lab.population.conditional_color_sfr_fit import ColorSFRRows, read_color_sfr_rows
from euclid_polish_lab.population.distributions.contours import mass_fraction_contours

#: (key, axis label, unit) in row/column order.
CORNER_VARIABLES: tuple[tuple[str, str, str], ...] = (
    ("vis", "VIS 2FWHM", "AB mag"),
    ("log_sfr", "log₁₀ SFR", "M☉ yr⁻¹"),
    ("log_re", "log₁₀ Rₑ", "arcsec"),
    ("vis_minus_y", "VIS − Y", "AB mag"),
    ("y_minus_j", "Y − J", "AB mag"),
    ("j_minus_h", "J − H", "AB mag"),
)
#: The columns of the colors; the model gets noise in them.
_COLORS = slice(3, 6)
_CONTOUR_MASS_FRACTIONS = (0.99, 0.95, 0.80, 0.50, 0.20)
_JOINT_BINS = 36
_DIAGONAL_BINS = 40
_MODEL_DRAWS = 6000
_MODEL_SEED = 20260914
_MIN_ROWS = 50
#: A model draw borrows the flux-ratio variance of a random Q1 row among this
#: many VIS-nearest rows (the noise donors).
_NOISE_DONOR_WINDOW = 16
#: The pair explorer re-bins every pair finer.
EXPLORER_BINS = 64
#: Width of the smoothing kernel in corner bins; the explorer keeps its width in data units.
_SMOOTHING_SIGMA_BINS = 1.0
#: Plot windows span these weighted quantiles of the pooled samples; the
#: raw Q1 colors have noise-dominated tails that would otherwise flatten
#: every panel.
_WINDOW_QUANTILES = (0.01, 0.99)
#: Model draws are restricted to this Q1 VIS quantile range.
_VIS_QUANTILES = (0.005, 0.995)
_WINDOW_PADDING = 0.05
#: PHZ physical-parameter SFRs carry an unphysical tail down to log SFR ≈
#: −250 (about 5% of the SFR-valid Q1 rows fall below −5). Those values are
#: effectively zero SFR; the SFR window ignores them so it spans the
#: populated range, and they are reported as off-window.
_LOG_SFR_DISPLAY_FLOOR = -5.0

#: Lower and upper end of an axis.
Window = tuple[float, float]


@dataclass(frozen=True)
class _Sample:
    """Weighted galaxies, one row each and one column per corner variable; NaN where nothing is measured."""

    values: np.ndarray
    weight: np.ndarray

    def outside_fraction(self, column: int, window: Window) -> float:
        """Weighted fraction of the measured values that fall outside the window."""
        values = self.values[:, column]
        finite = np.isfinite(values)
        total = float(np.sum(self.weight[finite]))
        if total <= 0.0:
            return 0.0
        outside = finite & ((values < window[0]) | (values > window[1]))
        return float(np.sum(self.weight[outside])) / total

    def unit_area_histogram(self, column: int, edges: np.ndarray) -> list[float]:
        values = self.values[:, column]
        finite = np.isfinite(values)
        counts, _ = np.histogram(values[finite], edges, weights=self.weight[finite])
        total = float(np.sum(counts * np.diff(edges)))
        if total <= 0.0:
            return [0.0] * (edges.size - 1)
        return [round(float(value), 6) for value in counts / total]

    def joint(self, x: int, y: int, windows: list[Window], bins: int) -> tuple[int, np.ndarray | None]:
        """Number of galaxies inside two windows and their smoothed histogram, indexed ``[x, y]``.

        The histogram is ``None`` when there are too few galaxies for one.
        """
        columns, ranges = self.values[:, [x, y]], [windows[x], windows[y]]
        inside = np.all(np.isfinite(columns), axis=1)
        for values, (low, high) in zip(columns.T, ranges, strict=True):
            inside &= (values >= low) & (values <= high)
        count = int(np.sum(inside))
        if count < _MIN_ROWS:
            return count, None
        mass, _, _ = np.histogram2d(
            columns[inside, 0], columns[inside, 1], bins=bins, range=ranges, weights=self.weight[inside])
        sigma = _SMOOTHING_SIGMA_BINS * bins / _JOINT_BINS
        return count, gaussian_filter(mass, sigma=sigma, mode="constant", cval=0.0)


def build_galaxy_corner(
    catalog_path: str | Path,
    candidate: dict[str, Any] | None,
    *,
    model_draws: int = _MODEL_DRAWS,
    seed: int = _MODEL_SEED,
) -> dict[str, Any]:
    """Compute the corner plot and the finer pair explorer.

    Parameters
    ----------
    catalog_path : path
        The census of Euclid sources.
    candidate : dict or None
        The fitted galaxy population.
    model_draws : int
        Number of galaxies to draw from the model inside the Q1 VIS range.
    seed : int
        Seeds the draws; ``seed + 1`` seeds their measurement noise.

    Returns
    -------
    dict
        The variables with their windows, the diagonal, the cells of both triangles and the explorer pairs.

    Raises
    ------
    ValueError
        When there is no fitted model or the census has too few usable rows.
    """
    if not candidate:
        raise ValueError("Fit the galaxy population model first.")
    try:
        radius_law = ConditionalRadiusLaw.from_payload(candidate["radius_law"])
    except (KeyError, TypeError) as exc:
        raise ValueError("The galaxy population model has no radius law") from exc
    rows = read_color_sfr_rows(catalog_path, radius_law=radius_law)
    if rows.weight.size < _MIN_ROWS:
        raise ValueError("The Euclid cache has too few colour-model rows")
    q1 = _Sample(_q1_values(rows), rows.weight)
    vis_low, vis_high = (
        float(value) for value in weighted_quantile(rows.magnitude, rows.weight, _VIS_QUANTILES))
    drawn = _model_values(candidate, (vis_low, vis_high), model_draws, seed)
    noisy = forward_noise_model_colors(drawn, rows, np.random.default_rng(seed + 1))
    model = _Sample(noisy, np.ones(noisy.shape[0], dtype=np.float64))
    windows = _windows(q1, model, (vis_low, vis_high))
    return {
        "available": True,
        "variables": [
            {
                "key": key, "label": label, "unit": unit,
                "domain": [float(window[0]), float(window[1])],
                "outside_fraction": {
                    "q1": round(q1.outside_fraction(index, window), 4),
                    "model": round(model.outside_fraction(index, window), 4),
                },
            }
            for index, ((key, label, unit), window) in enumerate(zip(CORNER_VARIABLES, windows, strict=True))
        ],
        "contour_mass_fractions": list(_CONTOUR_MASS_FRACTIONS),
        "diagonal": [_diagonal(q1, model, index, window) for index, window in enumerate(windows)],
        "cells": _cells(q1, model, windows),
        "pairs": _explorer_pairs(q1, model, windows),
        "explorer_contour_mass_fractions": list(_CONTOUR_MASS_FRACTIONS),
        "q1_rows": int(rows.weight.size),
        "model_draws": int(noisy.shape[0]),
        "model_noise": {"applied": True, "variables": [key for key, _, _ in CORNER_VARIABLES[_COLORS]]},
        "vis_range": [round(vis_low, 3), round(vis_high, 3)],
    }


def _q1_values(rows: ColorSFRRows) -> np.ndarray:
    return np.column_stack((
        rows.magnitude,
        np.where(rows.sfr_valid, rows.log_sfr, np.nan),
        np.where(rows.resolved, rows.log_radius, np.nan),
        _colors(rows.ratio),
    ))


def _colors(ratio: np.ndarray) -> np.ndarray:
    """VIS-Y, Y-J and J-H from the Y, J and H flux over VIS; NaN where a ratio is not positive."""
    positive = ratio > 0.0
    log_ratio = np.where(positive, np.log10(np.where(positive, ratio, 1.0)), np.nan)
    return np.column_stack((
        2.5 * log_ratio[:, 0],
        2.5 * (log_ratio[:, 1] - log_ratio[:, 0]),
        2.5 * (log_ratio[:, 2] - log_ratio[:, 1]),
    ))


def _model_values(candidate: dict[str, Any], vis_range: Window, draws: int, seed: int) -> np.ndarray:
    """Draw from the fitted joint model inside the Q1 VIS range."""
    prior = JointGalaxyPopulationPrior({**candidate, "active": True})
    rng = np.random.default_rng(seed)
    drawn: list[tuple[float, ...]] = []
    for _ in range(50 * draws):
        if len(drawn) == draws:
            break
        radius = prior.sample_geometry(rng).re_arcsec
        magnitude, _flux = prior.sample_brightness(rng, radius_arcsec=radius)
        if not vis_range[0] <= magnitude <= vis_range[1]:
            continue
        color = prior.color_sfr_sampler.sample(magnitude, radius, rng)
        drawn.append((
            magnitude, color.log_sfr, math.log10(radius), color.vis_minus_y, color.y_minus_j,
            color.j_minus_h))
    if len(drawn) < _MIN_ROWS:
        raise ValueError("the fitted model produced too few draws inside the Q1 VIS range")
    return np.asarray(drawn, dtype=np.float64)


def forward_noise_model_colors(
    model: np.ndarray, rows: ColorSFRRows, rng: np.random.Generator,
) -> np.ndarray:
    """The model matrix with its colors as the Q1 photometry measures them.

    The colors become NISP/VIS flux ratios; each draw takes the
    ``ratio_var`` of a random Q1 row among the ``_NOISE_DONOR_WINDOW``
    VIS-nearest rows and gets independent Gaussian noise on each ratio. The
    donor sits at the same VIS flux, so its ratio variance is the draw's up
    to the small r²σ_VIS² term (and the VIS error shared by the three ratios
    is not correlated here). A ratio noised to ≤ 0 has no color (NaN), as a
    Q1 row with a non-positive ratio has none. Returns a copy.
    """
    noised = np.array(model, dtype=np.float64, copy=True)
    order = np.argsort(rows.magnitude, kind="stable")
    donor_vis = np.asarray(rows.magnitude, dtype=np.float64)[order]
    donor_sigma = np.sqrt(np.maximum(np.asarray(rows.ratio_var, dtype=np.float64)[order], 0.0))
    donors = int(donor_vis.size)
    window = min(_NOISE_DONOR_WINDOW, donors)
    nearest = np.searchsorted(donor_vis, noised[:, 0])
    low = np.clip(nearest - window // 2, 0, donors - window)
    chosen = low + rng.integers(0, window, size=noised.shape[0])
    # VIS − Y = 2.5 log10(r_Y); Y − J = 2.5 log10(r_J / r_Y); J − H likewise.
    ratio = np.power(10.0, 0.4 * np.cumsum(noised[:, _COLORS], axis=1))
    noised[:, _COLORS] = _colors(ratio + donor_sigma[chosen] * rng.standard_normal(ratio.shape))
    return noised


def _windows(q1: _Sample, model: _Sample, vis_range: Window) -> list[Window]:
    """The axis range of every variable."""
    vis_padding = _WINDOW_PADDING * (vis_range[1] - vis_range[0])
    floors = {"log_sfr": _LOG_SFR_DISPLAY_FLOOR}
    return [
        (vis_range[0] - vis_padding, vis_range[1] + vis_padding) if key == "vis"
        else _pooled_window(q1, model, column, floor=floors.get(key, -np.inf))
        for column, (key, _, _) in enumerate(CORNER_VARIABLES)
    ]


def _pooled_window(q1: _Sample, model: _Sample, column: int, *, floor: float) -> Window:
    """Window around the central quantiles that both samples have above ``floor``."""
    bounds: list[float] = []
    values = q1.values[:, column]
    used = np.isfinite(values) & (values >= floor)
    if int(np.sum(used)) >= _MIN_ROWS:
        bounds.extend(map(float, weighted_quantile(values[used], q1.weight[used], _WINDOW_QUANTILES)))
    values = model.values[:, column]
    used = np.isfinite(values) & (values >= floor)
    if int(np.sum(used)) >= _MIN_ROWS:
        bounds.extend(map(float, np.quantile(values[used], _WINDOW_QUANTILES)))
    if not bounds:
        return (0.0, 1.0)
    low, high = min(bounds), max(bounds)
    span = max(high - low, 1e-3)
    return (low - _WINDOW_PADDING * span, high + _WINDOW_PADDING * span)


def _diagonal(q1: _Sample, model: _Sample, column: int, window: Window) -> dict[str, Any]:
    edges = np.linspace(window[0], window[1], _DIAGONAL_BINS + 1)
    return {
        "edges": edges.tolist(),
        "q1": q1.unit_area_histogram(column, edges),
        "model": model.unit_area_histogram(column, edges),
    }


def _cells(q1: _Sample, model: _Sample, windows: list[Window]) -> list[dict[str, Any]]:
    """The contours of every off-diagonal cell: Q1 below the diagonal, the model above it."""
    cells = []
    for row in range(len(windows)):
        for col in range(len(windows)):
            if row == col:
                continue
            source, sample = ("q1", q1) if row > col else ("model", model)
            count, mass = sample.joint(col, row, windows, _JOINT_BINS)
            cells.append({
                "row": row, "col": col, "source": source, "rows": count,
                "contours": [] if mass is None else _contours(mass, windows[col], windows[row]),
            })
    return cells


def _explorer_pairs(q1: _Sample, model: _Sample, windows: list[Window]) -> list[dict[str, Any]]:
    """Both samples in fine bins for every pair of variables, the one with the lower index on x."""
    return [
        {
            "x": CORNER_VARIABLES[x][0],
            "y": CORNER_VARIABLES[y][0],
            "x_edges": np.linspace(*windows[x], EXPLORER_BINS + 1).tolist(),
            "y_edges": np.linspace(*windows[y], EXPLORER_BINS + 1).tolist(),
            "q1": _explorer_layer(q1, x, y, windows),
            "model": _explorer_layer(model, x, y, windows),
        }
        for x, y in combinations(range(len(windows)), 2)
    ]


def _explorer_layer(sample: _Sample, x: int, y: int, windows: list[Window]) -> dict[str, Any]:
    """``density`` is indexed ``[x, y]`` and scaled to a peak of one."""
    count, mass = sample.joint(x, y, windows, EXPLORER_BINS)
    if mass is None:
        return {"rows": count, "contours": [], "density": []}
    peak = float(np.max(mass))
    return {
        "rows": count,
        "contours": _contours(mass, windows[x], windows[y]),
        "density": np.round(mass / peak, 3).tolist() if peak > 0.0 else [],
    }


def _contours(mass: np.ndarray, x_window: Window, y_window: Window) -> list[dict[str, Any]]:
    """Contours of a histogram over two windows, rounded to what a plot can show."""
    x, y = (
        0.5 * (edges[:-1] + edges[1:])
        for edges in (np.linspace(*window, mass.shape[0] + 1) for window in (x_window, y_window))
    )
    return [
        {
            "mass_fraction": contour["mass_fraction"],
            "paths": [
                {axis: [round(value, 4) for value in path[axis]] for axis in ("x", "y")}
                for path in contour["paths"]
            ],
        }
        for contour in mass_fraction_contours(mass, mass, x, y, _CONTOUR_MASS_FRACTIONS)
    ]
