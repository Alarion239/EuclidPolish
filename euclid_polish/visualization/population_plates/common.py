"""Drawing that the population plates share."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from euclid_polish.visualization.presentation_style import GRID, INK, PANEL_TITLE_SIZE, PAPER, TICK_LABEL_SIZE

EUCLID_OBS = "#1267d6"
TNG = "#7a3db8"
STAR_MODEL = "#1267d6"
STAR_PREDICTION = "#d95f02"
STAR_MEASURED = "#7a3db8"
CANDIDATE_MODEL = "#168f65"


def xy(
    payload: Mapping[str, Any], field: str, *, x_field: str = "x",
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite x/y pairs without turning unavailable bins into zero."""
    x = np.asarray(payload.get(x_field, payload.get("x", [])), dtype=float)
    raw = payload.get(field) or []
    y = np.asarray([np.nan if value is None else value for value in raw], dtype=float)
    count = min(len(x), len(y))
    x, y = x[:count], y[:count]
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def observed(ax, payload: Mapping[str, Any], *, color: str, label: str) -> None:
    x, y = xy(payload, "observed")
    ax.plot(
        x,
        y,
        linestyle="none",
        marker="o",
        markersize=5.4,
        markerfacecolor=PAPER,
        markeredgecolor=color,
        markeredgewidth=1.35,
        label=label,
        zorder=4,
    )


def line(
    ax,
    payload: Mapping[str, Any],
    field: str,
    *,
    color: str,
    label: str,
    width: float = 2.2,
) -> None:
    x, y = xy(payload, field)
    ax.plot(
        x,
        y,
        color=color,
        linewidth=width,
        linestyle="-",
        label=label,
        zorder=3,
    )


def finish_axis(
    ax, title: str, xlabel: str, ylabel: str, *, logarithmic_y: bool = False,
    zero_floor: bool = True,
) -> None:
    ax.set_title(
        title, loc="left", fontsize=PANEL_TITLE_SIZE,
        fontweight=700, pad=12,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logarithmic_y:
        ax.set_yscale("log")
    elif zero_floor:
        ax.set_ylim(bottom=0)
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=TICK_LABEL_SIZE, width=1.0, length=4.5)


def mass_contour_levels(
    density_per_unit: np.ndarray, cell_density: np.ndarray,
) -> np.ndarray:
    """Return thresholds enclosing 99.5, 99, 95, 80, 50, 25, and 10 percent."""
    density = np.asarray(density_per_unit, dtype=np.float64).ravel()
    mass = np.asarray(cell_density, dtype=np.float64).ravel()
    keep = np.isfinite(density) & np.isfinite(mass) & (density > 0.0) & (mass > 0.0)
    density, mass = density[keep], mass[keep]
    if density.size < 2 or float(np.sum(mass)) <= 0.0:
        raise ValueError("joint galaxy model has no positive density")
    order = np.argsort(density)[::-1]
    cumulative = np.cumsum(mass[order]) / np.sum(mass)
    thresholds = [
        density[order[min(np.searchsorted(cumulative, fraction), len(order) - 1)]]
        for fraction in (0.995, 0.99, 0.95, 0.80, 0.50, 0.25, 0.10)
    ]
    levels = np.unique(np.asarray(sorted(thresholds), dtype=np.float64))
    if levels.size < 2:
        low = float(np.min(density))
        high = float(np.max(density))
        if np.isclose(low, high):
            high = low * 1.001
        levels = np.linspace(low, high, 3, dtype=np.float64)
    return levels


def physical_radius_ticks(
    ax, log_radius_edges: np.ndarray, *, axis: str = "y",
) -> None:
    """Label a log-radius coordinate with radii in arcseconds."""
    values = np.asarray((0.03, 0.1, 0.3, 1.0, 3.0, 10.0), dtype=np.float64)
    log_values = np.log10(values)
    keep = (
        (log_values >= float(log_radius_edges[0]) - 1e-9)
        & (log_values <= float(log_radius_edges[-1]) + 1e-9)
    )
    ticks = log_values[keep]
    labels = [f"{value:g}" for value in values[keep]]
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    elif axis == "y":
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    else:
        raise ValueError("radius tick axis must be x or y")


def faint_density_cap(calibration: Mapping[str, Any]) -> float | None:
    """The generation law's flat faint-tail density, as the artifact records it.

    The joint fit stores it in ``magnitude_plot`` and in ``generation``
    (``differential_density_cap_arcmin2_mag``); ``None`` when neither holds a
    finite positive value.
    """
    for block in ("magnitude_plot", "generation"):
        value = (calibration.get(block) or {}).get(
            "differential_density_cap_arcmin2_mag",
        )
        try:
            cap = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(cap) and cap > 0.0:
            return cap
    return None


def density_text(value: float) -> str:
    """Three significant figures; whole numbers from 100 up (no ``1e+03``)."""
    return f"{value:.0f}" if abs(value) >= 100.0 else f"{value:.3g}"
