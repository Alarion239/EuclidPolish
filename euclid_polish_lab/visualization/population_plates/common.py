"""The page and the drawing that the population plates share."""

from __future__ import annotations

import io
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from euclid_polish_lab.visualization.presentation_style import (
    AXIS_LABEL_SIZE,
    GRID,
    INK,
    MUTED,
    PANEL_TITLE_SIZE,
    PAPER,
    TICK_LABEL_SIZE,
    presentation_rc,
)

EUCLID_OBS = "#1267d6"
TNG = "#7a3db8"
GENERATION = "#168f65"

_PAGE_STYLE = {
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.labelsize": AXIS_LABEL_SIZE,
}


def render_plate(
    draw: Callable[[Figure], None], *, figsize: tuple[float, float], output_format: str, dpi: int,
) -> bytes:
    """Draw a plate on a page of ``figsize`` inches and return the image file.

    Raises
    ------
    ValueError
        When the format is not png, pdf or svg, or when ``draw`` finds that its data are incomplete.
    """
    image_format = output_format.lower()
    if image_format not in {"png", "pdf", "svg"}:
        raise ValueError("output_format must be png, pdf, or svg")
    with presentation_rc(_PAGE_STYLE):
        figure = Figure(figsize=figsize)
        draw(figure)
        buffer = io.BytesIO()
        figure.savefig(buffer, format=image_format, dpi=max(120, min(int(dpi), 600)), bbox_inches="tight")
    return buffer.getvalue()


def xy(payload: Mapping[str, Any], field: str, *, x_field: str = "x") -> tuple[np.ndarray, np.ndarray]:
    """The finite points of a curve; a bin without a value (``None``) is left out, not drawn as zero.

    A curve that could not be computed is stored as ``None`` and has no points.
    """
    x = np.asarray(payload.get(x_field, payload.get("x", [])), dtype=float)
    y = np.asarray(payload.get(field) or [], dtype=float)
    count = min(len(x), len(y))
    x, y = x[:count], y[:count]
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def draw_points(
    ax: Axes, points: tuple[np.ndarray, np.ndarray], *, color: str, label: str,
    marker: str = "o", size: float = 4.6, edge_width: float = 1.2, zorder: float = 4,
) -> None:
    """Draw measurements as open markers."""
    ax.plot(
        *points, linestyle="none", marker=marker, markersize=size, markerfacecolor=PAPER,
        markeredgecolor=color, markeredgewidth=edge_width, label=label, zorder=zorder)


def shade_interval(ax: Axes, interval: Any, *, color: str, alpha: float) -> None:
    """Shade a range on the x axis; a stored interval that is missing is not drawn."""
    if len(interval or []) == 2:
        ax.axvspan(float(interval[0]), float(interval[1]), color=color, alpha=alpha, linewidth=0)


def finish_axis(
    ax: Axes, title: str, xlabel: str, ylabel: str, *, logarithmic_y: bool = False, zero_floor: bool = True,
) -> None:
    """Set the title, the labels, the scale and the grid of a panel."""
    ax.set_title(title, loc="left", fontsize=PANEL_TITLE_SIZE, fontweight=700, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logarithmic_y:
        ax.set_yscale("log")
    elif zero_floor:
        ax.set_ylim(bottom=0)
    finish_frame(ax)


def finish_frame(ax: Axes) -> None:
    """Set the grid, the frame and the ticks of a panel."""
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=TICK_LABEL_SIZE, width=1.0, length=4.5)
