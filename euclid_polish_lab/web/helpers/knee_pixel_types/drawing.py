"""What the figures share: axes without pyplot, stamps, color scales.

Figures use the object API of matplotlib and no pyplot state, so that a job thread can
draw them whatever the backend.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import AsinhNorm
from matplotlib.figure import Figure

from euclid_polish_lab.web.helpers.knee_pixel_types.samples import STAMP

VIRIDIS = matplotlib.colormaps["viridis"]
#: Linear width of the asinh scale of the stamps, in σ.
STRETCH_WIDTH = 0.3
#: Faintest brightness drawn on an axis that ends at 1e-3 σ.
FAINTEST = 10 ** -2.95


def axes_grid(rows: int, columns: int, figsize: tuple[float, float]) -> tuple[Figure, np.ndarray]:
    """A figure and its axes, always an array of ``rows`` by ``columns``."""
    figure = Figure(figsize=figsize, layout="constrained")
    return figure, figure.subplots(rows, columns, squeeze=False)


def save(figure: Figure, path: Path, dpi: int = 120) -> None:
    """Write a figure as PNG."""
    figure.savefig(path, dpi=dpi)


def legend(axes: Axes, **options: Any) -> None:
    """A legend when something carries a label: a very small run may draw nothing."""
    if axes.get_legend_handles_labels()[0]:
        axes.legend(**options)


def stretch_limits(images: Sequence[np.ndarray]) -> tuple[float, float]:
    """Range of the asinh scale that a row of stamps shares."""
    finite = np.concatenate([np.asarray(image)[np.isfinite(image)] for image in images] or [np.zeros(1)])
    finite = finite if finite.size else np.zeros(1)
    low, high = np.percentile(finite, [0.5, 99.9])
    return min(float(low), -0.3), max(float(high), 1.0)


def stretch(images: Sequence[np.ndarray]) -> AsinhNorm:
    """The color scale that a row of stamps shares."""
    low, high = stretch_limits(images)
    return AsinhNorm(linear_width=STRETCH_WIDTH, vmin=low, vmax=high)


def _mark_center(axes: Axes, color: str, title: str | None) -> None:
    center = STAMP // 2
    axes.plot([center], [center], marker="+", color=color, ms=6, mew=1)
    axes.set_xticks([])
    axes.set_yticks([])
    if title:
        axes.set_title(title, fontsize=7)


def show_stamp(axes: Axes, image: np.ndarray, norm: AsinhNorm, title: str) -> None:
    """A median stamp with its center marked."""
    axes.imshow(image, origin="lower", cmap="magma", norm=norm, interpolation="nearest")
    _mark_center(axes, "#36d1dc", title)


def show_occupancy(axes: Axes, image: np.ndarray, title: str) -> None:
    """An occupancy map (0 to 1) with its center marked."""
    axes.imshow(image, origin="lower", cmap="cividis", vmin=0.0, vmax=1.0, interpolation="nearest")
    _mark_center(axes, "#ff4f79", title)


def scene_name(kind: str) -> str:
    """Short name of the scene of a kind of field."""
    return "truth" if kind == "synthetic" else "LR 3×3"
