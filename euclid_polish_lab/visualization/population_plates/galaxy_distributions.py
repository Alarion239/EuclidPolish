"""The plate of the galaxy page: survey, synthetic fields and fitted population side by side."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from euclid_polish_lab.visualization.population_plates.common import (
    EUCLID_OBS,
    GENERATION,
    finish_axis,
    render_plate,
    xy,
)
from euclid_polish_lab.visualization.presentation_style import (
    AXIS_LABEL_SIZE,
    NOTE_SIZE,
    PAPER,
    TICK_LABEL_SIZE,
)

_GENERATED = "#d39b32"
_GENERATED_MEASURED = "#f0b45b"
_RADIUS_LABEL = "$R_e$ [arcsec; logarithmic axis]"


@dataclass(frozen=True)
class _Curve:
    """How one stored curve is drawn: as a line, or with ``marker`` as measured points."""

    key: str
    color: str
    label: str
    marker: str | None = None
    filled: bool = False
    marker_size: float = 3.8
    marker_edge: float = 1.0
    line_width: float = 1.25
    line_style: str = "-"

    def draw(self, ax: Axes, curves: Mapping[str, Any]) -> None:
        """Draw the positive part of the curve, if it was stored."""
        x, y = xy(curves.get(self.key) or {}, "density")
        keep = y > 0.0
        if np.any(keep):
            ax.plot(
                x[keep], y[keep], color=self.color, linewidth=self.line_width, linestyle=self.line_style,
                marker=self.marker, markersize=self.marker_size,
                markerfacecolor=self.color if self.filled else PAPER, markeredgecolor=self.color,
                markeredgewidth=self.marker_edge, label=self.label)


def render_galaxy_distribution_plate(
    payload: Mapping[str, Any], *, output_format: str = "png", dpi: int = 300,
) -> bytes:
    """Render the reviewed galaxy page as a fixed 2 × 2 plate.

    Parameters
    ----------
    payload : mapping
        The page as the console serves it.
    output_format : str
        ``"png"``, ``"pdf"`` or ``"svg"``.
    dpi : int
        Resolution, kept within 120 and 600.

    Raises
    ------
    ValueError
        When the page lacks the map of the survey, or the format is unknown.
    """
    return render_plate(
        partial(_draw, payload=payload), figsize=(12.4, 10.1), output_format=output_format, dpi=dpi)


def _draw(figure: Figure, *, payload: Mapping[str, Any]) -> None:
    try:
        brightness = payload["parameters"]["magnitude"]["photometry_series"]
        radius = payload["parameters"]["radius"]["radius_series"]
        joint = payload["joint_maps"]
        maps = {str(item["key"]): item for item in joint.get("maps", [])}
        if not joint.get("available") or "q1" not in maps:
            raise ValueError("galaxy-distribution joint maps are unavailable")
        magnitude_edges = np.asarray(joint["magnitude_edges"], dtype=np.float64)
        log_radius_edges = np.asarray(joint["log_radius_edges"], dtype=np.float64)
    except (KeyError, TypeError) as exc:
        raise ValueError("galaxy-distribution artifact is malformed") from exc
    axes = figure.subplots(2, 2)
    figure.subplots_adjust(left=0.085, right=0.955, bottom=0.075, top=0.965, wspace=0.29, hspace=0.34)
    with_training = bool(payload.get("training_included"))
    _draw_brightness(axes[0, 0], brightness, with_training)
    _draw_radii(axes[0, 1], radius, log_radius_edges, with_training)
    _draw_shapes(axes[1, 0], radius, log_radius_edges)
    _draw_joint_maps(figure, axes[1, 1], maps, magnitude_edges, log_radius_edges)


def _draw_brightness(ax: Axes, curves: Mapping[str, Any], with_training: bool) -> None:
    generated = "test + validation VIS 2FWHM" if with_training else "current generated VIS 2FWHM"
    for curve in (
        _Curve("q1_vis_f2", EUCLID_OBS, "Q1 VIS 2FWHM", "o", line_width=1.35),
        _Curve("synthetic_vis_2fwhm", _GENERATED, generated, "o", filled=True, line_width=1.35),
        _Curve("generator_vis_f2", GENERATION, "active generation law", line_width=2.6),
    ):
        curve.draw(ax, curves)
    finish_axis(
        ax, "A · VIS 2FWHM magnitude density", "VIS 2FWHM aperture magnitude [AB]",
        "objects arcmin$^{-2}$ mag$^{-1}$", logarithmic_y=True)
    ax.legend(frameon=False, fontsize=NOTE_SIZE)


def _draw_radii(
    ax: Axes, curves: Mapping[str, Any], log_radius_edges: np.ndarray, with_training: bool,
) -> None:
    requested = (
        "all-catalogue requested Sérsic $R_e$" if with_training else "generated requested Sérsic $R_e$")
    measured = (
        "test + validation clean-image half light" if with_training
        else "generated clean-image half light")
    _draw_radius_panel(
        ax, curves, log_radius_edges,
        (
            _Curve("euclid_sersic_re", EUCLID_OBS, "Q1 circularized Sérsic $R_e$", "o",
                   marker_size=3.7, marker_edge=0.95, line_style="none"),
            _Curve("synthetic_requested_re", _GENERATED, requested, "o", filled=True,
                   marker_size=3.7, marker_edge=0.95, line_style="none"),
            _Curve("synthetic_clean_half_light", _GENERATED_MEASURED, measured, "s", filled=True,
                   marker_size=3.7, marker_edge=0.95, line_style="none"),
            _Curve("fit_re", GENERATION, "active $R_e$ marginal", line_width=2.3),
        ),
        title="B · Half-light-radius surface density", ylabel="objects arcmin$^{-2}$ dex$^{-1}$")


def _draw_shapes(ax: Axes, curves: Mapping[str, Any], log_radius_edges: np.ndarray) -> None:
    _draw_radius_panel(
        ax, curves, log_radius_edges,
        (
            _Curve("euclid_sersic_re_shape", EUCLID_OBS, "Q1 clean circularized shape", "o",
                   marker_edge=0.95, line_style="none"),
            _Curve("fit_re_q1_weighted_shape", GENERATION, "model · Q1-magnitude weighted",
                   line_width=2.35),
            _Curve("fit_re_full_generation_shape", GENERATION, "model · full generation",
                   line_width=2.35, line_style="--"),
        ),
        title="C · Normalized half-light shape", ylabel="probability density [dex$^{-1}$]")


def _draw_radius_panel(
    ax: Axes, stored: Mapping[str, Any], log_radius_edges: np.ndarray, curves: Sequence[_Curve], *,
    title: str, ylabel: str,
) -> None:
    for curve in curves:
        curve.draw(ax, stored)
    ax.set_xlim(log_radius_edges[0], log_radius_edges[-1])
    finish_axis(ax, title, _RADIUS_LABEL, ylabel, logarithmic_y=True)
    _label_radii(ax, "x", log_radius_edges)
    ax.legend(frameon=False, fontsize=NOTE_SIZE)


def _label_radii(ax: Axes, axis: Literal["x", "y"], log_radius_edges: np.ndarray) -> None:
    """Label an axis of log-radius with radii in arcseconds."""
    radii = np.asarray((0.03, 0.1, 0.3, 1.0, 3.0, 10.0), dtype=np.float64)
    ticks = np.log10(radii)
    shown = (ticks >= log_radius_edges[0] - 1e-9) & (ticks <= log_radius_edges[-1] + 1e-9)
    labels = [f"{radius:g}" for radius in radii[shown]]
    if axis == "x":
        ax.set_xticks(ticks[shown])
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks[shown])
        ax.set_yticklabels(labels)


def _draw_joint_maps(
    figure: Figure, ax: Axes, maps: Mapping[str, Mapping[str, Any]],
    magnitude_edges: np.ndarray, log_radius_edges: np.ndarray,
) -> None:
    """Draw the map of the survey in gray and the two others as contours over it."""
    density = np.asarray(maps["q1"]["density"], dtype=np.float64)
    positive = density[np.isfinite(density) & (density > 0.0)]
    if positive.size < 2:
        raise ValueError("Q1 joint magnitude-radius map is empty")
    image = ax.pcolormesh(
        magnitude_edges, log_radius_edges, np.ma.masked_less_equal(density.T, 0.0), shading="auto",
        cmap="Greys",
        norm=LogNorm(max(float(np.percentile(positive, 5.0)), 1e-6), float(np.max(positive))),
        rasterized=True)
    if "synthetic" in maps:
        label = str(maps["synthetic"].get("label") or "current generated")
        _draw_contours(ax, maps["synthetic"], label, "dashed")
    if "model" in maps:
        _draw_contours(ax, maps["model"], "active model", "solid")
    ax.set_xlim(magnitude_edges[0], magnitude_edges[-1])
    ax.set_ylim(log_radius_edges[0], log_radius_edges[-1])
    finish_axis(
        ax, "D · Q1 density + generated/model contours", "VIS 2FWHM aperture magnitude [AB]",
        "$R_e$ [arcsec; logarithmic coordinate]", zero_floor=False)
    _label_radii(ax, "y", log_radius_edges)
    ax.legend(
        frameon=True, framealpha=0.88, facecolor=PAPER, edgecolor="none", fontsize=8.5, loc="upper left")
    colorbar = figure.colorbar(image, ax=ax, pad=0.018, fraction=0.052)
    colorbar.set_label("Q1 objects arcmin$^{-2}$ mag$^{-1}$ dex$^{-1}$", fontsize=AXIS_LABEL_SIZE)
    colorbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)


def _draw_contours(ax: Axes, item: Mapping[str, Any], label: str, line_style: str) -> None:
    color = str(item["color"])
    for index, contour in enumerate(item["contours"]):
        for path in contour["paths"]:
            ax.plot(
                path["x"], path["y"], color=color, linewidth=1.15 + 0.20 * index, linestyle=line_style)
    ax.plot(
        [], [], color=color, linewidth=2.0, linestyle=line_style,
        label=f"{label} · 10/25/50/80/95/99/99.5%")
