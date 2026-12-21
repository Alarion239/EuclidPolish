"""The plate of the fitted star population: counts and colors."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from euclid_polish_lab.visualization.population_plates.common import (
    EUCLID_OBS,
    TNG,
    draw_points,
    finish_frame,
    render_plate,
    shade_interval,
    xy,
)
from euclid_polish_lab.visualization.presentation_style import (
    FIGURE_TITLE_SIZE,
    INK,
    LEGEND_SIZE,
    MUTED,
    NOTE_SIZE,
)

_FITTED = EUCLID_OBS
_PREDICTED = "#d95f02"
_MEASURED = TNG
_COLOR_TITLES = {
    "vis_y": r"VIS $-$ Y$_E$ colour",
    "y_j": r"Y$_E$ $-$ J$_E$ colour",
    "j_h": r"J$_E$ $-$ H$_E$ colour",
}


def render_star_population_calibration(
    calibration: Mapping[str, Any], *, output_format: str = "png", dpi: int = 300,
    include_gaia: bool = False,
) -> bytes:
    """Render the star fit: the counts and, for each color, the fit against the measured colors.

    Parameters
    ----------
    calibration : mapping
        The star fit as the calibration stores it.
    output_format : str
        ``"png"``, ``"pdf"`` or ``"svg"``.
    dpi : int
        Resolution, kept within 120 and 600.
    include_gaia : bool
        Add the native Gaia G_AB counts and their own straight line for comparison. The figure of the
        paper has them; the console shows Euclid alone.

    Raises
    ------
    ValueError
        When the fit lacks the curves to draw, or the format is unknown.
    """
    return render_plate(
        partial(_draw, calibration=calibration, include_gaia=include_gaia),
        figsize=(15.8, 10.8), output_format=output_format, dpi=dpi)


def _draw(figure: Figure, *, calibration: Mapping[str, Any], include_gaia: bool) -> None:
    diagnostics = calibration.get("diagnostics") or {}
    density = diagnostics.get("stellar_density_by_magnitude")
    parameters = diagnostics.get("parameters") or {}
    if not density or not all(parameters.get(key) for key in _COLOR_TITLES):
        raise ValueError("stellar calibration has no publication diagnostics")
    axes = figure.subplots(2, 2)
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.12, top=0.84, wspace=0.23, hspace=0.42)
    counts_panel, *color_panels = axes.ravel()
    _draw_counts(counts_panel, density, include_gaia)
    for ax, (key, title) in zip(color_panels, _COLOR_TITLES.items(), strict=True):
        _draw_color(ax, parameters[key], title)
    for ax in axes.ravel():
        finish_frame(ax)
    _draw_heading(figure, calibration, include_gaia)
    figure.legend(
        *color_panels[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
        fontsize=LEGEND_SIZE, bbox_to_anchor=(0.53, 0.025), columnspacing=1.8)


def _draw_counts(ax: Axes, density: Mapping[str, Any], include_gaia: bool) -> None:
    draw_points(
        ax, xy(density, "observed"), color=INK, label="Q1 PHZ VIS counts", size=7, edge_width=1.5)
    ax.plot(
        *xy(density, "fitted"), color=_FITTED, linewidth=2.5, label="Q1-normalized straight law", zorder=3)
    fit_ranges = density.get("fit_ranges") or {}
    if include_gaia:
        _draw_gaia_counts(ax, density)
    shade_interval(ax, fit_ranges.get("q1"), color=_FITTED, alpha=0.055)
    if include_gaia:
        shade_interval(ax, fit_ranges.get("gaia"), color=TNG, alpha=0.055)
    ax.set_title(
        "Stellar brightness law and Gaia comparison" if include_gaia else "Stellar brightness law",
        loc="left")
    ax.set_xlabel(str(density.get("x_label") or "VIS PSF magnitude [AB]"))
    ax.set_ylabel(str(density.get("unit") or "stars arcmin$^{-2}$ mag$^{-1}$"))
    ax.set_xlim(12, 25)
    ax.set_yscale("log")
    ax.legend(loc="upper left", frameon=False, fontsize=LEGEND_SIZE)


def _draw_gaia_counts(ax: Axes, density: Mapping[str, Any]) -> None:
    observed = xy(density, "gaia_observed", x_field="gaia_x")
    if observed[0].size:
        draw_points(
            ax, observed, color=TNG, label="native Gaia G$_{AB}$ counts", marker="s", size=4.2,
            edge_width=1.1)
    fitted = xy(density, "gaia_fitted", x_field="gaia_x")
    if fitted[0].size:
        ax.plot(
            *fitted, color=TNG, linewidth=2.1, linestyle=(0, (6, 3)),
            label="Gaia straight-region fit (comparison)", zorder=3)


def _draw_color(ax: Axes, color: Mapping[str, Any], title: str) -> None:
    ax.plot(
        *xy(color, "fitted"), color=_FITTED, linewidth=2.5, label="Fitted true-colour population")
    draw_points(
        ax, xy(color, "observed"), color=INK, label="Estimated true colours of observed stars", size=4.8,
        edge_width=1.15, zorder=5)
    ax.plot(
        *xy(color, "posterior_predictive"), color=_PREDICTED, linewidth=2.4,
        label="Estimated colours with simulated Euclid noise")
    ax.plot(
        *xy(color, "dirty_observed"), color=_MEASURED, linewidth=2.0, linestyle=(0, (5, 3)),
        label="Raw Euclid catalogue colours")
    ax.set_title(title, loc="left")
    ax.set_xlabel("AB colour (mag)")
    ax.set_ylabel("probability density")
    ax.set_ylim(bottom=0)


def _draw_heading(figure: Figure, calibration: Mapping[str, Any], include_gaia: bool) -> None:
    density = (calibration.get("population") or {}).get("density_arcmin2")
    matched = (calibration.get("coverage") or {}).get("high_quality_matched_rows", 0)
    area = (calibration.get("population_provenance") or {}).get("area_deg2", 63.1)
    density_text = "—" if density is None else f"{float(density):.2f} arcmin$^{{-2}}$"
    title = "Stellar population calibration · Q1 PHZ × Euclid MER"
    figure.suptitle(
        f"{title} (Gaia DR3 comparison)" if include_gaia else title, x=0.075, y=0.985, ha="left",
        fontsize=FIGURE_TITLE_SIZE, fontweight=700, color=INK)
    figure.text(
        0.075, 0.915,
        f"$n_\\star$ = {density_text}  ·  "
        f"$N_\\mathrm{{match}}$ = {int(matched):,}  ·  "
        f"$A_\\mathrm{{Q1}}$ = {float(area):g} deg$^2$",
        ha="left", va="center", fontsize=NOTE_SIZE, color=MUTED)
