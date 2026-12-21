"""The plate of the fitted galaxy population: counts, sizes and how size follows brightness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from euclid_polish.io.tolerant import finite
from euclid_polish_lab.visualization.population_plates.common import (
    EUCLID_OBS,
    GENERATION,
    TNG,
    draw_points,
    finish_axis,
    render_plate,
    shade_interval,
    xy,
)
from euclid_polish_lab.visualization.presentation_style import LEGEND_SIZE

_VIS_RANGE = (14, 29)


def render_population_atlas(
    calibration: Mapping[str, Any], *, output_format: str = "png", dpi: int = 300,
) -> bytes:
    """Render the fitted galaxy population with the survey data behind it.

    Parameters
    ----------
    calibration : mapping
        The galaxy fit as the calibration stores it.
    output_format : str
        ``"png"``, ``"pdf"`` or ``"svg"``.
    dpi : int
        Resolution, kept within 120 and 600.

    Raises
    ------
    ValueError
        When the fit lacks the curves to draw, or the format is unknown.
    """
    return render_plate(
        partial(_draw, calibration=calibration), figsize=(16.8, 6.7), output_format=output_format, dpi=dpi)


def _draw(figure: Figure, *, calibration: Mapping[str, Any]) -> None:
    brightness = calibration.get("magnitude_plot") or {}
    plots = calibration.get("plots") or {}
    radius = plots.get("radius") or {}
    relation = plots.get("conditional_radius") or {}
    if not (brightness.get("law") and brightness.get("generation_law") and radius and relation):
        raise ValueError("Euclid joint fit has no publication diagnostics")
    axes = figure.subplots(1, 3)
    figure.subplots_adjust(left=0.062, right=0.992, bottom=0.30, top=0.93, wspace=0.30)
    _draw_counts(axes[0], brightness, _faint_density_cap(calibration))
    _draw_radii(axes[1], radius)
    _draw_relation(axes[2], relation, brightness.get("break_magnitude"))
    _draw_legend(figure, axes)


def _draw_counts(ax: Axes, brightness: Mapping[str, Any], faint_cap: float | None) -> None:
    ax.plot(
        *xy(brightness["law"], "density"), color=TNG, linewidth=2.7, linestyle="-",
        label="Q1 2FWHM fitted main law", zorder=3)
    ax.plot(
        *xy(brightness["generation_law"], "density"), color=GENERATION, linewidth=3.0, linestyle="-",
        label="generation law: continuous bright bridge + main + flat", zorder=3)
    observed = xy(brightness.get("observed") or {}, "density")
    if observed[0].size:
        draw_points(ax, observed, color=EUCLID_OBS, label="Q1 MER + PHZ 2FWHM counts")
    shade_interval(ax, brightness.get("fit_interval"), color=EUCLID_OBS, alpha=0.07)
    shade_interval(ax, brightness.get("extrapolated_interval"), color=TNG, alpha=0.08)
    break_magnitude = brightness.get("break_magnitude")
    if break_magnitude is not None:
        label = "break" if faint_cap is None else (
            f"break; faint tail = {_density_text(faint_cap)} " r"arcmin$^{-2}$ mag$^{-1}$")
        ax.axvline(
            float(break_magnitude), color=GENERATION, linewidth=1.3, linestyle=(0, (2, 3)), alpha=0.75,
            label=label)
    ax.set_xlim(*_VIS_RANGE)
    finish_axis(
        ax, "VIS 2FWHM count distribution", "VIS 2FWHM aperture magnitude [AB]",
        "objects arcmin$^{-2}$ mag$^{-1}$", logarithmic_y=True)


def _faint_density_cap(calibration: Mapping[str, Any]) -> float | None:
    """The flat density of the faint tail, ``None`` when the fit did not record it."""
    for block in ("magnitude_plot", "generation"):
        cap = finite((calibration.get(block) or {}).get("differential_density_cap_arcmin2_mag"))
        if cap is not None and cap > 0.0:
            return cap
    return None


def _density_text(value: float) -> str:
    """Three significant figures; whole numbers from 100 up (no ``1e+03``)."""
    return f"{value:.0f}" if abs(value) >= 100.0 else f"{value:.3g}"


def _draw_radii(ax: Axes, radius: Mapping[str, Any]) -> None:
    observed = xy(radius, "observed_density")
    if observed[0].size:
        draw_points(
            ax, observed, color=EUCLID_OBS, label="Euclid PHZ/MER cleaned circularized Sérsic $R_e$")
    generated, survey_weighted = xy(radius, "density"), xy(radius, "q1_weighted_density")
    if survey_weighted[0].size:
        ax.plot(
            *survey_weighted, color=TNG, linewidth=2.7, label="conditional fit × Q1 magnitude counts",
            zorder=3)
        ax.plot(
            *generated, color=GENERATION, linewidth=2.2, linestyle=(0, (4, 3)),
            label="generation marginal (VIS 14–29)", zorder=2)
    else:
        ax.plot(
            *generated, color=TNG, linewidth=2.7, linestyle="-", label="joint-fit $R_e$ marginal", zorder=3)
    finish_axis(
        ax, "Euclid half-light radius", r"log$_{10}(R_{e,\mathrm{circ}}/\mathrm{arcsec})$",
        r"objects arcmin$^{-2}$ dex$^{-1}$", logarithmic_y=True)


def _draw_relation(ax: Axes, relation: Mapping[str, Any], break_magnitude: float | None) -> None:
    """Draw the mean size at every brightness with the scatter of the fit around it."""
    x, low = xy(relation, "model_core_low_log10_arcsec", x_field="magnitude")
    _, high = xy(relation, "model_core_high_log10_arcsec", x_field="magnitude")
    if x.size and x.size == high.size:
        ax.fill_between(x, low, high, color=TNG, alpha=0.14, linewidth=0,
                        label=r"Gaussian core 1$\sigma$ scatter")
    shade_interval(ax, relation.get("fit_interval"), color=EUCLID_OBS, alpha=0.05)
    draw_points(
        ax, xy(relation, "observed_mean_log10_arcsec", x_field="magnitude"), color=EUCLID_OBS,
        label="Euclid binned mean", size=5.4, edge_width=1.35)
    ax.plot(
        *xy(relation, "model_mean_log10_arcsec", x_field="magnitude"), color=TNG, linewidth=2.7,
        linestyle="-", label="straight conditional mean", zorder=3)
    ax.set_xlim(*_VIS_RANGE)
    if break_magnitude is not None:
        ax.axvline(float(break_magnitude), color=GENERATION, linewidth=2.0, linestyle=(0, (2, 3)),
                   label="generation-law break")
    finish_axis(
        ax, "Joint brightness-size relation", "VIS 2FWHM aperture magnitude [AB]",
        r"mean log$_{10}(R_{e,\mathrm{circ}}/\mathrm{arcsec})$", zero_floor=False)


def _draw_legend(figure: Figure, axes: Sequence[Axes]) -> None:
    """One legend for all panels, with every label once."""
    entries: dict[str, Any] = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(label, handle)
    figure.legend(
        list(entries.values()), list(entries), loc="lower center", ncol=4, frameon=False,
        fontsize=LEGEND_SIZE, handlelength=2.2, bbox_to_anchor=(0.5, 0.02), columnspacing=2.0)
