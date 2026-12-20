"""The plate of the fitted star population: counts and colors."""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

from matplotlib.figure import Figure

from euclid_polish.visualization.population_plates.common import (
    STAR_MEASURED,
    STAR_MODEL,
    STAR_PREDICTION,
    TNG,
    xy,
)
from euclid_polish.visualization.presentation_style import (
    AXIS_LABEL_SIZE,
    FIGURE_TITLE_SIZE,
    GRID,
    INK,
    LEGEND_SIZE,
    MUTED,
    NOTE_SIZE,
    PAPER,
    TICK_LABEL_SIZE,
    presentation_rc,
)


def render_star_population_calibration(
    calibration: Mapping[str, Any], *, output_format: str = "png", dpi: int = 300,
    include_gaia: bool = False,
) -> bytes:
    """Render the active stellar calibration as one plate.

    The density panel shows the Q1 PHZ VIS counts and the Q1-normalised
    straight law; the three colour panels separate the fitted true-colour
    population, inferred true colours, noise-simulated colours, and raw
    catalogue colours. ``include_gaia`` adds, for comparison, the native Gaia
    G_AB counts and their own straight-region fit to the density panel — the paper's
    figure (``paper_figures/build_figures.py``) keeps them; the console plate
    does not (the Gaia counts were deleted from the console).
    """
    fmt = output_format.lower()
    if fmt not in {"png", "pdf", "svg"}:
        raise ValueError("output_format must be png, pdf, or svg")
    dpi = max(120, min(int(dpi), 600))
    diagnostics = calibration.get("diagnostics") or {}
    density = diagnostics.get("stellar_density_by_magnitude") or {}
    parameters = diagnostics.get("parameters") or {}
    colors = [parameters.get(key) or {} for key in ("vis_y", "y_j", "j_h")]
    if not density or any(not payload for payload in colors):
        raise ValueError("stellar calibration has no publication diagnostics")


    style = {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.labelsize": AXIS_LABEL_SIZE,
    }
    with presentation_rc(style):
        fig = Figure(figsize=(15.8, 10.8))
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(
            left=0.075, right=0.985, bottom=0.12, top=0.84,
            wspace=0.23, hspace=0.42,
        )

        ax_density = axes[0, 0]
        x_obs, y_obs = xy(density, "observed")
        x_fit, y_fit = xy(density, "fitted")
        ax_density.plot(
            x_obs, y_obs, linestyle="none", marker="o", markersize=7,
            markerfacecolor=PAPER, markeredgecolor=INK, markeredgewidth=1.5,
            label="Q1 PHZ VIS counts", zorder=4,
        )
        ax_density.plot(
            x_fit, y_fit, color=STAR_MODEL, linewidth=2.5,
            label="Q1-normalized straight law", zorder=3,
        )
        x_gaia, y_gaia = xy(
            density, "gaia_observed", x_field="gaia_x",
        )
        x_gaia_fit, y_gaia_fit = xy(
            density, "gaia_fitted", x_field="gaia_x",
        )
        if include_gaia and x_gaia.size:
            ax_density.plot(
                x_gaia, y_gaia, linestyle="none", marker="s", markersize=4.2,
                markerfacecolor=PAPER, markeredgecolor=TNG,
                markeredgewidth=1.1, label="native Gaia G$_{AB}$ counts",
                zorder=4,
            )
        if include_gaia and x_gaia_fit.size:
            ax_density.plot(
                x_gaia_fit, y_gaia_fit, color=TNG, linewidth=2.1,
                linestyle=(0, (6, 3)), label="Gaia straight-region fit (comparison)",
                zorder=3,
            )
        fit_ranges = density.get("fit_ranges") or {}
        windows = (("q1", STAR_MODEL), ("gaia", TNG)) if include_gaia else (("q1", STAR_MODEL),)
        for key, color in windows:
            interval = fit_ranges.get(key) or []
            if len(interval) == 2:
                ax_density.axvspan(
                    float(interval[0]), float(interval[1]),
                    color=color, alpha=0.055, linewidth=0,
                )
        ax_density.set_title(
            "Stellar brightness law and Gaia comparison" if include_gaia
            else "Stellar brightness law", loc="left")
        ax_density.set_xlabel(str(density.get("x_label") or "VIS PSF magnitude [AB]"))
        ax_density.set_ylabel(str(density.get("unit") or "stars arcmin$^{-2}$ mag$^{-1}$"))
        ax_density.set_xlim(12, 25)
        ax_density.set_yscale("log")
        ax_density.legend(loc="upper left", frameon=False, fontsize=LEGEND_SIZE)

        color_titles = {
            "vis_y": r"VIS $-$ Y$_E$ colour",
            "y_j": r"Y$_E$ $-$ J$_E$ colour",
            "j_h": r"J$_E$ $-$ H$_E$ colour",
        }
        legend_handles = None
        legend_labels = None
        for ax, key, payload in zip(
            (axes[0, 1], axes[1, 0], axes[1, 1]),
            ("vis_y", "y_j", "j_h"), colors, strict=True,
        ):
            x_fit, y_fit = xy(payload, "fitted")
            x_obs, y_obs = xy(payload, "observed")
            x_pred, y_pred = xy(payload, "posterior_predictive")
            x_meas, y_meas = xy(payload, "dirty_observed")
            ax.plot(
                x_fit, y_fit, color=STAR_MODEL, linewidth=2.5,
                label="Fitted true-colour population",
            )
            ax.plot(
                x_obs, y_obs, linestyle="none", marker="o", markersize=4.8,
                markerfacecolor=PAPER, markeredgecolor=INK,
                markeredgewidth=1.15,
                label="Estimated true colours of observed stars",
                zorder=5,
            )
            ax.plot(
                x_pred, y_pred, color=STAR_PREDICTION, linewidth=2.4,
                label="Estimated colours with simulated Euclid noise",
            )
            ax.plot(
                x_meas, y_meas, color=STAR_MEASURED, linewidth=2.0,
                linestyle=(0, (5, 3)), label="Raw Euclid catalogue colours",
            )
            ax.set_title(color_titles[key], loc="left")
            ax.set_xlabel("AB colour (mag)")
            ax.set_ylabel("probability density")
            ax.set_ylim(bottom=0)
            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

        for ax in axes.ravel():
            ax.grid(True, color=GRID, linewidth=0.55, alpha=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(
                colors=INK, labelsize=TICK_LABEL_SIZE, width=1.0, length=4.5,
            )

        population = calibration.get("population") or {}
        coverage = calibration.get("coverage") or {}
        density_value = population.get("density_arcmin2")
        density_text = (
            f"{float(density_value):.2f} arcmin$^{{-2}}$"
            if density_value is not None else "—"
        )
        provenance = calibration.get("population_provenance") or {}
        fig.suptitle(
            "Stellar population calibration · Q1 PHZ × Euclid MER (Gaia DR3 comparison)"
            if include_gaia else
            "Stellar population calibration · Q1 PHZ × Euclid MER",
            x=0.075, y=0.985, ha="left",
            fontsize=FIGURE_TITLE_SIZE, fontweight=700, color=INK,
        )
        fig.text(
            0.075, 0.915,
            f"$n_\\star$ = {density_text}  ·  "
            f"$N_\\mathrm{{match}}$ = {int(coverage.get('high_quality_matched_rows', 0)):,}  ·  "
            f"$A_\\mathrm{{Q1}}$ = {float(provenance.get('area_deg2', 63.1)):g} deg$^2$",
            ha="left", va="center", fontsize=NOTE_SIZE, color=MUTED,
        )
        if legend_handles and legend_labels:
            fig.legend(
                legend_handles, legend_labels, loc="lower center", ncol=4,
                frameon=False, fontsize=LEGEND_SIZE,
                bbox_to_anchor=(0.53, 0.025), columnspacing=1.8,
            )

        buffer = io.BytesIO()
        fig.savefig(buffer, format=fmt, dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()
