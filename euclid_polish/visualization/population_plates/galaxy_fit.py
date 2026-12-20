"""The plate of the fitted galaxy population: counts, sizes and how size follows brightness."""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

from matplotlib.figure import Figure

from euclid_polish.visualization.population_plates.common import (
    EUCLID_OBS,
    TNG,
    density_text,
    faint_density_cap,
    finish_axis,
    line,
    observed,
    xy,
)
from euclid_polish.visualization.presentation_style import (
    AXIS_LABEL_SIZE,
    INK,
    LEGEND_SIZE,
    MUTED,
    PAPER,
    presentation_rc,
)


def render_population_atlas(
    calibration: Mapping[str, Any], *, output_format: str = "png", dpi: int = 300,
) -> bytes:
    """Render the active Euclid-only brightness-radius calibration."""
    fmt = output_format.lower()
    if fmt not in {"png", "pdf", "svg"}:
        raise ValueError("output_format must be png, pdf, or svg")
    dpi = max(120, min(int(dpi), 600))
    brightness = calibration.get("magnitude_plot") or {}
    brightness_law = brightness.get("law") or {}
    generation_law = brightness.get("generation_law") or {}
    plots = calibration.get("plots") or {}
    radius = plots.get("radius") or {}
    relation = plots.get("conditional_radius") or {}
    if not brightness_law or not generation_law or not radius or not relation:
        raise ValueError("Euclid joint fit has no publication diagnostics")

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
        fig = Figure(figsize=(16.8, 6.7))
        axes = fig.subplots(1, 3)
        fig.subplots_adjust(
            left=0.062, right=0.992, bottom=0.30, top=0.93, wspace=0.30,
        )

        observed_brightness = brightness.get("observed") or {}
        line(
            axes[0], brightness_law, "density", color=TNG,
            label="Q1 2FWHM fitted main law",
            width=2.7,
        )
        line(
            axes[0], generation_law, "density", color="#168f65",
            label="generation law: continuous bright bridge + main + flat",
            width=3.0,
        )
        observed_x, observed_y = xy(observed_brightness, "density")
        if observed_x.size:
            axes[0].plot(
                observed_x, observed_y, linestyle="none", marker="o",
                markersize=4.6, markerfacecolor=PAPER,
                markeredgecolor=EUCLID_OBS, markeredgewidth=1.2,
                label="Q1 MER + PHZ 2FWHM counts", zorder=4,
            )
        fit_interval = brightness.get("fit_interval") or []
        if len(fit_interval) == 2:
            axes[0].axvspan(
                float(fit_interval[0]), float(fit_interval[1]),
                color=EUCLID_OBS, alpha=0.07, linewidth=0,
            )
        extrapolated = brightness.get("extrapolated_interval") or []
        if len(extrapolated) == 2:
            axes[0].axvspan(
                float(extrapolated[0]), float(extrapolated[1]),
                color=TNG, alpha=0.08, linewidth=0,
            )
        break_magnitude = brightness.get("break_magnitude")
        if break_magnitude is not None:
            # The flat faint tail sits at the artifact's own cap (the peak
            # observed Q1 density), read from the payload; with no recorded
            # cap only the break is labelled.
            faint_cap = faint_density_cap(calibration)
            break_label = "break" if faint_cap is None else (
                f"break; faint tail = {density_text(faint_cap)} "
                r"arcmin$^{-2}$ mag$^{-1}$"
            )
            axes[0].axvline(
                float(break_magnitude), color="#168f65",
                linewidth=1.3, linestyle=(0, (2, 3)), alpha=0.75,
                label=break_label,
            )
        axes[0].set_xlim(14, 29)
        finish_axis(
            axes[0], "VIS 2FWHM count distribution",
            "VIS 2FWHM aperture magnitude [AB]",
            "objects arcmin$^{-2}$ mag$^{-1}$",
            logarithmic_y=True,
        )

        radius_x, radius_observed = xy(radius, "observed_density")
        if radius_x.size:
            axes[1].plot(
                radius_x, radius_observed, linestyle="none", marker="o",
                markersize=4.6, markerfacecolor=PAPER,
                markeredgecolor=EUCLID_OBS, markeredgewidth=1.2,
                label="Euclid PHZ/MER cleaned circularized Sérsic $R_e$",
                zorder=4,
            )
        q1_weighted_x, q1_weighted_density = xy(
            radius, "q1_weighted_density",
        )
        if q1_weighted_x.size:
            axes[1].plot(
                q1_weighted_x, q1_weighted_density,
                color=TNG, linewidth=2.7,
                label="conditional fit × Q1 magnitude counts", zorder=3,
            )
            generation_radius_x, generation_radius_density = xy(
                radius, "density",
            )
            axes[1].plot(
                generation_radius_x, generation_radius_density,
                color="#168f65", linewidth=2.2, linestyle=(0, (4, 3)),
                label="generation marginal (VIS 14–29)", zorder=2,
            )
        else:
            line(
                axes[1], radius, "density", color=TNG,
                label="joint-fit $R_e$ marginal", width=2.7,
            )
        finish_axis(
            axes[1], "Euclid half-light radius",
            r"log$_{10}(R_{e,\mathrm{circ}}/\mathrm{arcsec})$",
            r"objects arcmin$^{-2}$ dex$^{-1}$",
            logarithmic_y=True,
        )

        relation_payload = {
            "x": relation.get("magnitude") or [],
            "observed": relation.get("observed_mean_log10_arcsec") or [],
            "model": relation.get("model_mean_log10_arcsec") or [],
            "low": relation.get("model_core_low_log10_arcsec") or [],
            "high": relation.get("model_core_high_log10_arcsec") or [],
        }
        relation_x, relation_low = xy(relation_payload, "low")
        _, relation_high = xy(relation_payload, "high")
        if relation_x.size and relation_x.size == relation_high.size:
            axes[2].fill_between(
                relation_x, relation_low, relation_high,
                color=TNG, alpha=0.14, linewidth=0,
                label=r"Gaussian core 1$\sigma$ scatter",
            )
        conditional_fit_interval = relation.get("fit_interval") or []
        if len(conditional_fit_interval) == 2:
            axes[2].axvspan(
                float(conditional_fit_interval[0]),
                float(conditional_fit_interval[1]),
                color=EUCLID_OBS, alpha=0.05, linewidth=0,
            )
        observed(
            axes[2], relation_payload, color=EUCLID_OBS,
            label="Euclid binned mean",
        )
        line(
            axes[2], relation_payload, "model", color=TNG,
            label="straight conditional mean",
            width=2.7,
        )
        axes[2].set_xlim(14, 29)
        if break_magnitude is not None:
            axes[2].axvline(
                float(break_magnitude), color="#168f65",
                linewidth=2.0, linestyle=(0, (2, 3)),
                label="generation-law break",
            )
        finish_axis(
            axes[2], "Joint brightness-size relation",
            "VIS 2FWHM aperture magnitude [AB]",
            r"mean log$_{10}(R_{e,\mathrm{circ}}/\mathrm{arcsec})$",
            zero_floor=False,
        )

        handles, labels = [], []
        for ax in axes:
            for handle, label in zip(
                *ax.get_legend_handles_labels(), strict=True,
            ):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
        fig.legend(
            handles, labels, loc="lower center", ncol=4, frameon=False,
            fontsize=LEGEND_SIZE, handlelength=2.2,
            bbox_to_anchor=(0.5, 0.02), columnspacing=2.0,
        )

        buffer = io.BytesIO()
        fig.savefig(buffer, format=fmt, dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()
