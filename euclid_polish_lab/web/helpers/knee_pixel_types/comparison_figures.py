"""The PNG figures of compared models."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from euclid_polish_lab.eval import knee_pixel_types as kt
from euclid_polish_lab.web.helpers.knee_pixel_types.comparison import (
    Pairs,
    Prepared,
    Quantiles,
    knee_curves,
    share_difference,
)
from euclid_polish_lab.web.helpers.knee_pixel_types.drawing import (
    VIRIDIS,
    axes_grid,
    legend,
    save,
    scene_name,
    show_stamp,
    stretch,
)
from euclid_polish_lab.web.helpers.knee_pixel_types.samples import BANDS, N_BINS, bin_centers_log, bin_label
from euclid_polish_lab.web.helpers.knee_pixel_types.views import bin_labels

#: Colors of the models, which also limit how many one figure takes.
MODEL_COLORS = ("#3b6fb6", "#c8502d", "#2a9d8f", "#8e44ad", "#d4a017", "#5b5b5b", "#e377c2", "#17becf")


def _points(quantiles: Quantiles) -> tuple[np.ndarray, np.ndarray]:
    """Bin centers and the ``(bins, 3)`` quantiles of the bins that have some."""
    found = [index for index, values in enumerate(quantiles) if values is not None]
    values = [values for values in quantiles if values is not None]
    return bin_centers_log()[found], np.array(values).reshape(-1, 3)


def knee_curves_figure(path: Path, prepared: Prepared, kind: str) -> None:
    """Effective knee and preference of the network per brightness bin, every model overlaid."""
    figure, grid = axes_grid(2, len(BANDS), (4.2 * len(BANDS), 7.0))
    for column, band in enumerate(BANDS):
        top, bottom = grid[:, column]
        for color, (name, fields) in zip(MODEL_COLORS, prepared.items(), strict=False):
            curves = knee_curves(fields.samples, column)
            for ax, quantiles in ((top, curves.knee), (bottom, curves.preference)):
                centers, values = _points(quantiles)
                ax.plot(centers, values[:, 1], color=color, marker="o", ms=3, label=name)
                ax.fill_between(centers, values[:, 0], values[:, 2], color=color, alpha=0.12, lw=0)
            centers, values = _points(curves.baseline)
            top.plot(centers, values[:, 1], color=color, ls=":", lw=1)
        top.plot([-3, 5], [-3, 5], ls="--", color="#999999", lw=0.8)
        top.set_title(f"{band}: effective knee (dotted: chain-rule baseline)", fontsize=8)
        bottom.set_title(f"{band}: network's own preference over the baseline", fontsize=8)
        top.set_ylabel("log₁₀ q̄ / σ", fontsize=8)
        bottom.set_ylabel("dex over baseline", fontsize=8)
        for ax in (top, bottom):
            ax.set_xlim(-3, 5)
            ax.set_xlabel("log₁₀ pixel brightness / σ", fontsize=8)
            ax.tick_params(labelsize=7)
    legend(grid[0, 0], fontsize=7)
    figure.suptitle(f"{' vs '.join(prepared)} — {kind}: the knee each pixel is read through "
                    "(median, 20–80 %)", fontsize=9)
    save(figure, path)


def _knee_labels(knees: np.ndarray, prepared: Prepared) -> list[str]:
    """Every knee, with the model that reads it when only one does."""
    known = {name: set(np.round(fields.knees, 12)) for name, fields in prepared.items()}
    labels = []
    for knee in knees:
        readers = [name for name, its_knees in known.items() if knee in its_knees]
        labels.append(f"{knee:g} e⁻" + ("" if len(readers) == len(known) else f" ({readers[0]} only)"))
    return labels


def share_difference_figure(path: Path, prepared: Prepared, kind: str) -> None:
    """Mean knee share of the second model minus the first, per knee and brightness bin."""
    (name_a, a), (name_b, b) = prepared.items()
    figure, grid = axes_grid(1, len(BANDS), (4.0 * len(BANDS), 3.9))
    for band, ax in enumerate(grid[0]):
        knees, difference = share_difference(a, b, band)
        largest = float(np.nanmax(np.abs(difference))) if np.isfinite(difference).any() else 0.05
        limit = max(0.05, largest)
        image = ax.imshow(difference, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        for (row, column), value in np.ndenumerate(difference):
            if np.isfinite(value) and abs(value) >= 0.02:
                ax.text(column, row, f"{value:+.2f}"[:5].replace("0.", "."), ha="center", va="center",
                        fontsize=6)
        ax.set_xticks(range(N_BINS), bin_labels(kind), rotation=50, ha="right", fontsize=6)
        ax.set_yticks(range(len(knees)), _knee_labels(knees, prepared), fontsize=6)
        ax.set_title(BANDS[band], fontsize=9)
        figure.colorbar(image, ax=ax, shrink=0.8)
    figure.suptitle(f"{kind}: mean knee share, {name_b} − {name_a} (red: {name_b} leans on that knee more)",
                    fontsize=9)
    save(figure, path)


def look_around_figure(path: Path, look: Mapping[str, Mapping[str, Mapping[int, list[float]]]],
                       kind: str) -> None:
    """How far around a pixel the knee choice looks: a color per brightness bin, a line style per model."""
    styles = ("-", "--", ":", "-.")
    colors = VIRIDIS(np.linspace(0.0, 0.92, N_BINS))
    radii = np.asarray(kt.LOOK_RADII, np.float64)
    figure, grid = axes_grid(1, len(BANDS), (3.9 * len(BANDS), 3.6))
    for ax, (band, models) in zip(grid[0], look.items(), strict=True):
        for style, (model, rows) in zip(styles, models.items(), strict=False):
            for index, rho in sorted(rows.items()):
                label = f"{model} · {bin_label(index, kind)}" if band == BANDS[0] else None
                ax.plot(radii, rho, ls=style, color=colors[index], label=label)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.set_ylim(-0.3, 1.0)
        ax.set_title(band, fontsize=9)
        ax.set_xlabel("radius r (HR px)", fontsize=8)
        ax.tick_params(labelsize=7)
    grid[0, 0].set_ylabel("Spearman ρ, knee vs brightest within r", fontsize=7)
    if any(ax.get_legend_handles_labels()[0] for ax in grid[0]):
        figure.legend(fontsize=6, loc="outside right center")
    names = list(look[BANDS[0]])
    key = " / ".join(f"{style} {name}" for style, name in zip(styles, names, strict=False))
    figure.suptitle(f"{' vs '.join(names)} — {kind}: how far around a pixel the knee choice looks ({key})",
                    fontsize=9)
    save(figure, path)


def pairs_figure(path: Path, found: Pairs, models: tuple[str, str], band: str, kind: str) -> None:
    """Median stamps of the pixels that model B reads through a lower, the same or a higher knee."""
    name_a, name_b = models
    figure, grid = axes_grid(len(found.rows), 9, (11.7, 1.55 * len(found.rows) + 0.8))
    for axes, row in zip(grid, found.rows, strict=True):
        norm = stretch(row.images())
        for group, (label, cell) in enumerate(zip(("B lower", "same", "B higher"), row.cells, strict=True)):
            head = f"{bin_label(row.index, kind)}\n" if group == 0 else "\n"
            show_stamp(axes[3 * group], cell.sr_a, norm, f"{head}{label} · n={cell.n}\n{name_a}")
            show_stamp(axes[3 * group + 1], cell.sr_b, norm, f"Δ={cell.delta:+.2f} dex\n{name_b}")
            show_stamp(axes[3 * group + 2], cell.scene, norm, "\n" + scene_name(kind))
    figure.suptitle(f"{kind} {band}: the same pixels, read by {name_b} through a lower / the same / a higher "
                    f"knee than by {name_a}\n(Δ = log q̄_B − log q̄_A; median stamps in σ, brighter side up)",
                    fontsize=8)
    save(figure, path)
