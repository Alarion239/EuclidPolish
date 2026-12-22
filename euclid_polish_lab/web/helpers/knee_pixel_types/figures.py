"""The PNG figures of one analyzed model."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm

from euclid_polish_lab.eval import knee_pixel_types as kt
from euclid_polish_lab.web.helpers.knee_pixel_types.analysis import BandAnalysis, KneeType
from euclid_polish_lab.web.helpers.knee_pixel_types.drawing import (
    FAINTEST,
    VIRIDIS,
    axes_grid,
    legend,
    save,
    scene_name,
    show_occupancy,
    show_stamp,
    stretch,
)
from euclid_polish_lab.web.helpers.knee_pixel_types.samples import (
    BANDS,
    EDGES,
    MIN_GROUP,
    N_BINS,
    bin_centers_log,
    bin_label,
)

GROUP_COLORS = {"lower": "#3b6fb6", "usual": "#7a7a7a", "higher": "#c8502d"}
#: The measures compared between the groups: key of the summary, label, logarithmic axis.
FEATURES = (("lr_block_sigma_median", "LR 3×3 block mean |x| (σ)", True),
            ("nearest_source_px", "distance to nearest >1σ pixel (px)", False),
            ("stamp_peak_sigma", "brightest pixel within 20 px (σ)", True),
            ("peak_ratio", "brightest within 4 px / center", True),
            ("local_max", "fraction at a local maximum", False),
            ("rel_slope", "|∇| / center", False))

Analyses = Mapping[str, BandAnalysis]


def class_feature(kind: str) -> tuple[str, tuple[str, ...]]:
    """The class measure of a kind of field: its label and the classes it adds up."""
    if kind == "synthetic":
        return "star fraction", ("saturated", "star core", "star wing")
    return "blank fraction", ("blank",)


def _draw_knee_map(ax: Axes, band: str, analysis: BandAnalysis, knees: np.ndarray) -> None:
    pixels = analysis.samples
    centers = bin_centers_log()
    log_knees = np.log10(knees / analysis.sigma)
    bright = np.log10(np.clip(pixels.bright, FAINTEST, 1e5))
    ok = np.isfinite(pixels.log_q)
    ax.hist2d(bright[ok], pixels.log_q[ok],
              bins=[np.linspace(-3, 5, 65), np.linspace(log_knees[0], log_knees[-1], 49)],
              weights=pixels.weight[ok], cmap="Greys", norm=LogNorm(), rasterized=True)
    stats = analysis.groupings["raw"].stats
    keep = [index for index, stat in enumerate(stats) if stat["n"] >= MIN_GROUP]
    ax.plot(centers[keep], [stats[i]["median"] for i in keep], color="#c8502d", lw=1.8,
            marker="o", ms=3, label="median")
    ax.fill_between(centers[keep], [stats[i]["q20"] for i in keep], [stats[i]["q80"] for i in keep],
                    color="#c8502d", alpha=0.18, lw=0, label="20–80 %")
    ax.plot(centers[keep], np.array([analysis.baseline[i] for i in keep], np.float64), color="#e9a23b",
            lw=1.4, ls="-.", marker="s", ms=2.5, label="chain-rule baseline")
    ax.plot([-3, 5], [-3, 5], ls="--", color="#3b6fb6", lw=1, label="knee = brightness")
    for knee, log_knee in zip(knees, log_knees, strict=True):
        ax.axhline(log_knee, color="#cccccc", lw=0.5, zorder=0)
        ax.text(4.95, log_knee, f"{knee:g} e⁻", fontsize=6, color="#888888", ha="right", va="bottom")
    ax.axvline(0, ls=":", color="#2a9d8f", lw=1)
    ax.axvline(-2, color="#999999", lw=0.6)
    ax.text(-2.5, log_knees[-1], "empty\nsky", fontsize=6, ha="center", va="top", color="#666666")
    ax.set_xlim(-3, 5)
    ax.set_ylim(log_knees[0] - 0.1, log_knees[-1] + 0.1)
    ax.set_title(f"{band} (σ = {analysis.sigma:.3g} e⁻; {analysis.blank_fraction:.1%} blank left out)",
                 fontsize=9)
    ax.set_xlabel("log₁₀ pixel brightness / σ")
    ax.set_ylabel("log₁₀ effective knee q̄ / σ")


def knee_map(path: Path, analyses: Analyses, knees: np.ndarray, kind: str, title: str) -> None:
    """The effective knee of every pixel against its brightness, per band."""
    figure, grid = axes_grid(1, len(BANDS), (4.3 * len(BANDS), 4.1))
    for ax, band in zip(grid[0], BANDS, strict=True):
        if band in analyses:
            _draw_knee_map(ax, band, analyses[band], knees)
        else:
            ax.set_axis_off()
    legend(grid[0, 0], fontsize=7, loc="lower right")
    figure.suptitle(f"{title} — {kind}: the knee each pixel is read through vs its brightness "
                    "(gray = how common such pixels are)")
    save(figure, path, dpi=130)


def group_grid(path: Path, analysis: BandAnalysis, band: str, kind: str, title: str, variant: str) -> None:
    """Median stamps of the lower, usual and higher pixels of every brightness bin.

    Draws nothing when no bin has all three groups.
    """
    groups = analysis.groupings[variant].groups
    rows = [index for index, cells in sorted(groups.items()) if len(cells) == len(kt.GROUPS)]
    if not rows:
        return
    figure, grid = axes_grid(len(rows), 3 * len(kt.GROUPS),
                             (1.3 * 3 * len(kt.GROUPS), 1.55 * len(rows) + 0.7))
    for row, index in enumerate(rows):
        cells = groups[index]
        norm = stretch([c.stacks.sr for c in cells.values()] + [c.stacks.scene for c in cells.values()])
        for number, name in enumerate(kt.GROUPS):
            cell = cells[name]
            head = f"{bin_label(index, kind)}\n" if number == 0 else "\n"
            show_stamp(grid[row, 3 * number], cell.stacks.sr, norm, f"{head}{name}: SR · n={cell.n}")
            show_stamp(grid[row, 3 * number + 1], cell.stacks.scene, norm,
                       f"q̄={10 ** cell.log_q:.2g}σ ({cell.preference:+.2f} dex)\n{scene_name(kind)}")
            show_occupancy(grid[row, 3 * number + 2], cell.stacks.occupancy,
                           f"\nsources (>1σ) · d={cell.distance:.0f}px")
    how = ("knee" if variant == "raw" else
           "knee than the chain rule alone gives (the network's own preference)")
    figure.suptitle(f"{title} — {kind} {band}: pixels as bright as each other, read through a LOWER, the "
                    f"USUAL or a HIGHER {how}\nmedian stamps in σ (brighter side up); q̄ = median effective "
                    f"knee (± dex over the chain-rule baseline); occupancy 0–1; d = median distance to a "
                    f">1σ pixel", fontsize=8)
    save(figure, path)


def _draw_group_features(axes: np.ndarray, analysis: BandAnalysis, kind: str, variant: str) -> None:
    """One row of :func:`group_features`: one band."""
    centers = np.sqrt(EDGES[:-1] * EDGES[1:])
    centers[0] = 10 ** -2.5
    _, classes = class_feature(kind)
    for name in kt.GROUPS:
        described = {index: row["groups"][name]
                     for index, row in enumerate(analysis.groupings[variant].summary)
                     if name in row["groups"]}
        columns = [[group[key] for group in described.values()] for key, _, _ in FEATURES]
        columns.append([sum(group["classes"].get(label, 0.0) for label in classes)
                        for group in described.values()])
        for ax, column in zip(axes, columns, strict=True):
            ax.plot([centers[index] for index in described], column, marker="o", ms=3,
                    color=GROUP_COLORS[name], label=name)


def group_features(path: Path, analyses: Analyses, kind: str, title: str, variant: str) -> None:
    """How the groups differ in every measure, per band and brightness bin."""
    columns = [(label, log) for _, label, log in FEATURES] + [(class_feature(kind)[0], False)]
    figure, grid = axes_grid(len(BANDS), len(columns), (2.9 * len(columns), 2.2 * len(BANDS)))
    for axes, band in zip(grid, BANDS, strict=True):
        if band not in analyses:
            continue
        _draw_group_features(axes, analyses[band], kind, variant)
        for ax, (label, log) in zip(axes, columns, strict=True):
            ax.set_xscale("log")
            if log:
                ax.set_yscale("symlog", linthresh=1.0)
            ax.set_title(f"{band}: {label}", fontsize=8)
            ax.tick_params(labelsize=7)
    legend(grid[0, 0], fontsize=7)
    for ax in grid[-1]:
        ax.set_xlabel("pixel brightness / σ", fontsize=8)
    what = "knee" if variant == "raw" else "knee than the chain rule gives"
    scene = "truth" if kind == "synthetic" else "LR smoothed 3×3"
    figure.suptitle(f"{title} — {kind}: how pixels read through a lower/higher {what} differ from pixels "
                    f"as bright (measured on the {scene}; medians per brightness decade)", fontsize=9)
    save(figure, path)


def _draw_type(axes: np.ndarray, number: int, knee_type: KneeType, knees: np.ndarray, kind: str,
               color: np.ndarray) -> None:
    """One column of :func:`type_figure`: share profile, stamps, occupancy, brightness."""
    text = knee_type.description
    stacks = knee_type.stacks
    axes[0].bar(range(len(knees)), text["mean_share"], color=color)
    axes[0].set_xticks(range(len(knees)), [f"{knee:g}" for knee in knees], rotation=90, fontsize=6)
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(labelsize=6)
    classes = "\n".join(f"{name} {share:.0%}" for name, share in list(text["classes"].items())[:2])
    axes[0].set_title(f"type {number} · {text['prevalence']:.1%} of pixels (n={text['n']})\n"
                      f"q̄={10 ** text['log_q_sigma_median']:.2g}σ · b={text['bright_sigma_median']:.2g}σ\n"
                      f"{classes}", fontsize=7)
    norm = stretch([stacks.sr, stacks.scene])
    show_stamp(axes[1], stacks.sr, norm, "SR (σ)")
    show_stamp(axes[2], stacks.scene, norm, f"{scene_name(kind)} (σ)")
    show_occupancy(axes[3], stacks.occupancy, f"sources >1σ · d={text['nearest_source_px']:.0f}px")
    axes[4].hist(np.log10(np.clip(knee_type.bright, FAINTEST, 1e5)), bins=np.linspace(-3, 5, 33),
                 weights=knee_type.weight, color=color)
    axes[4].axvline(0, ls=":", color="#2a9d8f", lw=1)
    axes[4].set_yticks([])
    axes[4].tick_params(labelsize=6)
    axes[4].set_xlabel("log₁₀ brightness / σ", fontsize=7)


def type_figure(path: Path, analysis: BandAnalysis, band: str, kind: str, knees: np.ndarray,
                title: str) -> None:
    """The knee types of one band, one column each. Draws nothing without types."""
    types = analysis.types
    if not types:
        return
    colors = VIRIDIS(np.linspace(0.05, 0.95, len(types)))
    figure, grid = axes_grid(5, len(types), (1.9 * len(types), 9.0))
    for number, knee_type in enumerate(types):
        _draw_type(grid[:, number], number, knee_type, knees, kind, colors[number])
    grid[0, 0].set_ylabel("mean knee share (e⁻ knees)", fontsize=7)
    figure.suptitle(f"{title} — {kind} {band}: knee types (k-means of the share profile, every brightness "
                    f"decade weighted alike), ordered by effective knee", fontsize=8)
    save(figure, path)


def types_by_brightness(path: Path, analyses: Analyses, kind: str, title: str) -> None:
    """Which knee types make up every brightness bin, per band."""
    figure, grid = axes_grid(1, len(BANDS), (4.0 * len(BANDS), 3.3))
    for ax, band in zip(grid[0], BANDS, strict=True):
        if band not in analyses:
            ax.set_axis_off()
            continue
        analysis = analyses[band]
        colors = VIRIDIS(np.linspace(0.05, 0.95, max(len(analysis.types), 1)))
        bottom = np.zeros(N_BINS)
        for number, share in enumerate(analysis.type_mix()):
            ax.bar(range(N_BINS), share, bottom=bottom, color=colors[number], label=f"type {number}",
                   width=0.9)
            bottom += share
        ax.set_xticks(range(N_BINS), [bin_label(index, kind) for index in range(N_BINS)], rotation=50,
                      fontsize=7, ha="right")
        ax.set_title(band)
        ax.set_ylim(0, 1)
    legend(grid[0, -1], fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
    figure.suptitle(f"{title} — {kind}: which knee types make up each brightness decade", fontsize=9)
    save(figure, path)


def look_around(path: Path, analyses: Analyses, kind: str, title: str) -> None:
    """How far around a pixel the knee choice looks, per band."""
    figure, grid = axes_grid(2, len(BANDS), (3.9 * len(BANDS), 6.4))
    colors = VIRIDIS(np.linspace(0.0, 0.92, N_BINS))
    radii = np.asarray(kt.LOOK_RADII, np.float64)
    for column, band in enumerate(BANDS):
        if band not in analyses:
            continue
        for row, (variant, label) in enumerate((("raw", "effective knee"),
                                                ("learned", "network's own preference"))):
            ax = grid[row, column]
            for index, rho in sorted(analyses[band].look_around[variant].items()):
                ax.plot(radii, rho, marker="o", ms=3, color=colors[index], label=bin_label(index, kind))
            ax.axhline(0, color="#999999", lw=0.6)
            ax.set_ylim(-0.3, 1.0)
            ax.set_title(f"{band}: {label}", fontsize=8)
            ax.set_xlabel("radius r (HR px)", fontsize=8)
            ax.set_ylabel("Spearman ρ with brightest within r", fontsize=7)
            ax.tick_params(labelsize=7)
    legend(grid[0, -1], fontsize=6, title="pixel brightness", title_fontsize=6, loc="lower right")
    figure.suptitle(f"{title} — {kind}: how far around a pixel the knee choice looks (at fixed brightness, "
                    f"the rank correlation of its knee with the brightest {scene_name(kind)} pixel within r)",
                    fontsize=8)
    save(figure, path)


def mechanics(path: Path, analyses: Analyses, knees: np.ndarray, kind: str, title: str) -> None:
    """The effective knee against the chain-rule baseline, per band."""
    figure, grid = axes_grid(1, len(BANDS), (4.0 * len(BANDS), 3.9))
    for ax, band in zip(grid[0], BANDS, strict=True):
        if band not in analyses:
            ax.set_axis_off()
            continue
        pixels = analyses[band].samples
        log_knees = np.log10(knees / analyses[band].sigma)
        ok = np.isfinite(pixels.log_q) & np.isfinite(pixels.log_q_chain)
        edges = np.linspace(log_knees[0], log_knees[-1], 49)
        ax.hist2d(pixels.log_q_chain[ok], pixels.log_q[ok], bins=[edges, edges], weights=pixels.weight[ok],
                  cmap="Greys", norm=LogNorm(), rasterized=True)
        ax.plot(edges[[0, -1]], edges[[0, -1]], ls="--", color="#3b6fb6", lw=1, label="network = chain rule")
        low, middle, high = kt.weighted_quantile(pixels.preference[ok], pixels.weight[ok], (0.2, 0.5, 0.8))
        ax.set_title(f"{band}: network − chain rule = {middle:+.2f} dex (20–80 %: {low:+.2f}…{high:+.2f})",
                     fontsize=8)
        ax.set_xlabel("log₁₀ baseline knee / σ (same gradient on every knee)")
        ax.set_ylabel("log₁₀ effective knee / σ")
    legend(grid[0, 0], fontsize=7, loc="upper left")
    figure.suptitle(f"{title} — {kind}: how much of the knee choice the chain rule alone explains "
                    "(gray = prevalence)", fontsize=9)
    save(figure, path)


def draw_analysis(folder: Path, analyses: Analyses, knees: np.ndarray, kind: str, title: str) -> None:
    """Every figure of one kind of field of one model."""
    for band, analysis in analyses.items():
        group_grid(folder / f"groups_{kind}_{band}.png", analysis, band, kind, title, "raw")
        group_grid(folder / f"groups_learned_{kind}_{band}.png", analysis, band, kind, title, "learned")
        type_figure(folder / f"types_{kind}_{band}.png", analysis, band, kind, knees, title)
    knee_map(folder / f"knee_map_{kind}.png", analyses, knees, kind, title)
    group_features(folder / f"group_features_{kind}.png", analyses, kind, title, "raw")
    group_features(folder / f"group_features_learned_{kind}.png", analyses, kind, title, "learned")
    mechanics(folder / f"mechanics_{kind}.png", analyses, knees, kind, title)
    look_around(folder / f"look_around_{kind}.png", analyses, kind, title)
    types_by_brightness(folder / f"types_by_brightness_{kind}.png", analyses, kind, title)
