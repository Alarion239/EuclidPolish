"""Overview figure of the COSMOS2025 population prior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

_SELECTION_COLORS = {
    "population": "#1f77b4",
    "clean": "#008f5d",
    "isolated": "#e07a1f",
    "generator_ready": "#8b45a6",
}
_MAGNITUDE_SLICES = (
    (20.0, 23.0, "#263b80"),
    (23.0, 25.0, "#008f5d"),
    (25.0, 27.0, "#e07a1f"),
    (27.0, 29.0, "#a13d63"),
)
_MORPHOLOGY_COLORS = {"sph": "#4c6fc1", "disk": "#008f5d", "irr": "#e07a1f", "bd": "#8b45a6"}
#: More points than this only make the mass-redshift panel slower.
_MAX_HEXBIN_POINTS = 120_000


def save_cosmos_population_figure(
    path: Path, galaxies: dict[str, np.ndarray], selections: dict[str, np.ndarray],
    count_rows: list[dict[str, float | int]],
) -> None:
    """Draw counts, redshifts, masses, sizes, bulge fractions and morphologies as a PNG file.

    Parameters
    ----------
    path : Path
    galaxies, selections : dict
        Columns and masks of a :class:`CosmosPopulation`.
    count_rows : list of dict
        The result of :func:`number_counts`.
    """
    figure = Figure(figsize=(15.5, 9.2))
    axes = figure.subplots(2, 3)
    clean, ready = selections["clean"], selections["generator_ready"]
    _draw_counts(axes[0, 0], count_rows)
    _draw_by_magnitude(
        axes[0, 1], galaxies["z_phot"], galaxies["mag_hst_f814w"], np.linspace(0.0, 8.0, 65))
    axes[0, 1].set(xlabel="photometric redshift", ylabel="normalized density",
                   title="Redshift by VIS-proxy magnitude")
    axes[0, 1].legend(fontsize=8)
    _draw_mass_by_redshift(figure, axes[0, 2], galaxies["z_phot"][clean], galaxies["logmass_lephare"][clean])
    _draw_by_magnitude(
        axes[1, 0], galaxies["re_combined_arcsec"][ready], galaxies["mag_hst_f814w"][ready],
        np.geomspace(0.015, 3.0, 55))
    axes[1, 0].set(xscale="log", xlabel=r"combined circularized $R_e$ [arcsec]",
                   ylabel="normalized density", title="Renderer-ready angular sizes")
    axes[1, 0].legend(fontsize=8)
    _draw_bulge_fractions(axes[1, 1], galaxies["bulge_to_total_hst_f814w"][ready])
    _draw_morphologies(axes[1, 2], {
        name: galaxies[f"morph_{name}_f150w"][clean] for name in _MORPHOLOGY_COLORS})
    for ax in axes.flat:
        ax.grid(alpha=0.18)
    figure.suptitle("COSMOS2025 population prior · raw catalog, no completeness correction", fontsize=14)
    figure.tight_layout()
    figure.savefig(path, format="png", dpi=150)


def _draw_counts(ax: Axes, rows: list[dict[str, float | int]]) -> None:
    centers = np.asarray([row["mag_center"] for row in rows], float)
    for name, color in _SELECTION_COLORS.items():
        density = np.asarray([row[f"{name}_density_per_mag_arcmin2"] for row in rows], float)
        ax.plot(centers, density, label=name.replace("_", " "), color=color)
    ax.set(yscale="log", xlabel="HST F814W total model magnitude [AB]",
           ylabel=r"$dN/(dm\,dA)$ [arcmin$^{-2}$ mag$^{-1}$]", title="Raw COSMOS2025 differential counts")
    ax.legend(fontsize=8)


def _draw_by_magnitude(ax: Axes, values: np.ndarray, magnitude: np.ndarray, bins: np.ndarray) -> None:
    """One normalized histogram per magnitude slice that has a galaxy."""
    for bright, faint, color in _MAGNITUDE_SLICES:
        sliced = values[(magnitude >= bright) & (magnitude < faint) & np.isfinite(values)]
        if sliced.size:
            ax.hist(sliced, bins=bins.tolist(), histtype="step", density=True, linewidth=1.5, color=color,
                    label=f"{bright:g}–{faint:g}")


def _draw_mass_by_redshift(
    figure: Figure, ax: Axes, redshift: np.ndarray, log_mass: np.ndarray,
) -> None:
    shown = np.flatnonzero(np.isfinite(log_mass) & np.isfinite(redshift))
    if shown.size > _MAX_HEXBIN_POINTS:
        shown = np.random.default_rng(73032).choice(shown, _MAX_HEXBIN_POINTS, replace=False)
    image = ax.hexbin(redshift[shown], log_mass[shown], gridsize=80, bins="log", mincnt=1, cmap="viridis")
    figure.colorbar(image, ax=ax, label="log10 rows")
    ax.set(xlim=(0.0, 8.0), ylim=(5.0, 12.5), xlabel="photometric redshift",
           ylabel=r"LePHARE $\log_{10}(M_\star/M_\odot)$", title="Joint mass–redshift prior")


def _draw_bulge_fractions(ax: Axes, fraction: np.ndarray) -> None:
    ax.hist(fraction[np.isfinite(fraction)], bins=np.linspace(0.0, 1.0, 51).tolist(), color="#8b45a6",
            alpha=0.8)
    ax.set(xlabel="VIS-proxy bulge / total flux", ylabel="galaxies", title="B+D light fractions")


def _draw_morphologies(ax: Axes, probabilities: dict[str, np.ndarray]) -> None:
    """Median probability of every class; a class without a value is drawn as zero."""
    finite = {name: values[np.isfinite(values)] for name, values in probabilities.items()}
    medians = [float(np.median(values)) if values.size else 0.0 for values in finite.values()]
    ax.bar(list(finite), medians, color=[_MORPHOLOGY_COLORS[name] for name in finite])
    ax.set(ylim=(0.0, max(1.0, max(medians) * 1.1)), ylabel="median ML probability",
           title="F150W morphology probabilities")
