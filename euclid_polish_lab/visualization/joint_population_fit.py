"""Figures of the joint COSMOS and Euclid fit: marginals, joint planes, parameters and held-out cones."""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

_INK = "#242424"
_COSMOS = "#008c68"
_EUCLID = "#1267d6"
_EUCLID_MODEL = "#cf3d2e"
_DRAW = "#7a3db8"


@dataclass(frozen=True)
class BrightnessCurve:
    """The measured 2FWHM counts of the survey and the straight law fitted to them."""

    magnitude: np.ndarray
    density: np.ndarray
    law_magnitude: np.ndarray
    law_density: np.ndarray
    fitted: tuple[float, float]
    extrapolated: tuple[float, float]

    @classmethod
    def from_artifacts(cls, counts: dict[str, Any], fit: dict[str, Any]) -> BrightnessCurve:
        """Take the 2FWHM aperture from the saved counts and from the saved fit."""
        bins, curve = counts["apertures"]["f2"]["bins"], fit["apertures"]["f2"]
        bright, faint = curve["extrapolated_faint_interval"]
        return cls(
            magnitude=np.asarray([0.5 * (float(row["mag_lo"]) + float(row["mag_hi"])) for row in bins]),
            density=np.asarray([float(row["density_arcmin2_mag"]) for row in bins]),
            law_magnitude=np.asarray(curve["x"], dtype=np.float64),
            law_density=np.asarray(curve["density"], dtype=np.float64),
            fitted=(float(curve["law"]["fit_bright"]), float(curve["law"]["fit_faint"])),
            extrapolated=(float(bright), float(faint)),
        )

    def draw(self, ax: Axes) -> None:
        ax.scatter(self.magnitude, self.density, s=20, facecolors="none", edgecolors=_EUCLID,
                   linewidths=1.2, label="Q1 MER + PHZ 2FWHM counts")
        ax.plot(self.law_magnitude, self.law_density, color=_DRAW, linewidth=2.7,
                label="Q1-normalized straight law")
        ax.axvspan(*self.fitted, color=_EUCLID, alpha=0.07)
        ax.axvspan(*self.extrapolated, color=_DRAW, alpha=0.08)
        ax.set(
            yscale="log", xlim=(14, 29),
            xlabel="VIS 2FWHM aperture magnitude [AB]",
            ylabel="objects / arcmin² / mag",
            title="Independent goal brightness",
        )
        ax.legend(frameon=False, fontsize=8)


def _known(values: list[float | None]) -> np.ndarray:
    """The values of a curve, with a gap where one is missing."""
    return np.asarray([np.nan if value is None else value for value in values])


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path, dpi=180)


def save_overview(path: Path, diagnostics: dict[str, Any], brightness: BrightnessCurve) -> None:
    """Six panels: counts, redshifts, sizes, size by magnitude, surface brightness and completeness."""
    figure = Figure(figsize=(12.0, 13.2), constrained_layout=True)
    axes = figure.subplots(3, 2)
    brightness.draw(axes[0, 0])
    _draw_redshifts(axes[0, 1], diagnostics["redshift"])
    _draw_angular_radii(axes[1, 0], diagnostics["angular_radius"])
    median = diagnostics["median_radius_by_magnitude"]
    _draw_four_curves(axes[1, 1], median, marker_size=4, line_width=2.2, labels=(
        "COSMOS observed", "COSMOS model", "Euclid observed proxy", "Euclid response model"))
    axes[1, 1].set(yscale="log", xlabel="survey AB magnitude", ylabel="median radius / arcsec",
                   title="Magnitude-conditioned angular size")
    _draw_four_curves(
        axes[2, 0], diagnostics["surface_brightness"], marker_size=3.2, line_width=2.1, labels=(
            "COSMOS observed shape", "COSMOS latent model", "Euclid observed", "Euclid response model"))
    axes[2, 0].set(yscale="log", xlabel="mean surface brightness / mag arcsec⁻²",
                   ylabel="density (survey-specific units)", title="Derived surface brightness")
    _draw_completeness(axes[2, 1], diagnostics["completeness"])
    for ax in axes.ravel()[1:]:
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=0.18)
    figure.suptitle("Independent Q1 2FWHM brightness; staged Schechter × lognormal geometry", fontsize=15)
    _save(figure, path)


def _draw_redshifts(ax: Axes, redshift: dict[str, Any]) -> None:
    ax.plot(redshift["x"], redshift["observed"], "o", ms=3.5, color=_INK, label="COSMOS observed")
    ax.plot(redshift["x"], redshift["model"], color=_COSMOS, lw=2.2, label="shared model")
    ax.set(yscale="log", xlabel="photometric redshift", ylabel=redshift["unit"],
           title="Redshift distribution (COSMOS constraint)")


def _draw_angular_radii(ax: Axes, radius: dict[str, Any]) -> None:
    for survey, color in (("cosmos", _COSMOS), ("euclid", _EUCLID_MODEL)):
        curve = radius[survey]
        ax.plot(curve["x"], _known(curve["observed"]), "o", ms=3.5, color=color, alpha=0.7,
                label=f"{survey.title()} observed")
        ax.plot(curve["x"], _known(curve["model"]), color=color, lw=2.2, label=f"{survey.title()} model")
    censored = radius["euclid"]["censored"]
    limit = math.log10(censored["upper_radius_arcsec"])
    ax.scatter([limit], [censored["observed_density"]], marker="<", s=65, color=_DRAW,
               label="Euclid radius-censored mass")
    ax.scatter([limit], [censored["model_density"]], marker="x", s=48, color=_EUCLID_MODEL,
               label="model censored mass")
    ax.set(yscale="log", xlabel="log10 angular radius / arcsec",
           ylabel="density (survey-specific units)", title="Angular-size distributions")


def _draw_four_curves(
    ax: Axes, curves: dict[str, Any], *, marker_size: float, line_width: float,
    labels: tuple[str, str, str, str],
) -> None:
    """Both surveys as points, and the model of each as a line."""
    for name, color, label in zip(
        ("cosmos_observed", "cosmos_model", "euclid_observed", "euclid_model"),
        (_INK, _COSMOS, _EUCLID, _EUCLID_MODEL), labels, strict=True,
    ):
        values = _known(curves[name])
        if name.endswith("observed"):
            ax.plot(curves["x"], values, "o", ms=marker_size, color=color, label=label)
        else:
            ax.plot(curves["x"], values, "-", lw=line_width, color=color, label=label)


def _draw_completeness(ax: Axes, completeness: dict[str, Any]) -> None:
    for (radius, values), color in zip(
        completeness["by_radius_arcsec"].items(), (_EUCLID, _COSMOS, _EUCLID_MODEL), strict=True,
    ):
        ax.plot(completeness["magnitude"], values, lw=2.2, color=color,
                label=f"observed radius {radius} arcsec")
    ax.axhline(0.5, color="#777777", ls="--", lw=1)
    ax.set(xlabel="Euclid VIS magnitude", ylabel="detection probability",
           ylim=(-0.03, 1.03), title="Fitted Euclid completeness surface")


def save_core_marginals(path: Path, diagnostics: dict[str, Any], brightness: BrightnessCurve) -> None:
    """Redshift, brightness and size of the population before Euclid observes it."""
    figure = Figure(figsize=(16.5, 5.0), constrained_layout=True)
    redshift_ax, brightness_ax, radius_ax = figure.subplots(1, 3)
    drawn = diagnostics["tng_draw"]["full"]
    _draw_intrinsic_redshifts(redshift_ax, diagnostics["redshift"], drawn["redshift"])
    brightness.draw(brightness_ax)
    _draw_intrinsic_radii(radius_ax, diagnostics["angular_radius"], drawn["angular_radius"])
    for ax in (redshift_ax, brightness_ax, radius_ax):
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8.5)
    figure.suptitle("Independent Q1 brightness and staged geometry before Euclid observation", fontsize=15)
    _save(figure, path)


def _draw_intrinsic_redshifts(ax: Axes, redshift: dict[str, Any], drawn: dict[str, Any]) -> None:
    ax.scatter(redshift["x"], redshift["observed"], s=22, facecolors="none", edgecolors=_COSMOS,
               linewidths=1.4, label="COSMOS observed")
    ax.plot(redshift["x"], redshift["model"], color=_COSMOS, linewidth=2.2, label="shared intrinsic fit")
    ax.plot(drawn["x"], drawn["density"], color=_DRAW, linewidth=3.0,
            label="brightness-marginalized staged geometry")
    ax.text(0.98, 0.96, "No redshift column in cached Euclid MER", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="0.35")
    ax.set(xlabel="photometric redshift", ylabel="objects / arcmin² / dz", title="Redshift density")
    ax.set_yscale("log")


def _draw_intrinsic_radii(ax: Axes, radius: dict[str, Any], drawn: dict[str, Any]) -> None:
    for survey, color, label in (
        ("cosmos", _COSMOS, "COSMOS measured Re"), ("euclid", _EUCLID, "Euclid MER proxy"),
    ):
        curve = radius[survey]
        angular_radius = np.power(10.0, np.asarray(curve["x"]))
        ax.scatter(angular_radius, _known(curve["observed"]), s=22, facecolors="none",
                   edgecolors=color, linewidths=1.4, label=f"{label} observed")
        ax.plot(angular_radius, _known(curve["model"]), color=color, linewidth=2.2,
                label=f"fit through {survey.upper()} response")
    censored = radius["euclid"]["censored"]
    limit = censored["upper_radius_arcsec"]
    ax.scatter([limit], [censored["observed_density"]], marker="<", s=75, color=_DRAW,
               label=f"Euclid censored below {limit:.2f}″")
    ax.scatter([limit], [censored["model_density"]], marker="x", s=55, color=_EUCLID_MODEL,
               label="model censored mass")
    ax.axvline(limit, color="0.45", linestyle="--", linewidth=1.1)
    ax.set(xlabel="angular radius / arcsec", ylabel="objects / arcmin² / dex",
           title="Angular-radius density")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.plot(np.power(10.0, np.asarray(drawn["x"])), drawn["density"], color=_DRAW, linewidth=3.0,
            label="brightness-marginalized staged geometry")


def save_joint_planes(path: Path, planes: dict[str, Any]) -> None:
    """The redshift-magnitude plane of COSMOS and the magnitude-size plane of Euclid, beside the model."""
    redshift_plane = ("cosmos_magnitude_edges", "cosmos_z_edges", "HST F814W magnitude", "redshift")
    size_plane = (
        "euclid_log_radius_edges", "euclid_magnitude_edges", "log10 size proxy / arcsec", "VIS magnitude")
    panels = (
        ("cosmos_observed", "COSMOS observed", redshift_plane),
        ("cosmos_model", "Shared model in COSMOS", redshift_plane),
        ("euclid_observed", "Euclid observed", size_plane),
        ("euclid_model", "Shared model through Euclid response", size_plane),
    )
    values = np.concatenate([np.asarray(planes[name]).ravel() for name, _title, _plane in panels])
    positive = values[np.isfinite(values) & (values > 0.0)]
    norm = LogNorm(vmin=max(float(np.percentile(positive, 2)), 1e-5),
                   vmax=float(np.percentile(positive, 99.7)))
    figure = Figure(figsize=(12, 9), constrained_layout=True)
    axes = figure.subplots(2, 2)
    images = []
    for ax, (name, title, (x_edges, y_edges, xlabel, ylabel)) in zip(axes.ravel(), panels, strict=True):
        images.append(ax.pcolormesh(
            np.asarray(planes[x_edges]), np.asarray(planes[y_edges]), np.asarray(planes[name]),
            shading="auto", norm=norm, cmap="magma"))
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    figure.colorbar(images[-1], ax=axes.ravel().tolist(), label="objects / arcmin² / cell")
    _save(figure, path)


def save_parameter_table(path: Path, rows: list[dict[str, Any]], quality: dict[str, Any]) -> None:
    """The fitted values with their errors, the deviances and the warnings, as text."""
    figure = Figure(figsize=(12.5, 11.0), constrained_layout=True)
    ax = figure.subplots()
    ax.axis("off")
    ax.text(0.02, 0.98, "\n".join(_parameter_lines(rows) + _quality_lines(quality)), va="top", ha="left",
            family="monospace", fontsize=10.2, linespacing=1.28)
    _save(figure, path)


def _parameter_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["FITTED JOINT POPULATION PARAMETERS", ""]
    group = None
    for row in rows:
        if row["group"] != group:
            group = row["group"]
            lines.extend((group.upper(), "─" * len(group)))
        error = row["standard_error"]
        uncertainty = f" ± {error:.4g}" if error is not None else ""
        unit = f"  {row['unit']}" if row["unit"] else ""
        lines.append(f"{row['label']:<34} {row['value']:>11.5g}{uncertainty}{unit}")
        if row["key"] in {"log_phi_star", "m_star_0", "alpha", "size_scatter_dex"}:
            lines.append("")
    return lines


def _quality_lines(quality: dict[str, Any]) -> list[str]:
    lines = [
        "",
        "FIT QUALITY",
        "───────────",
        f"COSMOS reduced Poisson deviance: {quality['cosmos_reduced_poisson_deviance']:.3f}",
        "COSMOS reduced overdispersed deviance: "
        f"{quality['cosmos_reduced_negative_binomial_deviance']:.3f}",
        "Euclid resolved-plus-censored reduced Cash deviance: "
        f"{quality['euclid_reduced_poisson_deviance']:.3f}",
    ]
    for warning in quality["warnings"]:
        lines.extend(textwrap.wrap(f"warning: {warning}", width=105, subsequent_indent="         "))
    return lines


def save_cross_validation(path: Path, folds: list[dict[str, Any]]) -> None:
    """Deviance and density of every group of held-out cones."""
    group = np.arange(1, len(folds) + 1)
    figure = Figure(figsize=(10.5, 4.2), constrained_layout=True)
    axes = figure.subplots(1, 2)
    axes[0].bar(group, [fold["reduced_poisson_deviance"] for fold in folds], color=_EUCLID)
    axes[0].axhline(1.0, color="0.4", linestyle="--", linewidth=1.2)
    axes[0].set(xlabel="held-out cone group", ylabel="reduced Poisson deviance",
                title="Unseen Euclid magnitude-size plane")
    axes[1].bar(group, [
        fold["predicted_density_arcmin2"] / fold["observed_weighted_density_arcmin2"] for fold in folds
    ], color=_COSMOS)
    axes[1].axhline(1.0, color="0.4", linestyle="--", linewidth=1.2)
    axes[1].set(xlabel="held-out cone group", ylabel="predicted / observed density",
                title="Held-out surface-density normalization")
    for ax in axes:
        ax.set_xticks(group)
        ax.grid(alpha=0.2, axis="y")
    figure.suptitle("Four-fold Euclid cone validation", fontsize=15)
    _save(figure, path)
