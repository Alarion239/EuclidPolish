"""The angular power spectrum of the SR cubes against the truth of the synthetic records.

Each field of the local records is compared with the SR cube that the production model made of it
(``data/vis/sky_sr/sr_<subset>_<idx>.npy``, see :mod:`euclid_polish.eval.record_sr`). The truth is the
``hr`` record, the sky with its stars, blurred to ``Config.TARGET_PSF_FWHM_ARCSEC``. The result is the
transfer function T(k) and the cross-correlation r(k) of :mod:`euclid_polish.eval.angular_power` per
band, as the median over the fields with the 16th and 84th percentiles.

r(k) says up to which scale the model resolves real structure. The interesting range is between the
sampling limit of the LR grid (5 cycles per arcsec) and that of the SR grid (10 cycles per arcsec).
The records have fields of about 510 x 510 pixels, so the k bins hold many modes.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

from euclid_polish.config import Config
from euclid_polish.eval.angular_power import MedianSpectrum, log_k_edges, tukey_window_2d
from euclid_polish.eval.record_sr import sr_count, sr_path
from euclid_polish.eval.subsets import eval_subset
from euclid_polish.image.records import records_fingerprint
from euclid_polish.image.tfio import read_images, tfrecord_path
from euclid_polish.io import atomic
from euclid_polish.training.target_blur import blur_target_array

#: Line color per band, from blue to red.
BAND_COLORS: dict[str, str] = {
    "VIS": "#3b6fb0", "Y_E": "#5aae61", "J_E": "#e08214", "H_E": "#d6604d",
}

#: Sampling limit of the LR grid in cycles per arcsec; structure beyond it is super-resolution.
LR_NYQUIST_CYC_ARCSEC = 1.0 / (2.0 * Config.VIS_PIXEL_SCALE_ARCSEC)

#: The record kind that the SR is scored against: the sky with its stars.
SPECTRUM_TARGET_KIND = "hr"

#: The spaces that are compared: electrons, and ``asinh(electrons / Config.STRETCH_SCALE_E)``.
SPACES = ("linear", "asinh")

#: Lowest k and number of k bins; the fields are 25 arcsec wide.
_K_MIN, _K_BINS = 0.06, 28


def spectrum_target_name(subset: str) -> str:
    """The name of the record that the SR of ``subset`` is scored against."""
    return f"{SPECTRUM_TARGET_KIND}_{subset}"


def _finite_list(values) -> list[float | None]:
    """A curve for JSON: NaN and infinity become None."""
    return [float(v) if np.isfinite(v) else None for v in np.asarray(values, dtype=np.float64)]


def _field_pairs(subset: str, target_path: str) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The blurred truth and the SR cube ``(H, W, bands)`` of every field that has both.

    A cube that cannot be read, or that has another size than its truth, is left out.
    """
    for i, record in enumerate(read_images(target_path, num_images=sr_count(subset))):
        try:
            sr = np.load(sr_path(subset, i))
        except (OSError, ValueError):
            continue
        hr = blur_target_array(record.data, Config.TARGET_PSF_FWHM_ARCSEC,
                               pixel_scale_arcsec=record.pixel_scale_arcsec)
        hr, sr = (cube if cube.ndim == 3 else cube[..., None] for cube in (hr, sr))
        if hr.shape[:2] == sr.shape[:2]:
            yield hr, sr


def _in_space(plane: np.ndarray, space: str) -> np.ndarray:
    return np.arcsinh(plane / float(Config.STRETCH_SCALE_E)) if space == "asinh" else plane


def _band_entry(name: str, spectra: dict[str, MedianSpectrum]) -> dict[str, Any]:
    """The curves of one band in every space, ready for JSON, against the angular scale 1/(2k)."""
    entry: dict[str, Any] = {"psf_fwhm": float(Config.get_band(name).psf_fwhm_arcsec)}
    for space, spectrum in spectra.items():
        curves = spectrum.curves()
        entry[space] = {
            "theta": _finite_list(0.5 / curves["k"]), "T": _finite_list(curves["T"]),
            "T_lo": _finite_list(curves["T_lo"]), "T_hi": _finite_list(curves["T_hi"]),
            "r": _finite_list(curves["r"]), "r_lo": _finite_list(curves["r_lo"]),
            "r_hi": _finite_list(curves["r_hi"]), "count": _finite_list(curves["count"]),
        }
    return entry


def power_spectrum_summary_data(subset: str | None = None, *, records_dir: str) -> dict[str, Any] | None:
    """Measure T and r of the SR of the local records per band, as JSON-ready curves.

    Parameters
    ----------
    subset : str, optional
        Split of the records. Default: the test split, or the validation split without it.
    records_dir : str
        Folder of the records.

    Returns
    -------
    dict or None
        ``bands[name][space]`` holds ``theta`` (arcsec), ``T``, ``r``, their spread (``_lo``, ``_hi``)
        and the fields per bin. ``target`` names the truth record and its fingerprint, so that a saved
        measurement can tell that its record changed. None without records or without SR cubes.
    """
    if subset is None:
        subset = eval_subset(records_dir)
    target_path = tfrecord_path(records_dir, spectrum_target_name(subset))
    if not os.path.exists(target_path) or sr_count(subset) == 0:
        return None
    try:
        fingerprint = records_fingerprint(target_path)
    except OSError:
        return None

    band_names = list(Config.LR_INPUT_BAND_NAMES)
    pixel_scale = float(Config.DEFAULT_PIXEL_SCALE)
    k_edges = log_k_edges(pixel_scale, kmin=_K_MIN, nbins=_K_BINS)
    spectra = {name: {space: MedianSpectrum(k_edges) for space in SPACES} for name in band_names}
    n_fields = field_n = 0
    for hr, sr in _field_pairs(subset, target_path):
        n_fields, field_n = n_fields + 1, hr.shape[0]
        window = tukey_window_2d(field_n)
        for band, name in enumerate(band_names[:min(hr.shape[-1], sr.shape[-1])]):
            truth, prediction = hr[..., band].astype(np.float64), sr[..., band].astype(np.float64)
            for space, spectrum in spectra[name].items():
                spectrum.add(_in_space(truth, space), _in_space(prediction, space), pixel_scale, window)
    if n_fields == 0:
        return None

    return {
        "subset": subset,
        "n_fields": n_fields,
        "field_n": field_n,
        "pixel_scale": pixel_scale,
        "lr_scale": 0.5 / LR_NYQUIST_CYC_ARCSEC,
        "theta_max": float(0.5 / k_edges[0]),
        "band_names": band_names,
        "bands": {name: _band_entry(name, spectra[name]) for name in band_names},
        "target": {"kind": SPECTRUM_TARGET_KIND, "records": os.path.basename(target_path),
                   "fingerprint": fingerprint},
    }


def _curve(values: list[float | None]) -> np.ndarray:
    return np.asarray([np.nan if v is None else v for v in values], dtype=float)


def _draw_panel(ax: Axes, data: dict[str, Any], space: str, key: str) -> None:
    """One curve per band of ``key`` ("T" or "r") with its spread, against the angular scale."""
    for name in data["band_names"]:
        curves = data["bands"][name][space]
        theta, color = _curve(curves["theta"]), BAND_COLORS.get(name, "#444")
        ax.fill_between(theta, _curve(curves[key + "_lo"]), _curve(curves[key + "_hi"]),
                        color=color, alpha=0.12, lw=0)
        ax.plot(theta, _curve(curves[key]), "-o", ms=3.0, lw=1.7, color=color, label=name)
    ax.axhline(1.0, ls=":", color="#888", lw=1.0)
    ax.axvline(float(data["lr_scale"]), ls="--", color="#333", lw=1.3)
    for name in data["band_names"]:
        ax.axvline(float(data["bands"][name]["psf_fwhm"]), ls=(0, (5, 2)), lw=1.5,
                   alpha=0.55, color=BAND_COLORS.get(name, "#444"))
    ax.set_xscale("log")
    ax.set_xlim(float(data["pixel_scale"]), float(data["theta_max"]))
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("angular scale  θ = 1/2k  [arcsec]   (0.05″ = HR pixel)")
    ax.set_ylabel(f"{key}  [{space}]")
    ax.grid(alpha=0.2)


def render_power_spectrum_figure(out_png: str, data: dict[str, Any]) -> str:
    """Draw :func:`power_spectrum_summary_data` to ``out_png``: one row per space, T and r side by side."""
    figure = Figure(figsize=(13.0, 9.5))
    axes = figure.subplots(len(SPACES), 2)
    for row, space in zip(axes, SPACES, strict=True):
        _draw_panel(row[0], data, space, "T")
        row[0].set_ylim(0.0, 1.45)
        row[0].set_title(f"{space} — transfer function  T = √(P_SR/P_HR)")
        _draw_panel(row[1], data, space, "r")
        row[1].set_ylim(0.0, 1.05)
        row[1].set_title(f"{space} — cross-correlation  r = P_HR×SR/√(P_HR·P_SR)")
    axes[-1, -1].legend(fontsize=8, loc="lower right", ncol=2)
    size = data["field_n"]
    figure.suptitle(
        f"Angular power spectrum — HR vs SR (synthetic {data.get('subset', 'eval')} records, "
        f"per-field median ± 16–84%)\n{data['n_fields']} fields · "
        f"{size}×{size} @ 0.05″ · finer (smaller θ) → left · "
        "dashed coloured = per-band PSF FWHM · dashed black = LR sampling (0.1″)",
        fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    figure.savefig(out_png, dpi=150, bbox_inches="tight")
    return out_png


def render_power_spectrum_summary(out_png: str, subset: str | None = None, *, records_dir: str,
                                  out_json: str | None = None) -> str | None:
    """Measure the power spectrum of the SR of the local records and draw it.

    Parameters
    ----------
    out_png : str
        The figure.
    subset, records_dir
        As in :func:`power_spectrum_summary_data`.
    out_json : str, optional
        File for the curves, which the console plots.

    Returns
    -------
    str or None
        ``out_png``, or None without records or without SR cubes.
    """
    data = power_spectrum_summary_data(subset, records_dir=records_dir)
    if data is None:
        return None
    if out_json:
        atomic.write_json(out_json, data)
    return render_power_spectrum_figure(out_png, data)
