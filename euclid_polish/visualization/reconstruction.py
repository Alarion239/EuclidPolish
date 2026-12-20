"""Figures of a reconstruction: LR input, SR and, if it is known, the truth.

:func:`plot_reconstruction` draws arrays. :func:`plot_imageset` takes the images of an
:class:`~euclid_polish.image.ImageSet` by their role.
"""
from __future__ import annotations

from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from euclid_polish.config import Config
from euclid_polish.image import Image, ImageSet, Role
from euclid_polish.visualization.base import BaseVisualizer


def _image_stats(data: np.ndarray) -> dict:
    """Per-image statistics. Values are raw numerics — the stats panel
    auto-formats them consistently (``.4e`` for floats)."""
    finite = data[np.isfinite(data)]
    p1, p10, p50, p90, p99, p999 = np.percentile(finite, [1, 10, 50, 90, 99, 99.9])
    return {
        "Shape":           f"{data.shape[0]} × {data.shape[1]}",
        "Dtype":           str(data.dtype),
        "min":             float(finite.min()),
        "p1":              float(p1),
        "p10":             float(p10),
        "median":          float(p50),
        "p90":             float(p90),
        "p99":             float(p99),
        "p99.9":           float(p999),
        "max":             float(finite.max()),
        "mean":            float(np.mean(finite)),
        "std":             float(np.std(finite)),
        "% < 0":           f"{(data < 0).mean() * 100:>9.2f} %",
        "Total flux":      float(np.sum(finite)),
        "# bright (>p99)": int((finite > p99).sum()),
    }


def _residual_asinh_stats(residual_stretched: np.ndarray) -> dict:
    """Stats describing the residual structure in asinh space."""
    finite = residual_stretched[np.isfinite(residual_stretched)]
    p1, p50, p99 = np.percentile(finite, [1, 50, 99])
    abs_err = np.abs(finite)
    return {
        "mean (bias)":           float(np.mean(finite)),
        "median":                float(p50),
        "std (noise level)":     float(np.std(finite)),
        "p1":                    float(p1),
        "p99":                   float(p99),
        "median |Δ|":            float(np.median(abs_err)),
        "mean |Δ| (MAE)":        float(np.mean(abs_err)),
        "max |Δ|":               float(abs_err.max()),
        "# pixels |Δ|>3σ":       int((abs_err > 3 * np.std(finite)).sum()),
        "RMSE":                  float(np.sqrt(np.mean(finite ** 2))),
        "Median e⁻ equiv":       float(np.sinh(p50) * Config.STRETCH_SCALE_E),
    }


def _noise_floor_vis_e() -> float:
    """Expected per-VIS-pixel noise std (e⁻) from the analytical noise model.

    Used as the denominator floor in relative-error panels — keeps the plot
    finite where signal → 0.
    """
    t_total = Config.EXPOSURE_TIME_S * Config.N_EXPOSURES
    pixel_area = Config.VIS_PIXEL_SCALE_ARCSEC ** 2
    sky_e   = Config.SKY_E_PER_S_PER_ARCSEC2 * pixel_area * t_total
    dark_e  = Config.DARK_E_PER_S_PER_PIX * t_total
    read_var = Config.READ_NOISE_E ** 2 * Config.N_EXPOSURES
    return float(np.sqrt(sky_e + dark_e + read_var))


def _residual_metrics(residual_stretched: np.ndarray, residual_e: np.ndarray) -> dict:
    """PSNR / RMSE / MAE numbers for the reconstruction in both spaces.

    Peaks come from ``Config.PSNR_PEAK_*`` (mag-17 star).
    """
    eps = 1e-7
    rmse_str = float(np.sqrt(np.mean(residual_stretched ** 2)) + eps)
    rmse_raw = float(np.sqrt(np.mean(residual_e ** 2)) + eps)

    peak_str = float(Config.PSNR_PEAK_STRETCHED)
    peak_raw = float(Config.PSNR_PEAK_E)
    psnr_str = 20.0 * np.log10(peak_str / rmse_str)
    psnr_raw = 20.0 * np.log10(peak_raw / rmse_raw)

    return {
        "PSNR str (peak=mag17)":   f"{psnr_str:>9.3f} dB",
        "PSNR raw (peak=mag17)":   f"{psnr_raw:>9.3f} dB",
        "MAE (asinh)":             float(np.mean(np.abs(residual_stretched))),
        "MAE (raw e⁻)":           float(np.mean(np.abs(residual_e))),
        "RMSE (asinh)":            float(rmse_str),
        "RMSE (raw e⁻)":          float(rmse_raw),
        "Worst |Δ| (asinh)":       float(np.max(np.abs(residual_stretched))),
        "Worst |Δ| (raw e⁻)":      float(np.max(np.abs(residual_e))),
        "Best |Δ| (asinh)":        float(np.min(np.abs(residual_stretched))),
    }


def _color_cube(data: np.ndarray | None) -> np.ndarray | None:
    """``data`` if it is a cube with one plane per band, else None."""
    if data is None or data.ndim != 3 or data.shape[-1] != len(Config.LR_INPUT_BAND_NAMES):
        return None
    return data


class _Figure:
    """The panels of a reconstruction figure, with the settings that all of them share.

    The LR image is always the VIS plane in gray: the NISP planes are much noisier and would hide it in a
    color composite.

    Parameters
    ----------
    rows, cols : int
        Size of the grid.
    size : (float, float)
        Size of the figure in inches.
    lr, sr : array
        The LR VIS plane, and the SR as a cube or as a VIS plane.
    vmax : float, optional
        Upper end of the gray scales.
    scale : float
        Knee of the asinh panels in electrons.
    rgb_mode : str
        Color regime, "eye" or "calibrated".
    """

    def __init__(self, rows: int, cols: int, size: tuple[float, float], lr: np.ndarray, sr: np.ndarray, *,
                 vmax: float | None, scale: float, rgb_mode: str) -> None:
        self.panels = BaseVisualizer(rows=rows, cols=cols, figsize=size, vmax=vmax)
        self.lr = lr
        self.sr_cube = _color_cube(sr)
        self.sr_vis = sr if self.sr_cube is None else self.sr_cube[..., 0]
        self.scale = scale
        self.rgb_mode = rgb_mode

    def plane(self, data: np.ndarray, stretch: str, title: str, **options: Any) -> None:
        """One plane on an intensity scale."""
        self.panels.add_scale_panel(data, stretch=stretch, asinh_scale=self.scale,
                                    title_suffix=f"\n{title}", **options)

    def color(self, cube: np.ndarray, stretch: str, title: str, *, legend: bool = False) -> None:
        """One cube as a color composite; ``legend`` adds the temperature strip of the eye regime."""
        self.panels.add_rgb_scale_panel(cube, stretch=stretch, asinh_scale=self.scale,
                                        title_suffix=f"\n{title}", rgb_mode=self.rgb_mode,
                                        temp_legend=legend and self.rgb_mode == "eye")

    def difference(self, data: np.ndarray, stretch: str, title: str, **options: Any) -> None:
        """One plane on a scale that is symmetric around zero."""
        self.panels.add_diverging_panel(data, stretch=stretch, asinh_scale=self.scale,
                                        title_suffix=f"\n{title}", **options)

    def sr(self, stretch: str, *, legend: bool = False) -> None:
        """The SR in color if it has all bands, else in gray."""
        if self.sr_cube is None:
            self.plane(self.sr_vis, stretch, "Reconstruction (SR)", cmap="gray")
        else:
            self.color(self.sr_cube, stretch, "Reconstruction (SR)", legend=legend)

    def statistics(self, data: np.ndarray, title: str, stats: dict) -> None:
        """A table of numbers about ``data``."""
        self.panels.add_statistics_panel(data, {"title": title, "stats": stats, "include_data_stats": False})

    def save(self, path: str, note: str = "") -> None:
        """Title the figure, with the color regime if the SR has colors, and write it."""
        if self.sr_cube is not None:
            note += " — eye color" if self.rgb_mode == "eye" else " — solar color"
        plt.suptitle("Super-Resolution Reconstruction" + note, fontsize=16)
        self.panels.save_figure(path)


def _draw_bands(figure: _Figure, lr_cube: np.ndarray) -> None:
    """One column per LR band and one for the SR; below them the SR planes if there are four."""
    for stretch in ("linear", "asinh"):
        for k, name in enumerate(Config.LR_INPUT_BAND_NAMES):
            figure.plane(lr_cube[..., k], stretch, f"Dirty (LR · {name})", cmap="gray")
        figure.sr(stretch, legend=stretch == "asinh")
    if figure.sr_cube is not None:
        for k, name in enumerate(Config.LR_INPUT_BAND_NAMES):
            figure.plane(figure.sr_cube[..., k], "asinh", f"SR · {name}", cmap="gray")


def _draw_pair(figure: _Figure, predicted_dirty: np.ndarray | None, residual: np.ndarray | None,
               dirty_hi_pct: float | None) -> None:
    """LR and SR side by side, then the forward-modeled SR and its residual if they are given.

    The color bar of the LR panel is an inset, so that LR and SR have the same size on the page.
    """
    for stretch in ("linear", "asinh"):
        figure.plane(figure.lr, stretch, "Dirty (LR, VIS)", cmap="gray", colorbar_inset=True,
                     hi_percentile=dirty_hi_pct)
        figure.sr(stretch, legend=stretch == "asinh")
        if predicted_dirty is not None:
            figure.plane(predicted_dirty, stretch, "VIS PSF ⨂ SR + 2× rebin\n(predicted LR)", cmap="gray")
        if residual is not None:
            label = {"colorbar_label": "LR e⁻"} if stretch == "linear" else {}
            figure.difference(residual, stretch, "Residual = Dirty − Predicted", **label)


def _draw_truth(figure: _Figure, hr: np.ndarray, hr_cube: np.ndarray | None) -> None:
    """LR, SR, HR, the residual and the relative error, with a row of statistics.

    Residuals and statistics compare the VIS planes.
    """
    hr_stretched = np.arcsinh(hr / figure.scale).astype(np.float32)
    sr_stretched = np.arcsinh(figure.sr_vis / figure.scale).astype(np.float32)
    residual = (hr - figure.sr_vis).astype(np.float32)
    residual_stretched = (hr_stretched - sr_stretched).astype(np.float32)
    floor = _noise_floor_vis_e()

    for stretch in ("linear", "asinh"):
        figure.plane(figure.lr, stretch, "Dirty (LR, VIS)", cmap="gray")
        figure.sr(stretch)
        if hr_cube is None:
            figure.plane(hr, stretch, "True Sky (HR)")
        else:
            figure.color(hr_cube, stretch, "True Sky (HR)", legend=stretch == "asinh")
        if stretch == "linear":
            figure.difference(residual, stretch, "Residual = HR − SR (raw e⁻)")
            figure.panels.add_relative_error_panel(residual, hr, floor=floor, title_suffix="\nraw e⁻")
        else:
            figure.difference(residual, stretch, "Residual = HR − SR")
            figure.panels.add_relative_error_panel(
                residual_stretched, hr_stretched, floor=float(np.arcsinh(floor / figure.scale)),
                title_suffix="\nasinh space")

    figure.statistics(figure.lr, "LR (dirty input):", _image_stats(figure.lr))
    figure.statistics(figure.sr_vis, "SR (model output, VIS):", _image_stats(figure.sr_vis))
    figure.statistics(hr, "HR (ground truth):", _image_stats(hr))
    figure.statistics(residual_stretched, "Residual (asinh space):",
                      _residual_asinh_stats(residual_stretched))
    figure.statistics(residual, "PSNR / error metrics:", _residual_metrics(residual_stretched, residual))


def plot_reconstruction(
    lr_data: np.ndarray,
    sr_data: np.ndarray,
    hr_data: np.ndarray | None = None,
    output_path: str = "reconstruction.png",
    vmax: float | None = None,
    lr_cube: np.ndarray | None = None,
    hr_cube: np.ndarray | None = None,
    asinh_scale: float | None = None,
    show_all_bands: bool = False,
    predicted_dirty: np.ndarray | None = None,
    residual: np.ndarray | None = None,
    rgb_mode: str = "eye",
    dirty_hi_pct: float | None = None,
) -> None:
    """Draw the LR input, the SR and, if it is known, the truth.

    Every image has a linear and an asinh panel. With ``hr_data`` the figure also shows the residual, the
    relative error and statistics. Without it, the figure shows LR and SR, or every band of the LR with
    ``show_all_bands``.

    Parameters
    ----------
    lr_data : array
        VIS plane of the LR image in electrons, as all images here.
    sr_data : array
        SR cube with all bands, or its VIS plane.
    hr_data : array, optional
        VIS plane of the truth.
    output_path : str
        The figure file.
    vmax : float, optional
        Upper end of the gray scales.
    lr_cube : array, optional
        LR cube with all bands, for ``show_all_bands``.
    hr_cube : array, optional
        Truth with all bands, for color panels.
    asinh_scale : float, optional
        Knee of the asinh panels. Default: ``Config.STRETCH_SCALE_E``.
    show_all_bands : bool
        Show every LR band.
    predicted_dirty, residual : array, optional
        The SR seen through the PSF of the instrument, and the LR image minus it. Both are shown only
        without ``hr_data``.
    rgb_mode : {"eye", "calibrated"}
        Colors of cubes with all bands. "eye" maps the color temperature of each pixel to its hue
        (:func:`euclid_polish.visualization.color.eye_rgb`), so two images can be compared. "calibrated"
        is balanced on the Sun and adapts to each image.
    dirty_hi_pct : float, optional
        Percentile of the LR image that is drawn white. A higher one shows the structure of a bright source.
    """
    if rgb_mode not in ("eye", "calibrated"):
        raise ValueError(f"rgb_mode must be 'eye' or 'calibrated'; got {rgb_mode!r}")
    scale = float(asinh_scale) if asinh_scale and asinh_scale > 0 else float(Config.STRETCH_SCALE_E)
    sr = np.asarray(sr_data)
    figure = partial(_Figure, lr=lr_data, sr=sr, vmax=vmax, scale=scale, rgb_mode=rgb_mode)

    lr_bands = _color_cube(lr_cube) if show_all_bands else None
    if hr_data is not None:
        truth_figure = figure(3, 5, (45, 24))
        _draw_truth(truth_figure, hr_data, _color_cube(hr_cube))
        truth_figure.save(output_path)
    elif lr_bands is not None:
        rows, cols = 2 if _color_cube(sr) is None else 3, len(Config.LR_INPUT_BAND_NAMES) + 1
        band_figure = figure(rows, cols, (6 * cols, 6 * rows))
        _draw_bands(band_figure, lr_bands)
        band_figure.save(output_path, " (per-band view)")
    else:
        cols = 2 + (predicted_dirty is not None) + (residual is not None)
        pair_figure = figure(2, cols, (9 * cols, 18))
        _draw_pair(pair_figure, predicted_dirty, residual, dirty_hi_pct)
        pair_figure.save(output_path)


def _first(images: ImageSet, role: Role) -> Image | None:
    for im in images:
        if im.role is role:
            return im
    return None


def plot_imageset(images: ImageSet, output_path: str, *, regime: str = "eye",
                  asinh_scale: float | None = None) -> str:
    """Render the LR→SR(→HR) reconstruction figure for an :class:`ImageSet`.

        plot_imageset(ImageSet.from_images([lr, sr, hr]), "recon.png")

    Picks the SR image (``role='sr'``, required), the LR input (``role='lr'`` or
    ``'real'``, optional — a 2× pooled SR-VIS proxy is used when absent) and the
    HR truth (``role='hr'``, optional) from the set, then delegates to
    :func:`plot_reconstruction`. ``regime`` is the colour regime (``"eye"`` or
    ``"calibrated"``). Returns ``output_path``.
    """
    sr = _first(images, Role.SR)
    if sr is None:
        raise ValueError("plot_imageset needs an image with role='sr'")
    lr = _first(images, Role.LR) or _first(images, Role.REAL)
    hr = _first(images, Role.HR)

    sr_data = np.asarray(sr.data, dtype=np.float32)

    lr_data = lr_cube = None
    if lr is not None:
        a = np.asarray(lr.data, dtype=np.float32)
        if a.ndim == 3 and a.shape[-1] > 1:
            lr_cube, lr_data = a, a[..., 0]
        else:
            lr_data = a[..., 0] if a.ndim == 3 else a
    if lr_data is None:
        vis = sr_data[..., 0] if sr_data.ndim == 3 else sr_data
        h, w = vis.shape[:2]
        lr_data = vis[: h - h % 2, : w - w % 2].reshape(
            h // 2, 2, w // 2, 2).mean(axis=(1, 3))

    hr_data = hr_cube = None
    if hr is not None:
        a = np.asarray(hr.data, dtype=np.float32)
        if a.ndim == 3 and a.shape[-1] > 1:
            hr_cube, hr_data = a, a[..., 0]
        else:
            hr_data = a[..., 0] if a.ndim == 3 else a

    plot_reconstruction(
        lr_data=lr_data, sr_data=sr_data, hr_data=hr_data,
        output_path=output_path, lr_cube=lr_cube, hr_cube=hr_cube,
        asinh_scale=asinh_scale, rgb_mode=regime)
    return output_path
