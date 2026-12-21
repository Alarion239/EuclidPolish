"""The reconstruction figure of an :class:`~euclid_polish.image.ImageSet`, from its images by their role."""
from __future__ import annotations

import numpy as np

from euclid_polish.image import Image, ImageSet, Role
from euclid_polish.visualization.reconstruction import plot_reconstruction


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
