"""Optics of the observation model: point sources through a PSF, without an FFT."""

from __future__ import annotations

import numpy as np

from euclid_polish.psf import PSF


def stamp_kernels(
    shape: tuple[int, int], rows: np.ndarray, columns: np.ndarray, flux_e: np.ndarray, psf: PSF
) -> np.ndarray:
    """Image of point sources at whole pixels: one scaled copy of the kernel each.

    Equal to a linear convolution of the sources. It costs less for a few sources and does not spread the
    rounding error of a very bright one over the field, as an FFT does.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the image.
    rows, columns : ndarray of int, shape (N,)
        Positions. They may lie outside the image; the part of the kernel that reaches in is kept.
    flux_e : ndarray, shape (N,), electrons
        Flux of each source.
    psf : PSF
        Kernel on the same grid, with odd sides and unit sum.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per pixel
    """
    out = np.zeros(shape, np.float32)
    kernel = np.asarray(psf.data, np.float32)
    kernel_h, kernel_w = kernel.shape
    middle_y, middle_x = (kernel_h - 1) // 2, (kernel_w - 1) // 2
    for row, column, flux in zip(rows, columns, flux_e, strict=True):
        top, left = int(row) - middle_y, int(column) - middle_x
        y0, y1 = max(0, top), min(shape[0], top + kernel_h)
        x0, x1 = max(0, left), min(shape[1], left + kernel_w)
        if y0 < y1 and x0 < x1:
            out[y0:y1, x0:x1] += np.float32(flux) * kernel[y0 - top:y1 - top, x0 - left:x1 - left]
    return out


def convolve_stars(plane: np.ndarray, psf: PSF) -> np.ndarray:
    """Convolve a plane that is 0 except at its stars.

    Parameters
    ----------
    plane : ndarray, shape (H, W), electrons per pixel
        Every non-zero pixel is a point source.
    psf : PSF
        Kernel on the same grid, with odd sides and unit sum.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per pixel
    """
    source = np.asarray(plane, np.float32)
    rows, columns = np.nonzero(source)
    return stamp_kernels((source.shape[0], source.shape[1]), rows, columns, source[rows, columns], psf)
