"""Optics of the observation model: point sources through a PSF without an FFT, and the step to LR pixels.

The HR plane after the convolution becomes LR pixels in one of two ways, :data:`LR_PIXELS`:

* ``"sum"`` adds the HR pixels inside an LR pixel. This is right for a kernel of the optics alone.
* ``"center"`` reads the plane at the center of every LR pixel. This is right for a kernel measured on LR
  mosaics: every value of an ePSF is already the light in an LR pixel at that offset, and a sum would apply
  the pixel a second time. In a closed-form check with a star of the VIS width, the sum makes the FWHM 1.090
  and the peak 0.890 times the true ones, the center 1.003 and 0.993.

With ``"center"``, :func:`contains_lr_pixel` decides kernel by kernel, and a kernel of the optics alone is
still summed. A kernel that does not say what it holds is an error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from euclid_polish.image import Image
from euclid_polish.psf import PSF
from euclid_polish.psf.model import EnsemblePSF, PSFModel

#: How the convolved HR plane becomes LR pixels.
LR_PIXELS = ("sum", "center")

#: Taps on each side of an LR pixel center. The weights of a cubic spline fall by 2 - sqrt(3) = 0.27 per
#: pixel, so the first one left out is below the rounding error of float32.
_HALF_TAPS = 12


def check_lr_pixels(value: str) -> str:
    """Return ``value`` if it is one of :data:`LR_PIXELS`, else raise ValueError."""
    if value not in LR_PIXELS:
        raise ValueError(f"lr_pixels must be 'sum' or 'center', got {value!r}")
    return value


def contains_lr_pixel(psf: PSF) -> bool:
    """Whether the values of a kernel are light in LR pixels, and not the PSF of the optics alone.

    Measured kernels and rotation pools say yes, and a :meth:`~euclid_polish.psf.PSF.gaussian` says no, also
    as the stand-in for a missing measured PSF.

    Raises
    ------
    ValueError
        If the kernel does not say it (:attr:`~euclid_polish.psf.PSF.contains_pixel` is None).
    """
    if psf.contains_pixel is None:
        raise ValueError(
            "lr_pixels='center' needs to know whether a kernel already contains the LR pixel, and this one "
            "does not say. Pass contains_pixel=True to PSF, PSF.from_array or PSF.from_function for a kernel "
            "measured on images, contains_pixel=False for the optics alone")
    return psf.contains_pixel


def summed_bands(psf: PSFModel) -> tuple[str, ...]:
    """Bands whose kernels are known not to contain the LR pixel, so ``"center"`` still sums them."""
    if not isinstance(psf, EnsemblePSF):
        return ()                                    # its kernels are known only once they are drawn
    return tuple(name for name in psf.band_names
                 if not any(contains_lr_pixel(member) for member in psf.sets[name].psfs))


@lru_cache(maxsize=1)
def _half_pixel_taps() -> np.ndarray:
    """Weights of the pixels around a point midway between two pixels, for the cubic spline through them."""
    pole = math.sqrt(3.0) - 2.0
    distance = np.arange(_HALF_TAPS) + 0.5
    # The spline is a sum of cubic B-splines. Their coefficients for one pixel of 1 fall as powers of the
    # pole, and four of them reach the midpoint, with weights 1/48, 23/48, 23/48 and 1/48.
    knots = distance[:, None] + np.array([-1.5, -0.5, 0.5, 1.5])
    coefficients = -6.0 * pole / (1.0 - pole ** 2) * pole ** np.abs(knots)
    half = coefficients @ (np.array([1.0, 23.0, 23.0, 1.0]) / 48.0)
    taps = np.concatenate([half[::-1], half])
    return taps / taps.sum()


def center_margin(factor: int) -> int:
    """HR pixels that :func:`read_at_centers` needs around a field, on every side."""
    return 0 if factor % 2 else max(0, _HALF_TAPS - factor // 2)


def read_at_centers(plane: np.ndarray, factor: int) -> np.ndarray:
    """Read an HR plane at the centers of the LR pixels, times ``factor**2``.

    The center of an LR pixel of an even number of HR pixels lies between them, half an HR pixel off their
    centers, and the cubic spline through the HR pixels is read there. The result is that of a cubic shift by
    half a pixel that keeps one pixel in ``factor``, computed as one short filter per axis.

    Parameters
    ----------
    plane : ndarray, shape (H + 2 m, W + 2 m)
        The plane with a margin of ``m = center_margin(factor)`` HR pixels, which must hold the light there.
    factor : int
        HR pixels per LR pixel along an axis.

    Returns
    -------
    ndarray, shape (H // factor, W // factor)
        Light per LR pixel, for a plane that gives light in LR pixels at HR steps.
    """
    margin = center_margin(factor)
    height, width = ((n - 2 * margin) // factor for n in plane.shape)
    if factor % 2:
        middle = factor // 2
        return plane[middle::factor, middle::factor][:height, :width] * plane.dtype.type(factor ** 2)
    taps = (_half_pixel_taps() * factor).astype(plane.dtype)
    first = margin + factor // 2 - _HALF_TAPS
    lines = _filtered_rows(plane, taps, first, factor, height)
    # A copy in memory order makes the second filter as fast as the first.
    return _filtered_rows(np.ascontiguousarray(lines.T), taps, first, factor, width).T


def _filtered_rows(plane: np.ndarray, taps: np.ndarray, first: int, step: int, count: int) -> np.ndarray:
    """``count`` weighted sums of rows of ``plane``, ``step`` rows apart, the first from row ``first``."""
    last = len(taps) - 1
    stop = (count - 1) * step + 1
    out = np.zeros((count, plane.shape[1]), plane.dtype)
    for near in range(len(taps) // 2):
        low, high = first + near, first + last - near
        out += taps[near] * (plane[low:low + stop:step] + plane[high:high + stop:step])
    return out


@dataclass(frozen=True)
class PixelReading:
    """How the HR plane of one band becomes LR pixels.

    Parameters
    ----------
    factor : int
        HR pixels per LR pixel along an axis.
    centers : bool
        Read the LR pixel centers instead of summing.
    """

    factor: int
    centers: bool

    @classmethod
    def of(cls, lr_pixels: str, psf: PSF, factor: int) -> PixelReading:
        """The reading for one kernel: centers if ``lr_pixels`` asks and the kernel holds the LR pixel."""
        return cls(int(factor), lr_pixels == "center" and contains_lr_pixel(psf))

    @property
    def margin(self) -> int:
        """HR pixels of light needed around the field."""
        return center_margin(self.factor) if self.centers else 0

    def padded(self, plane: np.ndarray) -> np.ndarray:
        """``plane`` with an empty margin."""
        return np.pad(plane, self.margin) if self.margin else plane

    def read(self, plane: np.ndarray) -> np.ndarray:
        """The LR pixels of an HR plane that has the margin. HR pixels that fill no LR pixel are dropped."""
        if self.centers:
            return read_at_centers(plane, self.factor)
        return Image.rebin_array(plane, self.factor, trim_remainder=True)


def stamp_kernels(
    shape: tuple[int, int], rows: np.ndarray, columns: np.ndarray, flux_e: np.ndarray, psf: PSF,
    *, margin: int = 0,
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
    margin : int, optional
        Pixels to add around the image, with the light that falls there.

    Returns
    -------
    ndarray, shape (H + 2 margin, W + 2 margin), float32, electrons per pixel
    """
    height, width = shape[0] + 2 * margin, shape[1] + 2 * margin
    out = np.zeros((height, width), np.float32)
    kernel = np.asarray(psf.data, np.float32)
    kernel_h, kernel_w = kernel.shape
    middle_y, middle_x = (kernel_h - 1) // 2, (kernel_w - 1) // 2
    for row, column, flux in zip(rows, columns, flux_e, strict=True):
        top, left = int(row) - middle_y + margin, int(column) - middle_x + margin
        y0, y1 = max(0, top), min(height, top + kernel_h)
        x0, x1 = max(0, left), min(width, left + kernel_w)
        if y0 < y1 and x0 < x1:
            out[y0:y1, x0:x1] += np.float32(flux) * kernel[y0 - top:y1 - top, x0 - left:x1 - left]
    return out


def convolve_stars(plane: np.ndarray, psf: PSF, *, margin: int = 0) -> np.ndarray:
    """Convolve a plane that is 0 except at its stars.

    Parameters
    ----------
    plane : ndarray, shape (H, W), electrons per pixel
        Every non-zero pixel is a point source.
    psf : PSF
        Kernel on the same grid, with odd sides and unit sum.
    margin : int, optional
        Pixels to add around the plane, with the light that falls there.

    Returns
    -------
    ndarray, shape (H + 2 margin, W + 2 margin), float32, electrons per pixel
    """
    source = np.asarray(plane, np.float32)
    rows, columns = np.nonzero(source)
    return stamp_kernels((source.shape[0], source.shape[1]), rows, columns, source[rows, columns], psf,
                         margin=margin)
