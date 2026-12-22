"""VIS flux of a stamp in an aperture of two FWHM diameter, as the MER catalog measures it."""

from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.signal import fftconvolve

from euclid_polish.tng._lru import LRUByteCache


def array_fingerprint(values: np.ndarray) -> str:
    """SHA-256 of the shape, type and bytes of an array."""
    contiguous = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def circularize_psf_kernel(kernel: np.ndarray) -> np.ndarray:
    """The kernel with every pixel replaced by the mean over its radius, at unit sum."""
    values = np.asarray(kernel, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 3 or not np.all(np.isfinite(values)):
        raise ValueError("aperture PSF kernel must be a finite 2-D array")
    yy, xx = np.indices(values.shape, dtype=np.float64)
    center_y = 0.5 * (values.shape[0] - 1)
    center_x = 0.5 * (values.shape[1] - 1)
    radius = np.floor(np.hypot(yy - center_y, xx - center_x) + 0.5).astype(np.int64)
    radial_sum = np.bincount(radius.ravel(), weights=values.ravel())
    radial_count = np.bincount(radius.ravel())
    profile = np.divide(
        radial_sum,
        radial_count,
        out=np.zeros_like(radial_sum),
        where=radial_count > 0,
    )
    circular = profile[radius]
    total = float(np.sum(circular, dtype=np.float64))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("aperture PSF kernel has non-positive total flux")
    return np.asarray(circular / total, dtype=np.float32)


def _span(center: float, radius: float, size: int | None) -> tuple[int, int]:
    """First and last pixel of an axis inside a circle, cut to ``size`` pixels unless it is None."""
    first, last = int(math.ceil(center - radius)), int(math.floor(center + radius))
    return (first, last) if size is None else (max(0, first), min(size - 1, last))


def _overlap(first: int, response_size: int, image_size: int) -> tuple[slice, slice] | None:
    """Where a response that starts at pixel ``first`` meets an image axis: image and response slices."""
    start, stop = max(0, -first), min(response_size, image_size - first)
    if stop <= start:
        return None
    return slice(first + start, first + stop), slice(start, stop)


class VISApertures:
    """Measures apertures on one pixel grid, and caches the PSF products they need.

    The flux of a blurred stamp inside an aperture equals the sum of the sharp stamp times the aperture
    correlated with the PSF. That second array, the response, depends on the stamp only through the parity
    of its sides, so a stamp costs one small sum.

    Parameters
    ----------
    pixel_scale_arcsec : float
        Pixel scale of the stamps.
    response_cache_max_bytes, psf_cache_max_bytes : int
        Bounds of the two caches.
    """

    def __init__(
        self, pixel_scale_arcsec: float, *, response_cache_max_bytes: int, psf_cache_max_bytes: int
    ) -> None:
        self.pixel_scale_arcsec = pixel_scale_arcsec
        self.responses: LRUByteCache[np.ndarray] = LRUByteCache(response_cache_max_bytes)
        self.circular_psfs: LRUByteCache[np.ndarray] = LRUByteCache(psf_cache_max_bytes)

    def circularized_psf(self, kernel: np.ndarray, *, psf_identity: str) -> tuple[np.ndarray, str]:
        """The circularized kernel and its fingerprint."""
        values = np.ascontiguousarray(kernel, dtype=np.float32)
        key = (str(psf_identity), array_fingerprint(values))
        circular = self.circular_psfs.get(key)
        if circular is None:
            circular = circularize_psf_kernel(values)
            circular.setflags(write=False)
            self.circular_psfs.put(key, circular, circular.nbytes)
        return circular, array_fingerprint(circular)

    def flux(
        self,
        vis: np.ndarray,
        *,
        circular_psf: np.ndarray,
        psf_fwhm_arcsec: float,
        psf_identity: str,
        cut_at_stamp: bool = True,
    ) -> float:
        """Flux of ``vis``, blurred by the PSF, within one FWHM of the stamp center.

        The sky around the stamp is dark, but the PSF carries light of the stamp there. With
        ``cut_at_stamp`` the aperture ends at the edge of the stamp and misses that light; without it the
        aperture is whole, so that zeros around a stamp never change the result.
        """
        image = np.asarray(vis, dtype=np.float64)
        kernel = np.asarray(circular_psf, dtype=np.float32)
        if image.ndim != 2 or min(image.shape) < 1:
            raise ValueError("VIS aperture measurement requires a 2-D image")
        if kernel.ndim != 2 or min(kernel.shape) < 1:
            raise ValueError("VIS aperture measurement requires a 2-D PSF")
        radius = psf_fwhm_arcsec / self.pixel_scale_arcsec
        height, width = image.shape
        center_y, center_x = 0.5 * (height - 1), 0.5 * (width - 1)
        row0, row1 = _span(center_y, radius, height if cut_at_stamp else None)
        col0, col1 = _span(center_x, radius, width if cut_at_stamp else None)
        yy, xx = np.indices((row1 - row0 + 1, col1 - col0 + 1), dtype=np.float64)
        aperture = np.hypot(yy + row0 - center_y, xx + col0 - center_x) <= radius
        if not np.any(aperture):
            return 0.0
        response = self._response(
            aperture,
            kernel,
            psf_identity=psf_identity,
            psf_fwhm_arcsec=psf_fwhm_arcsec,
            center_parity=(height % 2, width % 2),
        )
        rows = _overlap(row0 - kernel.shape[0] // 2, response.shape[0], height)
        columns = _overlap(col0 - kernel.shape[1] // 2, response.shape[1], width)
        if rows is None or columns is None:
            return 0.0
        return float(np.sum(image[rows[0], columns[0]] * response[rows[1], columns[1]], dtype=np.float64))

    def _response(
        self,
        aperture: np.ndarray,
        circular_psf: np.ndarray,
        *,
        psf_identity: str,
        psf_fwhm_arcsec: float,
        center_parity: tuple[int, int],
    ) -> np.ndarray:
        """Contribution of each sharp pixel to the aperture sum of the blurred image."""
        mask = np.ascontiguousarray(aperture, dtype=np.uint8)
        psf = np.ascontiguousarray(circular_psf, dtype=np.float32)
        key = (
            str(psf_identity),
            array_fingerprint(psf),
            float(psf_fwhm_arcsec),
            center_parity,
            mask.shape,
            mask.tobytes(),
        )
        cached = self.responses.get(key)
        if cached is not None:
            return cached
        response = np.asarray(
            fftconvolve(
                mask.astype(np.float64), np.asarray(psf[::-1, ::-1], dtype=np.float64), mode="full"
            ),
            dtype=np.float64,
        )
        response.setflags(write=False)
        self.responses.put(key, response, response.nbytes)
        return response
