"""The 0.30 arcsec detector grid of one NISP exposure on the 0.10 arcsec grid of the mosaic."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from euclid_polish.instrument import EUCLID

#: Bands of a mask of invalid pixels. Bit ``k`` of such a mask is band ``k``.
BAND_NAMES = EUCLID.band_names
#: Bands taken on the 0.30 arcsec detector grid.
NISP_BAND_NAMES = ("Y_E", "J_E", "H_E")
#: Bit of every band in a mask of invalid pixels.
BAND_BIT = {name: np.uint8(1 << k) for k, name in enumerate(BAND_NAMES)}
#: Detector pixel over mosaic pixel (0.30" / 0.10").
DETECTOR_FACTOR = 3

#: Shift of a detector in detector pixels, along its two axes.
Offset = tuple[float, float] | np.ndarray


def detector_side(shape: tuple[int, int]) -> int:
    """Side of a square of detector pixels that covers a mosaic of ``shape`` at any rotation."""
    return int(np.ceil(np.hypot(*shape) / DETECTOR_FACTOR)) + 6


@lru_cache(maxsize=8)
def centered_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates relative to the center of ``shape`` (read-only arrays)."""
    height, width = shape
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    y -= (height - 1) / 2
    x -= (width - 1) / 2
    y.setflags(write=False)
    x.setflags(write=False)
    return y, x


@lru_cache(maxsize=8)
def rotated_grid(shape: tuple[int, int], side: int, theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """:func:`detector_coordinates` without offset (read-only arrays), shared by the exposures of a field."""
    y, x = centered_grid(shape)
    cos, sin = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    u = (cos * x + sin * y) / DETECTOR_FACTOR + side / 2
    v = (-sin * x + cos * y) / DETECTOR_FACTOR + side / 2
    u.setflags(write=False)
    v.setflags(write=False)
    return u, v


def detector_coordinates(
    shape: tuple[int, int], side: int, theta_deg: float, offset: Offset,
) -> tuple[np.ndarray, np.ndarray]:
    """Detector coordinates ``(u, v)`` of every mosaic pixel center.

    The detector is turned by ``theta_deg`` about the center of the mosaic and shifted by ``offset`` detector
    pixels, the sub-pixel phase of the dither. The centers of detector pixels are whole numbers.
    """
    u, v = rotated_grid((int(shape[0]), int(shape[1])), int(side), float(theta_deg))
    return u + np.float32(offset[0]), v + np.float32(offset[1])


@dataclass(frozen=True)
class Stencil:
    """The four detector pixels that each mosaic pixel is interpolated from.

    ``base`` is the flat index of the lower-left one, ``fu`` and ``fv`` are the weights of the upper ones.
    """

    base: np.ndarray
    side: int
    fu: np.ndarray
    fv: np.ndarray

    @classmethod
    def of(cls, shape: tuple[int, int], side: int, theta_deg: float,
           offset: Offset) -> Stencil:
        """Stencil of a detector at the position that :func:`detector_coordinates` describes."""
        u, v = detector_coordinates(shape, side, theta_deg, offset)
        iu = np.clip(np.floor(u).astype(np.intp), 0, side - 2)
        iv = np.clip(np.floor(v).astype(np.intp), 0, side - 2)
        return cls(iv * side + iu, side,
                   np.clip(u - iu, 0.0, 1.0).astype(np.float32),
                   np.clip(v - iv, 0.0, 1.0).astype(np.float32))

    def any_of(self, det: np.ndarray) -> np.ndarray:
        """Bits that are set in any of the four pixels of ``det``, shape ``(side, side)``."""
        flat, b, s = det.reshape(-1), self.base, self.side
        return flat[b] | flat[b + 1] | flat[b + s] | flat[b + s + 1]

    def interpolate(self, plane: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of ``plane``, shape ``(side, side)``."""
        flat, b, s, fu, fv = plane.reshape(-1), self.base, self.side, self.fu, self.fv
        return ((flat[b] * (1 - fu) + flat[b + 1] * fu) * (1 - fv)
                + (flat[b + s] * (1 - fu) + flat[b + s + 1] * fu) * fv)


@njit(nogil=True, cache=True)
def resample_band(det, bit, light, u0, v0, du, dv, out_bits, out_light):  # pragma: no cover - numba
    """Put one band of one dither on the mosaic grid in a single pass.

    Sets ``bit`` in ``out_bits`` where the stencil touches it in ``det``, and interpolates ``light`` into
    ``out_light``. The grid is ``(u0 + du, v0 + dv)``, as in :class:`Stencil`.
    """
    side = det.shape[0]
    for y in range(u0.shape[0]):
        for x in range(u0.shape[1]):
            u = u0[y, x] + du
            v = v0[y, x] + dv
            iu = min(max(int(np.floor(u)), 0), side - 2)
            iv = min(max(int(np.floor(v)), 0), side - 2)
            fu = min(max(u - iu, np.float32(0.0)), np.float32(1.0))
            fv = min(max(v - iv, np.float32(0.0)), np.float32(1.0))
            if (det[iv, iu] | det[iv, iu + 1] | det[iv + 1, iu] | det[iv + 1, iu + 1]) & bit:
                out_bits[y, x] |= bit
            out_light[y, x] = ((light[iv, iu] * (1 - fu) + light[iv, iu + 1] * fu) * (1 - fv)
                               + (light[iv + 1, iu] * (1 - fu) + light[iv + 1, iu + 1] * fu) * fv)


def stencil_to_mosaic(
    det: np.ndarray,
    shape: tuple[int, int],
    *,
    theta_deg: float,
    offset: Offset,
) -> np.ndarray:
    """Put a detector mask on the mosaic grid, spread as bilinear resampling spreads it.

    Parameters
    ----------
    det : ndarray of int or bool, shape (side, side)
        Mask on the 0.30 arcsec detector grid, with one bit per band.
    shape : tuple of int
        ``(H, W)`` of the mosaic.
    theta_deg : float
        Rotation of the detector about the center of the mosaic, in degrees.
    offset : tuple of float
        Shift of the detector in detector pixels.

    Returns
    -------
    ndarray, shape (H, W)
        Every bit that is set in one of the four detector pixels of the interpolation. Same dtype as ``det``.
    """
    return Stencil.of((int(shape[0]), int(shape[1])), det.shape[0], theta_deg, offset).any_of(det)


def bilinear_to_mosaic(
    light: np.ndarray,
    shape: tuple[int, int],
    *,
    theta_deg: float,
    offset: Offset,
) -> np.ndarray:
    """Put light on the detector grid onto the mosaic grid by bilinear interpolation.

    Parameters
    ----------
    light : ndarray, shape (..., side, side)
        Light on the 0.30 arcsec detector grid.
    shape : tuple of int
        ``(H, W)`` of the mosaic.
    theta_deg, offset
        Position of the detector, as in :func:`stencil_to_mosaic`.

    Returns
    -------
    ndarray, shape (..., H, W)
        Surface brightness is kept: one lit detector pixel becomes a rotated pyramid six mosaic pixels across,
        with its value at the peak.
    """
    stencil = Stencil.of((int(shape[0]), int(shape[1])), light.shape[-1], theta_deg, offset)
    if light.ndim == 2:
        return stencil.interpolate(light)
    return np.stack([stencil.interpolate(plane) for plane in light.reshape(-1, *light.shape[-2:])]
                    ).reshape(light.shape[:-2] + stencil.base.shape)
