"""Angular power spectra of image pairs: the transfer function and the cross-correlation.

Power is averaged over rings of the 2D Fourier plane. For a truth HR and a reconstruction SR::

    T(k) = sqrt(P_SR(k) / P_HR(k))                 1 = the right amount of power
    r(k) = P_HRxSR(k) / sqrt(P_HR(k) P_SR(k))      1 = the structure of the truth, 0 = unrelated
"""
from __future__ import annotations

import warnings
from typing import TypedDict

import numpy as np
from scipy.signal.windows import tukey


class MedianCurves(TypedDict):
    """Median curves of many fields, their 16th and 84th percentiles and the fields per k bin."""

    k: np.ndarray
    T: np.ndarray
    r: np.ndarray
    T_lo: np.ndarray
    T_hi: np.ndarray
    r_lo: np.ndarray
    r_hi: np.ndarray
    count: np.ndarray


def tukey_window_2d(n: int, alpha: float = 0.25) -> np.ndarray:
    """Separable 2D Tukey window ``(n, n)``, which suppresses the leakage of a finite stamp."""
    w = tukey(n, alpha)
    return np.outer(w, w)


def cross_power_2d(a: np.ndarray, b: np.ndarray,
                   window: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Auto and cross power ``(P_aa, P_bb, P_ab)`` of two images on the unshifted FFT grid.

    The mean of each image is subtracted before ``window`` is applied. ``P_ab = Re(A conj(B))``.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a = a - a.mean()
    b = b - b.mean()
    if window is not None:
        a, b = a * window, b * window
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    return (fa * np.conj(fa)).real, (fb * np.conj(fb)).real, (fa * np.conj(fb)).real


def k_magnitude_2d(n: int, pixel_scale_arcsec: float) -> np.ndarray:
    """``|k|`` in cycles per arcsec on the unshifted FFT grid ``(n, n)``."""
    f = np.fft.fftfreq(n, d=pixel_scale_arcsec)
    kx, ky = np.meshgrid(f, f, indexing="xy")
    return np.hypot(kx, ky)


def log_k_edges(pixel_scale_arcsec: float, kmin: float = 0.2, nbins: int = 24) -> np.ndarray:
    """Log-spaced edges of k bins from ``kmin`` to the Nyquist frequency of the pixels."""
    return np.geomspace(kmin, 1.0 / (2.0 * pixel_scale_arcsec), nbins + 1)


def bin_powers(hr: np.ndarray, sr: np.ndarray, pixel_scale_arcsec: float, k_edges: np.ndarray,
               window: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Power of one image pair per k bin: ``(p_hr, p_sr, p_cross, number of modes)``.

    The default window is :func:`tukey_window_2d`.
    """
    n = hr.shape[0]
    powers = cross_power_2d(hr, sr, tukey_window_2d(n) if window is None else window)
    n_bins = len(k_edges) - 1
    index = np.digitize(k_magnitude_2d(n, pixel_scale_arcsec).ravel(), np.asarray(k_edges, float)) - 1
    keep = (index >= 0) & (index < n_bins)
    index = index[keep]
    p_hr, p_sr, p_cross = (np.bincount(index, weights=p.ravel()[keep], minlength=n_bins) for p in powers)
    return p_hr, p_sr, p_cross, np.bincount(index, minlength=n_bins).astype(float)


def ratios_from_powers(p_hr: np.ndarray, p_sr: np.ndarray, p_cross: np.ndarray,
                       n_modes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(T, r)`` of binned powers; a bin without modes is NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.sqrt(p_sr / p_hr)
        r = p_cross / np.sqrt(p_hr * p_sr)
    empty = n_modes <= 0
    t[empty] = np.nan
    r[empty] = np.nan
    return t, r


class MedianSpectrum:
    """Median T(k) and r(k) over fields.

    Every field counts the same. A sum of power would follow the few fields with the brightest stars,
    because power scales as flux squared.

    Parameters
    ----------
    k_edges : array
        Edges of the k bins, in cycles per arcsec.
    """

    def __init__(self, k_edges: np.ndarray) -> None:
        self.k_edges = np.asarray(k_edges, dtype=np.float64)
        self._t: list[np.ndarray] = []
        self._r: list[np.ndarray] = []

    def add(self, hr: np.ndarray, sr: np.ndarray, pixel_scale_arcsec: float,
            window: np.ndarray | None = None) -> None:
        """Add one field, the truth and the reconstruction of one band."""
        t, r = ratios_from_powers(*bin_powers(hr, sr, pixel_scale_arcsec, self.k_edges, window))
        self._t.append(t)
        self._r.append(r)

    def curves(self) -> MedianCurves:
        """The median curves and their spread; a bin that no field covers is NaN."""
        n_bins = len(self.k_edges) - 1
        t = np.vstack(self._t) if self._t else np.full((1, n_bins), np.nan)
        r = np.vstack(self._r) if self._r else np.full((1, n_bins), np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)         # bins of NaN only
            return {
                "k": np.sqrt(self.k_edges[:-1] * self.k_edges[1:]),
                "T": np.nanmedian(t, axis=0),
                "T_lo": np.nanpercentile(t, 16, axis=0),
                "T_hi": np.nanpercentile(t, 84, axis=0),
                "r": np.nanmedian(r, axis=0),
                "r_lo": np.nanpercentile(r, 16, axis=0),
                "r_hi": np.nanpercentile(r, 84, axis=0),
                "count": np.sum(np.isfinite(r), axis=0).astype(float),
            }
