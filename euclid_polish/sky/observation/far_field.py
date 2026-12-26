"""Light beyond the PSF stamp, measured on bright stars.

The measured PSF stamps end at 12.75 arcsec (VIS) and 25.6 arcsec (NISP). Real stars in DR1 keep a smooth
halo and six diffraction spikes far beyond that. At VIS 12 the spikes stay above the sky noise to about one
arcmin, at VIS 8 to several. ``bright_star_params.json`` has the measured far field, fitted on DR1 Wide, with
the origin of its numbers:

* halo: the median profile from 3 to 76 arcsec, as a fraction of the flux per 0.1 arcsec pixel,
  interpolated in log-log and continued as a power law;
* spikes: a profile along each ridge times a Gaussian across it. Beyond 9 arcsec the profile is a fitted
  power law, because the medians are too noisy there. The angles and relative heights of the ridges are read
  off the kernel of the scene, so the far spikes continue those of the stamp.

Beyond about 7 arcsec the stamps are too bright. At 9 arcsec the halo of the VIS kernel is 3.5 times the
real one and that of NISP 2 times, at 14 arcsec NISP is 5 times too bright. The NISP stamps hold a flat
pedestal with 7 to 9% of the flux between 10 and 26 arcsec, where real H stars have about 0.9%. So the
default join is at 4.5 to 6.5 arcsec, where kernels and real stars agree.

In the join annulus the kernel is multiplied by a cosine taper ``w(r)`` and the far field by ``1 - w(r)``, so
the sum is continuous. The kernel is scaled to ``1 - f_far``, where ``f_far`` is the expected flux of the far
field (:func:`far_field_flux`), so a star keeps its flux. The light of galaxies goes through the same kernel
and the same far field.

The far field is drawn on the LR grid before the noise. It gets photon noise and counts toward saturation
like any other light.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks

PARAMS_PATH = os.path.join(os.path.dirname(__file__), "bright_star_params.json")

#: Annulus (arcsec) of the kernel in which the spike ridges are located.
SPIKE_ANNULUS_ARCSEC = (5.0, 8.0)
#: Angular samples of the kernel polar unwrap (0.25° each).
_N_THETA = 1440
#: Ridges weaker than this many standard deviations of the angular profile
#: are not trusted (a Gaussian fallback kernel has none): evenly spaced
#: ridges of equal height are used instead.
_MIN_RIDGE_SNR = 2.0
#: Relative ridge heights read off a kernel are clipped to this range.
_REL_CLIP = (0.5, 2.0)


def _loglog(r: np.ndarray, r_tab: np.ndarray, v_tab: np.ndarray,
            tail_gamma: float) -> np.ndarray:
    """Interpolate a table in log-log.

    Inside the first radius the slope of the first segment goes on, beyond the last one ``r**-tail_gamma``.
    """
    lr, lt, lv = np.log(np.asarray(r, np.float64)), np.log(r_tab), np.log(v_tab)
    out = np.interp(lr, lt, lv)
    first = (lv[1] - lv[0]) / (lt[1] - lt[0])
    out = np.where(lr < lt[0], lv[0] + first * (lr - lt[0]), out)
    out = np.where(lr > lt[-1], lv[-1] - tail_gamma * (lr - lt[-1]), out)
    return np.exp(out)


@dataclass(frozen=True)
class FarFieldBand:
    """Measured far field of one band, as fractions of the flux of the star per reference pixel.

    Parameters
    ----------
    r_arcsec : tuple of float
        Radii of the tables, increasing.
    halo, ridge : tuple of float
        Halo, and height of a spike of mean strength, at these radii.
    halo_gamma, spike_gamma : float
        Power-law slopes beyond the last radius.
    spike_fwhm_arcsec : float
        Width across a spike.

    Raises
    ------
    ValueError
        If the tables differ in length, have fewer than two radii, or values that are not positive.
    """

    r_arcsec: tuple[float, ...]
    halo: tuple[float, ...]
    ridge: tuple[float, ...]
    halo_gamma: float
    spike_gamma: float
    spike_fwhm_arcsec: float

    def __post_init__(self) -> None:
        r = np.asarray(self.r_arcsec)
        if (len(r) < 2 or len(self.halo) != len(r) or len(self.ridge) != len(r)
                or np.any(np.diff(r) <= 0) or min(self.halo) <= 0 or min(self.ridge) <= 0):
            raise ValueError("far-field tables need >= 2 increasing radii and "
                             "positive halo/ridge values of the same length")

    @property
    def spike_sigma_arcsec(self) -> float:
        """Standard deviation across a spike, in arcsec."""
        return self.spike_fwhm_arcsec / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    def halo_at(self, r: np.ndarray) -> np.ndarray:
        """Halo at radius ``r`` in arcsec, as a fraction of the flux per reference pixel."""
        return _loglog(r, np.asarray(self.r_arcsec), np.asarray(self.halo), self.halo_gamma)

    def ridge_at(self, r: np.ndarray) -> np.ndarray:
        """Height of a spike at distance ``r`` in arcsec, as a fraction of the flux per reference pixel."""
        return _loglog(r, np.asarray(self.r_arcsec), np.asarray(self.ridge), self.spike_gamma)


@dataclass(frozen=True)
class FarFieldParams:
    """The far-field model: one law per band and what the bands share.

    Parameters
    ----------
    pixel_scale_arcsec : float
        Side of the reference pixel of the tables.
    r_max_arcsec : float
        Nothing is drawn beyond this radius.
    n_spikes : int
        Number of spikes.
    halo_jitter_ln, spike_jitter_ln : float
        Scatter from star to star, as the standard deviation of the logarithm.
    bands : dict of str to FarFieldBand
        The laws, by band name.
    """

    pixel_scale_arcsec: float
    r_max_arcsec: float
    n_spikes: int
    halo_jitter_ln: float
    spike_jitter_ln: float
    bands: dict[str, FarFieldBand]

    @classmethod
    def from_payload(cls, payload: dict) -> FarFieldParams:
        """Read the ``far_field`` block of ``bright_star_params.json``."""
        ff = payload["far_field"]
        return cls(
            pixel_scale_arcsec=float(ff["pixel_scale_arcsec"]),
            r_max_arcsec=float(ff["r_max_arcsec"]),
            n_spikes=int(ff["n_spikes"]),
            halo_jitter_ln=float(ff["halo_jitter_ln"]),
            spike_jitter_ln=float(ff["spike_jitter_ln"]),
            bands={
                name: FarFieldBand(
                    r_arcsec=tuple(float(v) for v in b["profile"]["r_arcsec"]),
                    halo=tuple(float(v) for v in b["profile"]["halo"]),
                    ridge=tuple(float(v) for v in b["profile"]["ridge"]),
                    halo_gamma=float(b["halo_gamma"]),
                    spike_gamma=float(b["spike_gamma"]),
                    spike_fwhm_arcsec=float(b["spike_fwhm_arcsec"]),
                )
                for name, b in ff["bands"].items()
            },
        )


@lru_cache(maxsize=4)
def load_far_field_params(path: str = PARAMS_PATH) -> FarFieldParams:
    """The far-field parameters of a file, by default the measured ones. Cached by path."""
    with open(path, encoding="utf-8") as fh:
        return FarFieldParams.from_payload(json.load(fh))


def join_weight(r: np.ndarray, r_in: float, r_out: float) -> np.ndarray:
    """Weight of the kernel where it hands over to the far field.

    Parameters
    ----------
    r : ndarray
        Radius.
    r_in, r_out : float
        The join annulus, in the unit of ``r``.

    Returns
    -------
    ndarray
        1 inside ``r_in``, 0 beyond ``r_out``, and a cosine between them. The far field takes the rest.
    """
    t = np.clip((np.asarray(r, np.float64) - r_in) / max(r_out - r_in, 1e-9), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def join_radii(kernel_half_arcsec: float, requested: tuple[float, float],
               taper_inner_frac: float) -> tuple[float, float]:
    """Move the join annulus inside the kernel stamp, if it does not fit.

    Parameters
    ----------
    kernel_half_arcsec : float
        Half of the side of the stamp.
    requested : tuple of float
        Wanted ``(r_in, r_out)`` in arcsec.
    taper_inner_frac : float
        Fraction of the half side where the stamp's own taper starts. The join has to end there, or the
        kernel would be tapered twice.

    Returns
    -------
    tuple of float
        ``(r_in, r_out)`` in arcsec, with the requested width.

    Raises
    ------
    ValueError
        If not ``0 < r_in < r_out``, or the stamp is too small for the width.
    """
    r_in, r_out = float(requested[0]), float(requested[1])
    if not 0.0 < r_in < r_out:
        raise ValueError(f"join radii must satisfy 0 < r_in < r_out, got {requested!r}")
    limit = taper_inner_frac * kernel_half_arcsec
    if r_out > limit:
        r_in, r_out = r_in - (r_out - limit), limit
    if r_in <= 0.0:
        raise ValueError(
            f"kernel half-side {kernel_half_arcsec:.2f}″ too small for a join of "
            f"width {requested[1] - requested[0]:.2f}″")
    return r_in, r_out


def spike_ridges(kernel: np.ndarray, pixel_scale_arcsec: float, n_spikes: int,
                 annulus_arcsec: tuple[float, float] = SPIKE_ANNULUS_ARCSEC,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Find the diffraction spikes of a kernel.

    The kernel is unwrapped to polar coordinates in an annulus. The median over the angle is removed at each
    radius, and the rest is averaged over the radius with the weight ``r**2``. The highest peaks, at least 15
    degrees apart, are the spikes.

    Parameters
    ----------
    kernel : ndarray, shape (N, N)
        The PSF.
    pixel_scale_arcsec : float
        Its pixel side.
    n_spikes : int
        Number of spikes to find.
    annulus_arcsec : tuple of float, optional
        Inner and outer radius. They move inward for a small kernel.

    Returns
    -------
    angles : ndarray, shape (n_spikes,), radians
        Directions ``atan2(row, column)``.
    heights : ndarray, shape (n_spikes,)
        Relative heights with mean 1. A kernel without clear spikes, such as a Gaussian, gets evenly spaced
        ones of equal height.
    """
    k = np.asarray(kernel, np.float64)
    c = (np.asarray(k.shape, np.float64) - 1.0) / 2.0
    half = min(c) * pixel_scale_arcsec
    lo = min(annulus_arcsec[0], 0.5 * half)
    hi = min(annulus_arcsec[1], 0.9 * half)
    r = np.arange(lo / pixel_scale_arcsec, hi / pixel_scale_arcsec, 1.0)
    th = np.linspace(0.0, 2.0 * np.pi, _N_THETA, endpoint=False)
    yy = c[0] + r[:, None] * np.sin(th)[None, :]
    xx = c[1] + r[:, None] * np.cos(th)[None, :]
    P = map_coordinates(k, [yy, xx], order=1)
    res = P - np.median(P, axis=1, keepdims=True)
    prof = (res * (r[:, None] ** 2)).mean(axis=0)
    ext = np.concatenate([prof, prof[: _N_THETA // 12]])
    pk, _ = find_peaks(ext, distance=_N_THETA // 24)
    pk = np.unique(pk % _N_THETA)
    sd = float(np.std(prof))
    if pk.size >= n_spikes and sd > 0:
        h = prof[pk]
        order = np.argsort(-h)[:n_spikes]
        top, heights = pk[order], h[order]
        if heights.min() > 0 and heights.mean() / sd >= _MIN_RIDGE_SNR:
            rel = np.clip(heights / heights.mean(), *_REL_CLIP)
            srt = np.argsort(top)
            return th[top[srt]], (rel / rel.mean())[srt]
    angles = np.arange(n_spikes) * (2.0 * np.pi / n_spikes)
    return angles, np.ones(n_spikes)


def far_field_flux(band: FarFieldBand, params: FarFieldParams, r_in: float,
                   r_out: float, *, r_max: float | None = None) -> float:
    """Expected flux of the far field of one star, as a fraction of the flux of the star.

    Parameters
    ----------
    band : FarFieldBand
        The law of the band.
    params : FarFieldParams
        Number of spikes, reference pixel and largest radius.
    r_in, r_out : float
        The join annulus in arcsec.
    r_max : float, optional
        Radius in arcsec where the integral ends. Default ``params.r_max_arcsec``.

    Returns
    -------
    float
        Halo and spikes together, times the far-field share ``1 - w(r)`` of the join.
    """
    r_max = float(params.r_max_arcsec if r_max is None else r_max)
    if r_max <= r_in:
        return 0.0
    r = np.geomspace(r_in, r_max, 20001)
    wc = 1.0 - join_weight(r, r_in, r_out)
    per_area = 1.0 / params.pixel_scale_arcsec ** 2      # per pixel -> per arcsec²
    halo = band.halo_at(r) * 2.0 * np.pi * r
    ridge = (params.n_spikes * band.ridge_at(r)
             * band.spike_sigma_arcsec * np.sqrt(2.0 * np.pi))
    return float(np.trapezoid(wc * (halo + ridge), r) * per_area)


def draw_jitter(n: int, params: FarFieldParams, rng: np.random.Generator,
                ) -> tuple[np.ndarray, np.ndarray]:
    """Draw how much the halo and the spikes of each star differ from the mean law.

    Parameters
    ----------
    n : int
        Number of stars.
    params : FarFieldParams
        Gives the scatter.
    rng : numpy.random.Generator
        Random source.

    Returns
    -------
    halo, spike : ndarray, shape (n,)
        Log-normal factors with mean 1.
    """
    sh, ss = params.halo_jitter_ln, params.spike_jitter_ln
    halo = np.exp(sh * rng.standard_normal(n) - 0.5 * sh * sh)
    spike = np.exp(ss * rng.standard_normal(n) - 0.5 * ss * ss)
    return halo, spike


def _ray_entry(y0: float, x0: float, dy: float, dx: float, h_max: float,
               w_max: float, pad: float) -> float | None:
    """Distance along a ray at which it enters the padded field, or None if it misses.

    The ray is ``(y0, x0) + t (dy, dx)`` with ``t >= 0``, the box ``[-pad, h_max + pad] x [-pad, w_max +
    pad]``.
    """
    t_lo, t_hi = 0.0, np.inf
    for p0, d, hi in ((y0, dy, h_max), (x0, dx, w_max)):
        lo_b, hi_b = -pad, hi + pad
        if abs(d) < 1e-12:
            if not lo_b <= p0 <= hi_b:
                return None
            continue
        t1, t2 = (lo_b - p0) / d, (hi_b - p0) / d
        t_lo, t_hi = max(t_lo, min(t1, t2)), min(t_hi, max(t1, t2))
    return t_lo if t_lo <= t_hi else None


@dataclass(frozen=True)
class FarFieldStars:
    """Stars of one band on a grid, one entry per star.

    Parameters
    ----------
    y, x : ndarray
        Positions in pixels of the grid, with whole numbers at pixel centers. They may lie outside.
    flux_e : ndarray
        Total flux in electrons.
    halo_jitter, spike_jitter : ndarray
        Factors from :func:`draw_jitter`.
    floor_e : ndarray
        Faintest level to draw, in electrons per pixel.
    """

    y: np.ndarray
    x: np.ndarray
    flux_e: np.ndarray
    halo_jitter: np.ndarray
    spike_jitter: np.ndarray
    floor_e: np.ndarray


@dataclass(frozen=True)
class _Star:
    """One star: position in arcsec, flux per tabulated fraction, jitters and faintest level."""

    y: float
    x: float
    scale: float
    halo: float
    spike: float
    floor: float


@dataclass(frozen=True)
class _Spike:
    """One spike: its direction, and its height relative to the mean one."""

    cos: float
    sin: float
    height: float


@dataclass(frozen=True)
class _Box:
    """A part of the grid, and the coordinates of its pixels in arcsec."""

    rows: slice
    columns: slice
    y: np.ndarray
    x: np.ndarray


class FarFieldPainter:
    """Draws the far field of stars in one band on grids of one pixel size.

    Each star is drawn only where it reaches its floor: the halo out to the radius where it falls below, and
    each spike as a strip out to its own limit. A star that reaches it nowhere is skipped.

    Parameters
    ----------
    band : FarFieldBand
        The law of the band.
    params : FarFieldParams
        Reference pixel and largest radius.
    pixel_scale_arcsec : float
        Pixel side of the grids.
    spikes : tuple of ndarray
        Directions and relative heights of the spikes, from :func:`spike_ridges`.
    join : tuple of float
        The join annulus ``(r_in, r_out)`` in arcsec.
    """

    def __init__(self, band: FarFieldBand, params: FarFieldParams, *, pixel_scale_arcsec: float,
                 spikes: tuple[np.ndarray, np.ndarray], join: tuple[float, float]) -> None:
        self._band = band
        self._r_max = params.r_max_arcsec
        self._pixel = float(pixel_scale_arcsec)
        self._area = (self._pixel / params.pixel_scale_arcsec) ** 2
        self._r_in, self._r_out = join
        angles, heights = spikes
        self._spikes = [_Spike(*spike) for spike in zip(
            np.cos(angles), np.sin(angles), np.asarray(heights, np.float64), strict=True)]
        self._radii = np.geomspace(self._r_in, self._r_max, 256)
        self._halo = band.halo_at(self._radii)
        self._ridge = band.ridge_at(self._radii)

    def paint(self, shape: tuple[int, int], stars: FarFieldStars) -> np.ndarray:
        """Light of ``stars`` on a grid of ``shape``, as float32 electrons per pixel."""
        out = np.zeros(shape, np.float64)
        for y, x, flux, halo, spike, floor in zip(
                stars.y, stars.x, stars.flux_e, stars.halo_jitter, stars.spike_jitter, stars.floor_e,
                strict=True):
            star = _Star(float(y) * self._pixel, float(x) * self._pixel, float(flux) * self._area,
                         halo, spike, floor)
            if not self._peak(star, shape) > star.floor:
                continue
            self._add_halo(out, star)
            for ridge in self._spikes:
                self._add_spike(out, star, ridge)
        return out.astype(np.float32)

    def _peak(self, star: _Star, shape: tuple[int, int]) -> float:
        """The brightest far-field pixel of a star on the grid, 0 if all of it is too far away.

        It is at ``r_in``. For a star off the grid it is at the nearest grid pixel, or on a spike where its
        ray enters the grid, widened by 3 sigma.
        """
        band = self._band
        height, width = (shape[0] - 1) * self._pixel, (shape[1] - 1) * self._pixel
        near = np.hypot(max(0.0, -star.y, star.y - height), max(0.0, -star.x, star.x - width))
        if near > self._r_max:
            return 0.0
        if not near > self._r_in:
            highest = max(spike.height for spike in self._spikes)
            return star.scale * max(self._halo[0] * star.halo, self._ridge[0] * star.spike * highest)
        peak = star.scale * float(band.halo_at(np.array([near]))[0]) * star.halo
        for spike in self._spikes:
            entry = _ray_entry(
                star.y, star.x, spike.sin, spike.cos, height, width, 3.0 * band.spike_sigma_arcsec)
            if entry is not None:
                ridge = float(band.ridge_at(np.array([max(entry, self._r_in)]))[0])
                peak = max(peak, star.scale * ridge * star.spike * spike.height)
        return peak

    def _add_halo(self, out: np.ndarray, star: _Star) -> None:
        reach = self._reach(self._halo, star.scale * star.halo, star.floor)
        if not reach > 0.0:
            return
        box = self._box(out.shape, star.y - reach, star.y + reach, star.x - reach, star.x + reach)
        if box is None:
            return
        r = np.hypot(box.y - star.y, box.x - star.x)
        inside = (r >= self._r_in) & (r <= reach)
        halo = star.scale * star.halo * self._band.halo_at(r[inside])
        out[box.rows, box.columns][inside] += halo * (1.0 - join_weight(r[inside], self._r_in, self._r_out))

    def _add_spike(self, out: np.ndarray, star: _Star, spike: _Spike) -> None:
        amplitude = star.scale * star.spike * spike.height
        reach = self._reach(self._ridge, amplitude, star.floor)
        if reach <= 0.0:
            return
        sigma = self._band.spike_sigma_arcsec
        half_width = 4.0 * sigma
        y_ends = (star.y + self._r_in * spike.sin, star.y + reach * spike.sin)
        x_ends = (star.x + self._r_in * spike.cos, star.x + reach * spike.cos)
        box = self._box(out.shape, min(y_ends) - half_width, max(y_ends) + half_width,
                        min(x_ends) - half_width, max(x_ends) + half_width)
        if box is None:
            return
        dy, dx = box.y - star.y, box.x - star.x
        along = dx * spike.cos + dy * spike.sin
        across = dy * spike.cos - dx * spike.sin
        r = np.hypot(dy, dx)
        inside = ((along > 0.0) & (along <= reach) & (np.abs(across) <= half_width)
                  & (r >= self._r_in) & (r <= self._r_max))
        # Only the pixels of the strip: its box holds many more when the spike runs diagonally.
        out[box.rows, box.columns][inside] += (
            amplitude * self._band.ridge_at(np.maximum(along[inside], self._r_in))
            * np.exp(-0.5 * (across[inside] / sigma) ** 2)
            * (1.0 - join_weight(r[inside], self._r_in, self._r_out)))

    def _reach(self, curve: np.ndarray, amplitude: float, floor: float) -> float:
        """Radius in arcsec out to which a tabulated profile stays above ``floor``, 0 if nowhere."""
        above = amplitude * curve >= floor
        return float(self._radii[above].max()) if above.any() else 0.0

    def _box(self, shape: tuple[int, ...], y0: float, y1: float, x0: float, x1: float) -> _Box | None:
        """The pixels of the grid between these limits in arcsec, None without any."""
        pixel = self._pixel
        i0, i1 = max(0, int(np.floor(y0 / pixel))), min(shape[0], int(np.ceil(y1 / pixel)) + 1)
        j0, j1 = max(0, int(np.floor(x0 / pixel))), min(shape[1], int(np.ceil(x1 / pixel)) + 1)
        if i1 <= i0 or j1 <= j0:
            return None
        return _Box(slice(i0, i1), slice(j0, j1),
                    (np.arange(i0, i1, dtype=np.float64) * pixel)[:, None],
                    (np.arange(j0, j1, dtype=np.float64) * pixel)[None, :])


def render_far_field(
    shape: tuple[int, int],
    ys: np.ndarray,
    xs: np.ndarray,
    fluxes: np.ndarray,
    band: FarFieldBand,
    params: FarFieldParams,
    *,
    pixel_scale_arcsec: float,
    angles: np.ndarray,
    rel: np.ndarray,
    r_in: float,
    r_out: float,
    halo_jitter: np.ndarray | None = None,
    spike_jitter: np.ndarray | None = None,
    min_peak_e: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Draw the far field of stars given as plain arrays, with :class:`FarFieldPainter`.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the grid.
    ys, xs, fluxes, halo_jitter, spike_jitter, min_peak_e
        The fields of :class:`FarFieldStars`, in this order. The jitters are 1 by default, and one number as
        ``min_peak_e`` holds for all stars.
    band, params, pixel_scale_arcsec
        As for :class:`FarFieldPainter`.
    angles, rel : ndarray
        Directions and relative heights of the spikes, from :func:`spike_ridges`.
    r_in, r_out : float
        The join annulus in arcsec.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per pixel
    """
    n = len(fluxes)
    stars = FarFieldStars(
        ys, xs, fluxes,
        np.ones(n) if halo_jitter is None else np.asarray(halo_jitter, np.float64),
        np.ones(n) if spike_jitter is None else np.asarray(spike_jitter, np.float64),
        np.broadcast_to(np.asarray(min_peak_e, np.float64), (n,)))
    painter = FarFieldPainter(band, params, pixel_scale_arcsec=pixel_scale_arcsec, spikes=(angles, rel),
                              join=(r_in, r_out))
    return painter.paint(shape, stars)
