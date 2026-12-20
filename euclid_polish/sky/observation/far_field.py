"""Light of bright stars beyond the PSF stamp.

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
field (:func:`far_field_flux`), so a star keeps its flux.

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
    """Draw the far field of stars in one band.

    Each star is drawn only where it reaches ``min_peak_e``: the halo out to the radius where it falls below,
    and each spike as a strip out to its own limit. A star that reaches it nowhere is skipped.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the grid.
    ys, xs : ndarray, shape (N,)
        Positions in pixels of this grid, with whole numbers at pixel centers. They may lie outside.
    fluxes : ndarray, shape (N,), electrons
        Total flux of each star in this band.
    band : FarFieldBand
        The law of the band.
    params : FarFieldParams
        Reference pixel and largest radius.
    pixel_scale_arcsec : float
        Pixel side of the grid.
    angles, rel : ndarray
        Directions and relative heights of the spikes, from :func:`spike_ridges`.
    r_in, r_out : float
        The join annulus in arcsec.
    halo_jitter, spike_jitter : ndarray, shape (N,), optional
        Factors from :func:`draw_jitter`. Default 1.
    min_peak_e : float or ndarray, shape (N,), optional
        Faintest level to draw, in electrons per pixel.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per pixel
    """
    out = np.zeros(shape, np.float64)
    n = len(fluxes)
    if n == 0:
        return out.astype(np.float32)
    hj = np.ones(n) if halo_jitter is None else np.asarray(halo_jitter, np.float64)
    sj = np.ones(n) if spike_jitter is None else np.asarray(spike_jitter, np.float64)
    ps = float(pixel_scale_arcsec)
    area = (ps / params.pixel_scale_arcsec) ** 2
    sig = band.spike_sigma_arcsec
    r_max = params.r_max_arcsec
    rg = np.geomspace(r_in, r_max, 256)
    halo_g, ridge_g = band.halo_at(rg), band.ridge_at(rg)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    rel = np.asarray(rel, np.float64)
    h_max, w_max = (shape[0] - 1) * ps, (shape[1] - 1) * ps
    floor = np.broadcast_to(np.asarray(min_peak_e, np.float64), (n,))

    def reach(curve: np.ndarray, amp: float, lo: float) -> float:
        above = amp * curve >= lo
        return float(rg[above].max()) if above.any() else 0.0

    def box(y0: float, y1: float, x0: float, x1: float):
        i0, i1 = max(0, int(np.floor(y0 / ps))), min(shape[0], int(np.ceil(y1 / ps)) + 1)
        j0, j1 = max(0, int(np.floor(x0 / ps))), min(shape[1], int(np.ceil(x1 / ps)) + 1)
        if i1 <= i0 or j1 <= j0:
            return None
        return (slice(i0, i1), slice(j0, j1),
                (np.arange(i0, i1, dtype=np.float64) * ps)[:, None],
                (np.arange(j0, j1, dtype=np.float64) * ps)[None, :])

    for y, x, f, h, s, lo in zip(ys, xs, fluxes, hj, sj, floor, strict=True):
        scale = float(f) * area
        yo, xo = float(y) * ps, float(x) * ps
        # Brightest far-field pixel: at r_in, or at the nearest grid pixel of
        # a star off the grid (its halo there, or a ridge where its ray
        # enters the grid, widened by 3σ).
        near = np.hypot(max(0.0, -yo, yo - h_max), max(0.0, -xo, xo - w_max))
        if near > r_max:
            continue
        if near > r_in:
            peak = scale * float(band.halo_at(np.array([near]))[0]) * h
            for c, sn, rk in zip(cos_a, sin_a, rel, strict=True):
                t = _ray_entry(yo, xo, sn, c, h_max, w_max, 3.0 * sig)
                if t is not None:
                    peak = max(peak, scale * float(band.ridge_at(np.array([max(t, r_in)]))[0]) * s * rk)
        else:
            peak = scale * max(halo_g[0] * h, ridge_g[0] * s * rel.max())
        if not peak > lo:
            continue
        # Halo, inside the radius where it still reaches ``lo``.
        rh = reach(halo_g, scale * h, lo)
        b = box(yo - rh, yo + rh, xo - rh, xo + rh) if rh > 0.0 else None
        if b is not None:
            sy_, sx_, gy, gx = b
            r = np.hypot(gy - yo, gx - xo)
            m = (r >= r_in) & (r <= rh)
            if m.any():
                halo = scale * h * band.halo_at(np.maximum(r, r_in))
                out[sy_, sx_] += np.where(m, halo * (1.0 - join_weight(r, r_in, r_out)), 0.0)
        # Ridges, each along its own strip.
        for c, sn, rk in zip(cos_a, sin_a, rel, strict=True):
            rr = reach(ridge_g, scale * s * rk, lo)
            if rr <= 0.0:
                continue
            pad = 4.0 * sig
            ya, yb = yo + r_in * sn, yo + rr * sn
            xa, xb = xo + r_in * c, xo + rr * c
            b = box(min(ya, yb) - pad, max(ya, yb) + pad, min(xa, xb) - pad, max(xa, xb) + pad)
            if b is None:
                continue
            sy_, sx_, gy, gx = b
            dy, dx = gy - yo, gx - xo
            along = dx * c + dy * sn
            perp = dy * c - dx * sn
            r = np.hypot(dy, dx)
            m = (along > 0.0) & (along <= rr) & (np.abs(perp) <= pad) & (r >= r_in) & (r <= r_max)
            if m.any():
                out[sy_, sx_] += np.where(
                    m, scale * s * rk * band.ridge_at(np.maximum(along, r_in))
                    * np.exp(-0.5 * (perp / sig) ** 2) * (1.0 - join_weight(r, r_in, r_out)), 0.0)
    return out.astype(np.float32)
