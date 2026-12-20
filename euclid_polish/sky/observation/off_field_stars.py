"""Bright stars around and inside a field, at the counts of the DR1 Wide survey."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from euclid_polish.sky.observation.far_field import PARAMS_PATH, FarFieldBand, FarFieldParams


@dataclass(frozen=True)
class OffFieldPrior:
    """Bright stars in the sky: their counts and their colors, measured on DR1 Wide.

    Parameters
    ----------
    mag_lo, mag_hi : ndarray, shape (B,)
        Edges of the bins in VIS magnitude.
    density_deg2 : ndarray, shape (B,)
        Stars per square degree in each bin.
    colour_bands : tuple of str
        Bands of the color table.
    colour_ratios : ndarray, shape (S, len(colour_bands))
        Electrons in these bands over electrons in VIS, one row per measured star.
    """

    mag_lo: np.ndarray          # bin edges (VIS)
    mag_hi: np.ndarray
    density_deg2: np.ndarray    # stars per deg² in each bin
    colour_bands: tuple[str, ...]
    colour_ratios: np.ndarray   # (n_stars, len(colour_bands)) electrons / VIS electrons

    @classmethod
    def from_payload(cls, payload: dict) -> OffFieldPrior:
        """Read the ``off_field`` and ``star_counts`` blocks of ``bright_star_params.json``."""
        off, counts = payload["off_field"], payload["star_counts"]
        edges = np.asarray(counts["mag_edges"], np.float64)
        dens = np.asarray(counts["density_deg2_mag"], np.float64) * np.diff(edges)
        use = (edges[:-1] >= float(off["mag_min"]) - 1e-9) & (edges[1:] <= float(off["mag_max"]) + 1e-9)
        return cls(mag_lo=edges[:-1][use], mag_hi=edges[1:][use], density_deg2=dens[use],
                   colour_bands=tuple(off["colour_ratio_bands"]),
                   colour_ratios=np.asarray(off["colour_ratios"], np.float64))


@lru_cache(maxsize=4)
def load_off_field_prior(path: str = PARAMS_PATH) -> OffFieldPrior:
    """The bright-star counts of a file, by default the measured ones. Cached by path."""
    with open(path, encoding="utf-8") as fh:
        return OffFieldPrior.from_payload(json.load(fh))


def ridge_reach_arcsec(band: FarFieldBand, params: FarFieldParams, flux_e: float,
                       threshold_e: float) -> float:
    """Largest distance at which a star can still matter.

    Parameters
    ----------
    band : FarFieldBand
        The law of the band.
    params : FarFieldParams
        Scatter of the spikes and largest radius.
    flux_e : float
        Flux of the star in electrons.
    threshold_e : float
        Level that matters, in electrons per reference pixel.

    Returns
    -------
    float
        Distance in arcsec where the brightest possible spike, of relative height 2 and 2 sigma above the
        mean, falls below the level. At most ``params.r_max_arcsec``, and 0 if no spike reaches the level.
    """
    r = np.geomspace(0.5, params.r_max_arcsec, 2000)
    boost = 2.0 * np.exp(2.0 * params.spike_jitter_ln)
    above = flux_e * boost * band.ridge_at(r) >= threshold_e
    return float(r[above].max()) if above.any() else 0.0


def draw_off_field_stars(
    rng: np.random.Generator,
    prior: OffFieldPrior,
    reach_arcsec: np.ndarray,
    field_shape: tuple[int, int],
    pixel_scale_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw the stars outside a field whose light can reach into it.

    Each magnitude bin has a Poisson number of stars in the frame between the field and its reach. Positions
    and magnitudes are uniform.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random source.
    prior : OffFieldPrior
        Counts and colors.
    reach_arcsec : ndarray, shape (B,)
        How far beyond the edge the stars of each bin matter, see :func:`ridge_reach_arcsec`.
    field_shape : tuple of int
        ``(H, W)`` of the grid.
    pixel_scale_arcsec : float
        Its pixel side.

    Returns
    -------
    ys, xs : ndarray, shape (N,)
        Positions in pixels of the grid, all outside the field.
    magnitudes : ndarray, shape (N,)
        VIS magnitudes.
    colours : ndarray of int, shape (N,)
        Row of ``prior.colour_ratios`` for each star.
    """
    H, W = field_shape
    hh, hw = 0.5 * H * pixel_scale_arcsec, 0.5 * W * pixel_scale_arcsec
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    ys, xs, mags = [], [], []
    for lo, hi, dens, reach in zip(prior.mag_lo, prior.mag_hi, prior.density_deg2,
                                   reach_arcsec, strict=True):
        if reach <= 0.0 or dens <= 0.0:
            continue
        oy, ox = hh + reach, hw + reach
        ring_deg2 = (4.0 * oy * ox - 4.0 * hh * hw) / 3600.0 ** 2
        n = int(rng.poisson(dens * ring_deg2))
        got = 0
        while got < n:
            py = rng.uniform(-oy, oy, size=2 * (n - got) + 8)
            px = rng.uniform(-ox, ox, size=py.size)
            ok = (np.abs(py) >= hh) | (np.abs(px) >= hw)
            take = np.flatnonzero(ok)[: n - got]
            ys.extend(cy + py[take] / pixel_scale_arcsec)
            xs.extend(cx + px[take] / pixel_scale_arcsec)
            got += take.size
        mags.extend(rng.uniform(lo, hi, size=n))
    k = len(mags)
    colours = rng.integers(0, len(prior.colour_ratios), size=k)
    return (np.asarray(ys, np.float64), np.asarray(xs, np.float64),
            np.asarray(mags, np.float64), colours)


def draw_infield_bright_magnitudes(rng: np.random.Generator, prior: OffFieldPrior,
                                   mag_min: float, mag_max: float,
                                   area_deg2: float) -> np.ndarray:
    """Draw the stars in a field that are brighter than the usual stellar law.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random source.
    prior : OffFieldPrior
        Counts per magnitude bin.
    mag_min, mag_max : float
        Range in VIS magnitude, ``mag_min <= m < mag_max``.
    area_deg2 : float
        Area of the field in square degrees.

    Returns
    -------
    ndarray
        One VIS magnitude per star. The number is Poisson in every bin.
    """
    if not mag_min < mag_max:
        return np.zeros(0)
    mags = []
    for lo, hi, dens in zip(prior.mag_lo, prior.mag_hi, prior.density_deg2, strict=True):
        a, b = max(lo, mag_min), min(hi, mag_max)
        if b <= a or dens <= 0.0:
            continue
        n = int(rng.poisson(dens * (b - a) / (hi - lo) * area_deg2))
        mags.extend(rng.uniform(a, b, size=n))
    return np.asarray(mags, np.float64)
