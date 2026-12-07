"""Smooth extended light for live training (``smooth_light_prob``).

Generated scenes hold no smooth light on scales beyond a few arcsec, so a
network trained on them learns that such light is not real and removes it:
285 deletes ~35% of a uniform 3 sigma pedestal on real sky (~97% on white
noise) and 62% of an exponential disk with r_e 8" at 3 sigma, which is what
cuts dark holes into the disks of big galaxies on real sky (2026-12-07,
``output/smooth_light``). This module draws a piece of a large, smooth
Sersic galaxy for the clean field; the live forward model observes it like
the rest of the scene and it stays in the truth.
"""
from __future__ import annotations

import numpy as np

from euclid_polish.config import Config
from euclid_polish.sky.observation.noise import background_sigma_e


#: The field centre lies within this many r_e (elliptical radius) of the
#: galaxy centre, so the level drawn there is a plausible isophote.
MAX_CENTRE_RE = 2.5
MAX_CENTRE_TRIES = 50


def _radius(y, x, cy, cx, theta, q):
    """Elliptical radius (HR px), softened by 1 px at the centre."""
    dy, dx = y - cy, x - cx
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = (-dx * np.sin(theta) + dy * np.cos(theta)) / q
    return np.sqrt(u * u + v * v + 1.0)


def sersic_b(n: float) -> float:
    """b_n of the Sersic profile (Ciotti & Bertin 1999 expansion)."""
    return 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n * n)


def field_colour(field: np.ndarray) -> np.ndarray | None:
    """e- ratios of each band to VIS over the scene's own light, or ``None``
    when the scene has too little VIS light for a usable colour."""
    tot = np.asarray(field, np.float64).sum(axis=(0, 1))
    if not np.all(np.isfinite(tot)) or tot[0] <= 0.0:
        return None
    ratio = tot / tot[0]
    if np.any(ratio <= 0.01) or np.any(ratio > 10.0):
        return None
    return ratio


def smooth_light(shape: tuple[int, int], rng: np.random.Generator, *,
                 pixel_scale_arcsec: float = Config.DEFAULT_PIXEL_SCALE,
                 scale: int = Config.DEFAULT_REBIN_FACTOR,
                 colour: np.ndarray | None = None) -> np.ndarray:
    """A ``(h, w, 4)`` e- map (HR grid) of one smooth Sersic galaxy.

    The draw: r_e ~ LogU(``TRAIN_SMOOTH_LIGHT_RE_ARCSEC``), n ~ U(``..._SERSIC_N``),
    axis ratio ~ U(``..._AXIS_RATIO``), random position angle, the centre
    uniform within one r_e of the field on each axis (redrawn until the field
    centre lies within ``MAX_CENTRE_RE`` r_e of it), and the VIS level at
    the field centre ~ LogU(``..._LEVEL_SIGMA``) times the VIS LR pixel noise.
    The other bands take ``colour`` (e- ratios to VIS; default
    ``TRAIN_SMOOTH_LIGHT_COLOUR``) times 10^(-0.4 dm), dm ~ N(0, jitter) in
    common plus N(0, jitter / 2) per band.
    """
    h, w = int(shape[0]), int(shape[1])
    lo, hi = Config.TRAIN_SMOOTH_LIGHT_RE_ARCSEC
    re = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) / pixel_scale_arcsec   # HR px
    n = float(rng.uniform(*Config.TRAIN_SMOOTH_LIGHT_SERSIC_N))
    q = float(rng.uniform(*Config.TRAIN_SMOOTH_LIGHT_AXIS_RATIO))
    theta = float(rng.uniform(0.0, np.pi))
    cy = cx = 0.0
    for _ in range(MAX_CENTRE_TRIES):   # the field centre within MAX_CENTRE_RE r_e
        cy = (h - 1) / 2.0 + float(rng.uniform(-1.0, 1.0)) * (h / 2.0 + re)
        cx = (w - 1) / 2.0 + float(rng.uniform(-1.0, 1.0)) * (w / 2.0 + re)
        if _radius((h - 1) / 2.0, (w - 1) / 2.0, cy, cx, theta, q) <= MAX_CENTRE_RE * re:
            break
    else:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    lo, hi = Config.TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA
    level = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    jitter = float(Config.TRAIN_SMOOTH_LIGHT_COLOUR_JITTER_MAG)
    dm = rng.normal(0.0, jitter) + rng.normal(0.0, jitter / 2.0, 4)
    dm[0] = 0.0
    base = np.asarray(colour if colour is not None else Config.TRAIN_SMOOTH_LIGHT_COLOUR, np.float64)
    ratio = base * 10.0 ** (-0.4 * dm)

    b = sersic_b(n)
    y, x = np.mgrid[:h, :w].astype(np.float64)
    # Relative to the field centre; with that centre within MAX_CENTRE_RE r_e
    # the core is at most ~1.6e4 times the field-centre level (n = 4).
    expo = -b * ((_radius(y, x, cy, cx, theta, q) / re) ** (1.0 / n)
                 - (_radius((h - 1) / 2.0, (w - 1) / 2.0, cy, cx, theta, q) / re) ** (1.0 / n))
    prof = np.exp(np.minimum(expo, 30.0))
    vis_hr = level * background_sigma_e(Config.BANDS[0]) / float(scale * scale)
    return (prof[..., None] * (vis_hr * ratio)[None, None, :]).astype(np.float32)
