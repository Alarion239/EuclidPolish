"""Inference-side flux scaling for bright cores (2026-10-17 prototype on
member_227, ``project_bright_regime_extrapolation``).

Deconvolution is linear in flux at high S/N, so ``SR_s(x) = s·f(x/s)`` is a
valid estimate there; with ``s`` ≫ 1 a bright nucleus enters the network at a
brightness it was trained on. The blank (zero) input pixels are first filled
from their nearest measured pixel in the same band; otherwise the zeros stay
zeros after scaling and the hole survives. ``SR_s`` replaces the plain output
only around the brightest pixels, through a smooth weight, so the output
elsewhere is bit-identical to the plain run.

Weight: ``r`` = max over bands of filled/T (T = 5e4 e⁻ VIS, 5e3 e⁻ NISP), the
weight rises linearly in log r from 0 at r = ½ to 1 at r = 2, is Gaussian-
smoothed (σ = 3 LR px), multiplied by 1.5 and clipped to [0, 1].
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

#: Electrons (0.1" stack) per band where the blend reaches r = 1 (VIS, Y, J, H).
THRESHOLDS_E = (5e4, 5e3, 5e3, 5e3)
WEIGHT_SIGMA_PX = 3.0
WEIGHT_GAIN = 1.5


def fill_blanks(lr: np.ndarray) -> np.ndarray:
    """``lr`` with each band's blank (zero or non-finite) pixels set to the
    nearest measured pixel of that band."""
    out = np.array(lr, np.float32, copy=True)
    for b in range(out.shape[-1]):
        band = out[..., b]
        blank = ~np.isfinite(band) | (band == 0.0)
        if not blank.any() or blank.all():
            continue
        idx = ndimage.distance_transform_edt(blank, return_distances=False, return_indices=True)
        out[..., b] = band[tuple(idx)]
    return out


def blend_weight(filled: np.ndarray, thresholds=THRESHOLDS_E) -> np.ndarray:
    """LR-grid weight in [0, 1] of the scaled output."""
    r = np.max(np.maximum(filled, 0.0) / np.asarray(thresholds, np.float32), axis=-1)
    with np.errstate(divide="ignore"):
        w = np.clip((np.log2(np.maximum(r, 1e-30)) + 1.0) / 2.0, 0.0, 1.0)
    w = ndimage.gaussian_filter(w.astype(np.float64), WEIGHT_SIGMA_PX) * WEIGHT_GAIN
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def scale_blend(sr_fn: Callable[[np.ndarray], np.ndarray], lr_input: np.ndarray, scale: float,
                *, plain: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(blended SR, LR weight)``: ``plain`` (``sr_fn(lr_input)`` when not
    given) blended with ``scale · sr_fn(fill_blanks(lr_input) / scale)``."""
    if plain is None:
        plain = np.asarray(sr_fn(lr_input), np.float32)
    filled = fill_blanks(lr_input)
    w = blend_weight(filled)
    if not w.any():
        return plain, w
    scaled = np.float32(scale) * np.asarray(sr_fn(filled / np.float32(scale)), np.float32)
    f = plain.shape[0] // lr_input.shape[0]
    w_sr = np.repeat(np.repeat(w, f, axis=0), f, axis=1)[..., None]
    out = np.where(w_sr > 0.0, (1.0 - w_sr) * plain + w_sr * scaled, plain)
    return out.astype(np.float32), w
