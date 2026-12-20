"""What Euclid would see of an image: the core of the PSF and the noise of block means."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from euclid_polish.config import BandConfig
from euclid_polish.sky.observation.noise import dithered_unit_noise

#: Side of the core of the PSF that is used, HR pixels: 2.05 arcsec, with about 94% of the light in VIS and
#: 99.9% in NISP.
CORE_KERNEL_PX = 41


def block_noise_factors(band: BandConfig, scales: Sequence[int], *,
                        size: int = 512, seed: int = 0) -> tuple[float, ...]:
    """Return the noise of block means relative to the noise level of a pixel.

    Parameters
    ----------
    band : Band
        Its detector pixel sets how the noise is correlated.
    scales : sequence of int
        Sides of the square blocks, LR pixels.
    size : int
        Side of the simulated noise field that the factors are measured on.
    seed : int
        Seed of that field.

    Returns
    -------
    tuple of float
        One factor per block size. The one of a single pixel is
        :func:`~euclid_polish.sky.observation.noise.pixel_scatter_factor`.
    """
    unit = dithered_unit_noise((int(size), int(size)), band, np.random.default_rng(seed))
    out = []
    for s in scales:
        s = int(s)
        h = (int(size) // s) * s
        blocks = unit[:h, :h].reshape(h // s, s, h // s, s).mean(axis=(1, 3))
        out.append(float(np.std(blocks)))
    return tuple(out)


def core_kernel(psf: np.ndarray, size: int = CORE_KERNEL_PX) -> np.ndarray:
    """Return the central ``size x size`` pixels of a PSF, with unit sum. ``size`` must be odd."""
    data = np.asarray(psf, np.float64)
    size = int(size)
    if size % 2 == 0:
        raise ValueError(f"the kernel side must be odd, got {size}")
    if data.ndim != 2 or min(data.shape) < size:
        raise ValueError(f"PSF stamp {data.shape} is smaller than the {size}-px core")
    cy, cx = data.shape[0] // 2, data.shape[1] // 2
    half = size // 2
    core = data[cy - half:cy + half + 1, cx - half:cx + half + 1]
    total = float(core.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("the PSF core has no positive flux")
    return core / total
