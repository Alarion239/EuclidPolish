"""Moving images between the low-resolution and the super-resolved pixel grid."""

from __future__ import annotations

import numpy as np

#: Written to the ``metrics_version`` column of an evaluation manifest. It goes
#: up whenever ``psnr_lr_hr`` changes meaning, so old and new values are never
#: mixed. Version 1 (an absent or blank column) compared a low-resolution image
#: ``factor**2`` times too bright with the truth; version 2 uses
#: :func:`lr_on_sr_grid`.
METRICS_VERSION = 2


def lr_on_sr_grid(lr: np.ndarray, factor: int) -> np.ndarray:
    """Put a low-resolution image on the finer super-resolved grid, keeping its flux.

    Each low-resolution pixel covers ``factor**2`` fine pixels and its electrons
    are shared equally between them. Repeating the pixels alone would leave every
    fine pixel ``factor**2`` times too bright next to an image that is in
    electrons per fine pixel.

    Parameters
    ----------
    lr : ndarray, shape (H, W) or (H, W, C), electrons per low-resolution pixel
        The low-resolution image.
    factor : int
        Fine pixels per low-resolution pixel along one axis.

    Returns
    -------
    ndarray, shape (factor*H, factor*W) or (factor*H, factor*W, C), electrons per fine pixel
        Float32 image with the same total flux as ``lr``.
    """
    image = np.asarray(lr, dtype=np.float32)
    if image.ndim not in (2, 3):
        raise ValueError(f"lr must be (H, W) or (H, W, C), got shape {image.shape}")
    if isinstance(factor, bool) or int(factor) != factor or factor < 1:
        raise ValueError(f"factor must be a positive integer, got {factor!r}")
    factor = int(factor)
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1) / np.float32(factor**2)
