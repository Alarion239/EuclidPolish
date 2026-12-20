"""The window that goes over a patch before its Fourier transform."""

from __future__ import annotations

import numpy as np


def round_hann(window: int) -> np.ndarray:
    """A Hann window that depends on the distance from the center only, so that it favors no direction.

    Parameters
    ----------
    window : int
        Side of the patch in pixels.

    Returns
    -------
    ndarray, shape (window, window), float64
        Near one in the middle and zero from a distance of ``window / 2`` on.
    """
    yy, xx = np.mgrid[0:window, 0:window]
    rr = np.hypot(yy - (window - 1) / 2.0, xx - (window - 1) / 2.0)
    return np.where(rr < window / 2.0, 0.5 * (1.0 + np.cos(np.pi * rr / (window / 2.0))), 0.0)
