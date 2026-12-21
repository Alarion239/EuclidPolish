"""Cropping of pixel stamps."""

from __future__ import annotations

import numpy as np


def crop_stamp(plane, *, cx: float, cy: float, m: int):
    """Crop an m×m stamp from a 2-D ``plane`` centered at (cx, cy) pixel coords."""
    x0 = int(round(cx)) - m // 2
    y0 = int(round(cy)) - m // 2
    return np.asarray(plane)[y0:y0 + m, x0:x0 + m]
