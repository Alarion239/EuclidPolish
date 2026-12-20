"""Geometry of the image fields whose pixel statistics are compared."""

from __future__ import annotations

import numpy as np

from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID

BANDS = EUCLID.band_names
TILE_SIZE = 256
#: The analysis uses an odd number of pixels, so that the frequency grid of the transform is symmetric.
ANALYSIS_SIZE = 255
PIXEL_SCALE_ARCSEC = float(Config.VIS_PIXEL_SCALE_ARCSEC)
FIELD_AREA_ARCMIN2 = (TILE_SIZE * PIXEL_SCALE_ARCSEC / 60.0) ** 2


def normalized_field(field: np.ndarray) -> np.ndarray:
    """The central part of a field that is analyzed, with the bands on the last axis.

    Parameters
    ----------
    field : numpy.ndarray
        Pixels with the four bands on the last axis, or on the first one as in a FITS cube.
    """
    data = np.asarray(field, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"expected H×W×4 field, got shape {data.shape}")
    if data.shape[-1] != len(BANDS) and data.shape[0] == len(BANDS):
        data = np.moveaxis(data, 0, -1)
    if data.shape[-1] != len(BANDS):
        raise ValueError(f"expected four bands, got shape {data.shape}")
    top, left = (max(0, (size - ANALYSIS_SIZE) // 2) for size in data.shape[:2])
    return data[top:top + ANALYSIS_SIZE, left:left + ANALYSIS_SIZE]
