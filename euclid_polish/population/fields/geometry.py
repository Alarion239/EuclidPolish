"""Geometry of the image fields whose pixel statistics are compared."""

from __future__ import annotations

import numpy as np

from euclid_polish.config import Config

BANDS = ("VIS", "Y_E", "J_E", "H_E")
TILE_SIZE = 256
ANALYSIS_SIZE = 255
PIXEL_SCALE_ARCSEC = float(Config.VIS_PIXEL_SCALE_ARCSEC)
FIELD_AREA_ARCMIN2 = (TILE_SIZE * PIXEL_SCALE_ARCSEC / 60.0) ** 2


def _center_crop(array: np.ndarray, size: int) -> np.ndarray:
    y0 = max(0, (array.shape[0] - size) // 2)
    x0 = max(0, (array.shape[1] - size) // 2)
    return array[y0:y0 + size, x0:x0 + size]


def normalized_field(field: np.ndarray) -> np.ndarray:
    data = np.asarray(field, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"expected H×W×4 field, got shape {data.shape}")
    if data.shape[-1] != len(BANDS) and data.shape[0] == len(BANDS):
        data = np.moveaxis(data, 0, -1)
    if data.shape[-1] != len(BANDS):
        raise ValueError(f"expected four bands, got shape {data.shape}")
    return _center_crop(data, ANALYSIS_SIZE)
