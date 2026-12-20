"""The fitted windows of the catalogs and the bin edges of every histogram and cube."""

from __future__ import annotations

import numpy as np

COSMOS_FIT_MAG_MIN = 18.0
COSMOS_FIT_MAG_MAX = 27.25
COSMOS_FIT_Z_MIN = 0.05
COSMOS_FIT_Z_MAX = 5.5
COSMOS_AREA_ARCMIN2 = 0.54 * 3600.0

LF_Z_EDGES = np.linspace(COSMOS_FIT_Z_MIN, COSMOS_FIT_Z_MAX, 45)
LF_MAG_EDGES = np.arange(
    COSMOS_FIT_MAG_MIN, COSMOS_FIT_MAG_MAX + 1e-9, 0.25,
)
LATENT_Z_EDGES = np.linspace(COSMOS_FIT_Z_MIN, COSMOS_FIT_Z_MAX, 56)
LATENT_MAG_EDGES = np.arange(18.0, 30.0001, 0.20)
LATENT_LOG_RE_EDGES = np.arange(-2.40, 0.801, 0.08)
EUCLID_MAG_EDGES = np.arange(20.0, 28.0001, 0.25)
EUCLID_LOG_RE_EDGES = np.arange(np.log10(0.075), np.log10(1.5001), 0.10)
TNG_DRAW_VIS_MAG_EDGES = np.arange(18.0, 30.0001, 0.20)
BRIGHT_TRANSFER_MAG_MAX = 24.0
