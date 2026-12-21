"""The four-band Euclid input ``(4, H, W)`` on disk and the unit of its planes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.io import fits_values
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero
from euclid_polish_lab.catalog import downloaded_fits


def read_band_cube(path: Path) -> tuple[np.ndarray, fits.Header] | None:
    """The saved input as ``(H, W, 4)`` float32 with its header, or None when ``path`` holds no such cube."""
    if not downloaded_fits.is_readable_fits(path):
        return None
    with fits.open(path, memmap=False) as hdul:
        primary = fits_values.image_hdu(hdul)
        data = np.asarray(primary.data, np.float32)
        header = primary.header.copy()
    if data.ndim != 3 or data.shape[0] != len(Config.LR_INPUT_BAND_NAMES):
        return None
    return np.moveaxis(data, 0, -1), header


def in_electrons(plane: np.ndarray, header: fits.Header, band_name: str) -> np.ndarray:
    """A plane of an archive cutout (ADU/s) in electrons of the stack, by the MAGZERO of its header."""
    magzero = header_magzero(header, source=f"{band_name} tile")
    return plane * adu_per_s_to_electrons_factor(magzero, Config.get_band(band_name))
