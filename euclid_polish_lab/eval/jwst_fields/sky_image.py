"""An image of the sky as the pair and NEXUS code passes it on: pixels, FITS header and celestial WCS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish_lab.eval.real_tiles import fits_images

#: ``progress(done, total, what happens now)``, the report of a long download or inference.
Progress = Callable[[int, int, str], None]


def no_progress(done: int, total: int, label: str) -> None:
    """The :data:`Progress` of a caller that asks for no report."""


@dataclass(frozen=True)
class SkyImage:
    """Pixels ``(H, W)`` with the header and the celestial WCS that describe them."""

    data: np.ndarray
    header: fits.Header
    wcs: WCS
    hdu_name: str = "PRIMARY"

    @classmethod
    def read(cls, path: Path) -> SkyImage:
        """The first 2-D image with a celestial WCS in ``path``; ValueError when there is none."""
        return cls(*fits_images.find_image(path))

    def write(self, path: Path) -> None:
        fits.PrimaryHDU(data=self.data, header=self.header).writeto(
            path, overwrite=True, output_verify="silentfix")

    def metadata(self) -> dict[str, Any]:
        """The pixel facts that a manifest records of this image."""
        return fits_images.pixel_metadata(self.data, self.wcs, self.header)
