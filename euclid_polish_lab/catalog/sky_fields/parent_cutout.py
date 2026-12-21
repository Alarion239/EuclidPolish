"""One cutout of a known mosaic, downloaded again when the archive sends a broken one."""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from euclid_polish.config import Config
from euclid_polish_lab.catalog.downloader import DownloadConfig, download_one_cutout

__all__ = ["RETRY_DELAYS_SECONDS", "containing_radius_deg", "cutout_side_arcsec", "download_parent_cutout"]

#: Waits between the attempts, so there is one attempt more than there are waits.
RETRY_DELAYS_SECONDS = (2.0, 5.0)


def cutout_side_arcsec(vis_pixels: int) -> float:
    """Side on the sky of a cutout whose size is given in VIS pixels."""
    return int(vis_pixels) * Config.BAND_VIS.pixel_scale_lr_arcsec


def containing_radius_deg(vis_pixels: int) -> float:
    """Radius of the circle through the corners of such a cutout, in degrees."""
    return math.sqrt(2.0) * (cutout_side_arcsec(vis_pixels) / 2.0 / 3600.0)


def download_parent_cutout[T](
    ra: float, dec: float, band_name: str, vis_pixels: int, parent: Mapping[str, Any], output_path: str,
    read: Callable[[str], T],
) -> T:
    """Download a cutout of ``parent`` to ``output_path`` and return what ``read`` finds in it.

    Parameters
    ----------
    ra, dec : float
        Center in degrees.
    band_name : str
        Band of the mosaic.
    vis_pixels : int
        Side of the cutout in VIS pixels.
    parent : mapping
        The mosaic, from :func:`.mosaics.covering_mosaics`.
    output_path : str
        File to write.
    read : callable
        Reads the file; a ValueError means that it cannot be used.

    Raises
    ------
    RuntimeError
        If every attempt fails. The text gives the last reason.
    """
    config = DownloadConfig.for_band(
        band_name, cutout_size_vis_pixels=int(vis_pixels), saturation_core_size=0)
    radius_arcmin = (cutout_side_arcsec(vis_pixels) / 2.0) / 60.0
    attempts = len(RETRY_DELAYS_SECONDS) + 1
    reason = f"{band_name} parent cutout download failed"
    for attempt in range(attempts):
        if attempt:
            time.sleep(RETRY_DELAYS_SECONDS[attempt - 1])
        # A failed request can leave part of a file, which must not pass for the next answer.
        with contextlib.suppress(OSError):
            os.remove(output_path)
        if download_one_cutout(float(ra), float(dec), config, radius_arcmin, output_path, dict(parent)):
            try:
                return read(output_path)
            except ValueError as exc:
                reason = str(exc)
    raise RuntimeError(f"{reason} after {attempts} attempts")
