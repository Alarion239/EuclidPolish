"""Four-band cutouts at a list of positions."""

from __future__ import annotations

import concurrent.futures
import os
import tempfile
from collections import Counter
from collections.abc import Sequence

from euclid_polish.config import Config
from euclid_polish.observability.reporter import Reporter
from euclid_polish.settings import ContextThreadPool
from euclid_polish_lab.catalog.downloader import fetch_cutout_at
from euclid_polish_lab.catalog.sky_fields.bundles import SkyPosition, bundle_path, write_bundle

__all__ = ["download_four_band", "download_position"]


def download_position(position: SkyPosition, vis_pixels: int, output_dir: str) -> tuple[str, str]:
    """Download one position, unless its file is there already.

    The file is written only with all four bands: a reader of the records needs every band of a position.

    Returns
    -------
    status : str
        ``"written"``, ``"cached"`` or ``"failed"``.
    error : str
        The band that failed and why; empty otherwise.
    """
    target = bundle_path(output_dir, position.id)
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        return "cached", ""
    with tempfile.TemporaryDirectory(
            prefix=f"euclid_sky_{position.id:04d}_", ignore_cleanup_errors=True) as folder:
        band_files = {}
        for band_name in Config.LR_INPUT_BAND_NAMES:
            band_files[band_name] = os.path.join(folder, f"{band_name}.fits")
            ok, error = fetch_cutout_at(
                ra=position.ra, dec=position.dec, band_name=band_name,
                output_file=band_files[band_name], cutout_size_vis_pixels=vis_pixels)
            if not ok:
                return "failed", f"{band_name}: {error}"
        write_bundle(target, position, vis_pixels=vis_pixels, band_files=band_files)
    return "written", ""


def download_four_band(
    positions: Sequence[SkyPosition], *, vis_pixels: int, output_dir: str, workers: int, reporter: Reporter,
) -> Counter[str]:
    """Download every position with ``workers`` threads; a failed one is reported and left out.

    Returns
    -------
    collections.Counter
        Number of positions that are ``"written"``, ``"cached"`` and ``"failed"``.
    """
    outcomes: Counter[str] = Counter()
    with ContextThreadPool(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(download_position, position, vis_pixels, output_dir): position.id
                   for position in positions}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            position_id = futures[future]
            reporter.set_step(done, len(positions), f"sky_{position_id:04d}")
            try:
                status, error = future.result()
            except Exception as exc:  # one broken file must not end the other downloads
                status = "failed"
                reporter.warn(f"position {position_id} crashed: {type(exc).__name__}: {exc}")
            else:
                if error:
                    reporter.warn(f"position {position_id} failed: {error}")
            outcomes[status] += 1
    return outcomes
