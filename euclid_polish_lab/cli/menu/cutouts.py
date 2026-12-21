"""The cutouts of the catalog's stars: download, check and figures."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from questionary import checkbox, confirm
from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.io.fits_values import read_image
from euclid_polish.visualization import BaseVisualizer
from euclid_polish_lab.catalog import CatalogObject, DownloadConfig, EuclidCatalog, FitsValidator
from euclid_polish_lab.cli.menu.archive import ArchiveSession
from euclid_polish_lab.cli.menu.prompts import (
    StopAction,
    ask,
    ask_band,
    ask_star_folder,
    parsed,
    report_failure,
)
from euclid_polish_lab.cli.menu.star_catalog import catalog_path, offer_query
from euclid_polish_lab.cli.utils import print_header, print_success

#: Most damaged files that a check lists by name.
_LISTED_FILES = 10


def _cutout_folder(folder: str, band: str) -> str:
    return Config.cutout_dir_for_band(band, root=os.path.join(folder, Config.CUTOUTS_SUBDIR))


# --- download ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Request:
    """What to download: one field on the sky for every star, in each band on the pixels of its mosaics."""

    folder: str
    bands: tuple[str, ...]
    vis_pixels: int
    workers: int

    @property
    def arcsec(self) -> float:
        return self.vis_pixels * Config.BAND_VIS.pixel_scale_lr_arcsec

    def pixels(self, band: str) -> int:
        return Config.get_band(band).cutout_size_for_arcsec(self.arcsec)


def download(session: ArchiveSession) -> None:
    """Download the cutouts that the stars of the catalog do not have yet."""
    folder = ask_star_folder()
    path = catalog_path(folder)
    if not os.path.exists(path):
        print(f"\n✗ Catalog not found at {path}")
        offer_query(session)
        return
    request = _ask_request(folder)
    if request is None:
        return
    stars = CatalogObject.read(path)
    if not _show_pending(request, stars):
        print_success("Nothing to download — every selected band has all stars accounted for "
                      "at this field size")
        return
    if not confirm(f"\nDownload cutouts for selected bands ({', '.join(request.bands)}, "
                   f"{request.arcsec:.2f}\" field, {request.workers} parallel/band)?", default=True).ask():
        return
    with report_failure("Download"):
        _show_results(request, _download_bands(request, stars))


def _ask_request(folder: str) -> _Request | None:
    bands = checkbox("Select bands to download (space to toggle, enter to confirm):", choices=[
        {"name": f"{band.name}  ({band.archive_instrument}"
                 + (f"/{band.archive_filter}" if band.archive_filter else "")
                 + f", {band.pixel_scale_lr_arcsec}\"/pix)",
         "value": band.name, "checked": True} for band in Config.BANDS]).ask()
    if not bands:
        print("\n(no bands selected — aborting)")
        return None
    size = parsed(int, ask("Enter cutout size in VIS pixels (0.10\"/pix; default {}): ",
                           Config.DEFAULT_CUTOUT_SIZE), "Invalid cutout size: must be an integer")
    request = _Request(folder, tuple(bands), size, DownloadConfig.max_workers)
    print(f"  → angular field side = {request.arcsec:.2f}\"")
    print("  → native pixel counts: " + ", ".join(f"{band}={request.pixels(band)}" for band in bands))
    return _Request(folder, request.bands, size, _ask_workers(request.workers))


def _ask_workers(default: int) -> int:
    answer = ask("Parallel workers per band (default {}, ESA fair-use ~8): ", default)
    try:
        return int(answer)
    except ValueError:
        print(f"  ⚠️  Invalid workers value, using default ({default})")
        return default


def _show_pending(request: _Request, stars: list[CatalogObject]) -> bool:
    """List the state of every band, and return whether any has something to download."""
    print(f"\n📊 Catalog: {len(stars)} stars  |  field = {request.arcsec:.2f}\" "
          f"(= {request.vis_pixels} VIS px)")
    any_pending = False
    for band in request.bands:
        size = request.pixels(band)
        valid = sum(star.is_valid(size, band=band) for star in stars)
        corrupted = sum(star.is_corrupted(size, band=band) for star in stars)
        failed = sum(star.is_download_failed(size, band=band) for star in stars)
        pending = len(stars) - valid - corrupted - failed
        print(f"  {band:5s}  native_size={size:4d}  valid={valid:5d}  corrupted={corrupted:3d}  "
              f"failed={failed:3d}  pending={'—' if pending <= 0 else f'{pending} to fetch'}")
        any_pending = any_pending or pending > 0
    return any_pending


def _download_bands(request: _Request, stars: list[CatalogObject]) -> dict[str, dict[str, Any]]:
    """Download band after band; every band notes its results in ``stars``."""
    client = EuclidCatalog.anonymous()
    results = {}
    for band in request.bands:
        print(f"\n=== {band}  (native_size = {request.pixels(band)}) ===")
        config = DownloadConfig.for_band(band, cutout_size_vis_pixels=request.vis_pixels,
                                         max_workers=request.workers)
        result = results[band] = client.download_cutouts(stars, request.folder, config, show_progress=True)
        print(f"  → downloaded {result['downloaded']}, valid={result['valid']}, "
              f"corrupted={result['corrupted']}, failed={result.get('failed', 0)}")
    return results


def _show_results(request: _Request, results: dict[str, dict[str, Any]]) -> None:
    print_success(f"Multi-band download complete ({request.arcsec:.2f}\" field):")
    for band, result in results.items():
        print(f"  {band:5s}  size={request.pixels(band):4d}  +{result['downloaded']:4d}  "
              f"(valid={result['valid']}, corrupted={result['corrupted']}, failed={result.get('failed', 0)})")
    for band, result in results.items():
        if result.get("error"):
            print(f"\n✗ {band}: not downloaded: {result['error']}")
        if result.get("rejected_ids"):
            print(f"\n⚠️  {band}: rejected (failed download/validation or "
                  f"saturated core) star ids = {result['rejected_ids']}")
        if result.get("unmatched_ids"):
            print(f"⚠️  {band}: no tile coverage for ids = {result['unmatched_ids']}")
        if result.get("invalid_coordinate_ids"):
            print(f"⚠️  {band}: missing id or non-finite RA/Dec for ids = {result['invalid_coordinate_ids']}")


# --- check -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Damaged:
    """A cutout that cannot be used."""

    band: str
    path: str
    problem: str

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def star_and_size(self) -> tuple[int, int] | None:
        """The star id and the size in the name ``star_<id>_<size>.fits``; ``None`` for another name."""
        parts = self.name.split("_")
        if len(parts) < 3 or parts[0] != "star":
            return None
        try:
            return int(parts[1]), int(parts[2].replace(".fits", ""))
        except ValueError:
            return None


def check_integrity() -> None:
    """Open every cutout, and mark the damaged ones in the catalog."""
    folder = ask_star_folder()
    root = os.path.join(folder, Config.CUTOUTS_SUBDIR)
    if not os.path.exists(root):
        raise StopAction(f"Cutout directory not found: {root}")
    files = [(band.name, path) for band in Config.BANDS
             for path in sorted(glob.glob(os.path.join(_cutout_folder(folder, band.name), "*.fits")))]
    if not files:
        raise StopAction(f"No FITS files found in {root}/<band>/")
    print(f"\nChecking {len(files)} FITS files...")
    validator = FitsValidator()
    damaged = []
    for band, path in tqdm(files, desc="Validating"):
        valid, problem = validator.validate_basic_integrity(path)
        if not valid:
            damaged.append(_Damaged(band, path, str(problem)))

    print_header("Integrity Check Results")
    print(f"Total files:      {len(files)}")
    print(f"Valid:            {len(files) - len(damaged)} ✓")
    print(f"Corrupted:        {len(damaged)} 🔴")
    if damaged:
        print("\nCorrupted files:")
        for file in damaged[:_LISTED_FILES]:
            print(f"  🔴 {file.band}/{file.name}: {file.problem}")
        if len(damaged) > _LISTED_FILES:
            print(f"  ... and {len(damaged) - _LISTED_FILES} more")
    if os.path.exists(catalog_path(folder)):
        _mark_damaged(catalog_path(folder), damaged)
        print_success("Updated catalog with validation results")
    print_success("Integrity check completed!")


def _mark_damaged(path: str, damaged: list[_Damaged]) -> None:
    """Mark the damaged cutouts in the catalog: one size in one band, not the whole star."""
    stars = CatalogObject.read(path)
    by_id = {star.id: star for star in stars}
    for file in damaged:
        named = file.star_and_size()
        if named is not None and named[0] in by_id:
            by_id[named[0]].set_corrupted(named[1], band=file.band)
    CatalogObject.write(stars, path)


# --- figures -----------------------------------------------------------------------------------------------

def visualize() -> None:
    """Draw the cutouts of the first stars of the catalog in one band."""
    folder = ask_star_folder()
    band = ask_band()
    if band is None:
        return
    number = parsed(int, ask("Number of stars to visualize (default {}): ", 5),
                    "Invalid input: number of stars must be an integer")
    path = catalog_path(folder)
    if not os.path.exists(path):
        raise StopAction(f"Catalog not found at {path}")
    stars = CatalogObject.read(path)
    if not stars:
        raise StopAction("No stars found in catalog")
    stars = stars[:number]
    os.makedirs(Config.VIS_CUTOUTS_DIR, exist_ok=True)
    print(f"\nVisualizing {len(stars)} stars ({band})...")
    for star in tqdm(stars, desc="Creating visualizations"):
        # A star can have cutouts of several sizes; the first in the order of the names is drawn.
        files = sorted(glob.glob(os.path.join(_cutout_folder(folder, band), f"star_{star.id:04d}_*.fits")))
        if not files:
            print(f"  Warning: No {band} cutout for star {star.id}")
            continue
        try:
            _draw_star(star, band, read_image(files[0])[0])
        except Exception as error:  # one damaged file does not end the figures of the others
            print(f"  Warning: Failed to visualize star {star.id}: {error}")
    print_success(f"Visualizations saved to {Config.VIS_CUTOUTS_DIR}")


def _draw_star(star: CatalogObject, band: str, pixels: np.ndarray) -> None:
    figure = BaseVisualizer(rows=1, cols=3, figsize=(18, 6),
                            vmin=float(np.min(pixels)), vmax=float(np.max(pixels)))
    figure.add_scale_panel(pixels)
    figure.add_scale_panel(pixels, stretch="log10")
    figure.add_statistics_panel(pixels, {
        "title": "Star Information:",
        "stats": {
            "ID": f"{star.id:04d}",
            "Band": band,
            "RA": f"{star.ra:.6f}°",
            "Dec": f"{star.dec:.6f}°",
            "Magnitude": "N/A" if star.magnitude is None else f"{star.magnitude:.2f}",
        },
        "include_data_stats": True,
    })
    figure.save_figure(os.path.join(Config.VIS_CUTOUTS_DIR, f"star_{star.id:04d}_{band}.png"))


__all__ = ["check_integrity", "download", "visualize"]
