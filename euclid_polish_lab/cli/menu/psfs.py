"""PSFs: which bands have a measured one, extraction from star cutouts, and figures."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from questionary import confirm, select

from euclid_polish.config import BandConfig, Config
from euclid_polish.psf import PSF, estimate_fwhm_pixels_1d
from euclid_polish.psf.psf_library import psf_inventory
from euclid_polish.visualization import BaseVisualizer
from euclid_polish_lab.cli.menu.prompts import (
    StopAction,
    ask,
    ask_band,
    ask_folder,
    parsed,
    report_failure,
)
from euclid_polish_lab.cli.utils import print_cancelled, print_header, print_success
from euclid_polish_lab.psf.psf_extractor import PSFExtractionConfig, PSFExtractor


def ask_psf_folder() -> str:
    return ask("PSF directory (default {}): ", Config.EUCLID_PSF_DIR)


def show_inventory() -> None:
    """List which bands have a measured PSF."""
    folder = ask_psf_folder()
    print_header(f"PSF inventory @ {folder}")
    for band, path in psf_inventory(psf_dir=folder).items():
        print(f"  {band:5s}  {'✓ empirical' if path else '✗ Gaussian fallback'}  {path or ''}")


# --- extraction --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Extraction:
    """The answers for one extraction. ``n_stars`` is ``None`` for all stars."""

    band: BandConfig
    cutout_folder: str
    psf_folder: str
    cutout_size: int
    n_stars: int | None
    config: PSFExtractionConfig


def extract() -> None:
    """Build the PSF of one band from its star cutouts."""
    request = _ask_extraction()
    if request is None:
        return
    try:
        extractor = PSFExtractor(request.config)
    except ValueError as error:
        raise StopAction(str(error)) from error
    wanted, size = request.config.output_size, request.config.effective_output_size
    if wanted is not None and size != wanted:
        print(f"  output size {wanted} is even → building {size}×{size}")
    print(f"  oversampling = {request.config.oversampling}  →  ePSF pixel "
          f"scale = {request.band.epsf_pixel_scale_arcsec:.4f}\"/pix")

    files = extractor.get_cutout_files(request.cutout_folder, cutout_size=request.cutout_size)
    if not files:
        raise StopAction(f"No FITS files of size {request.cutout_size} found in {request.cutout_folder}")
    print(f"\nFound {len(files)} cutout files at size {request.cutout_size}")
    if request.n_stars is None:
        print(f"Using all {len(files)} stars")
    else:
        files = extractor.select_files(files, num_stars=request.n_stars)
        print(f"Using first {request.n_stars} stars")
    if confirm(f"\nExtract PSF from {len(files)} cutouts?", default=True).ask():
        with report_failure("PSF extraction"):
            _build(request, extractor, files)


def _ask_extraction() -> _Extraction | None:
    """Ask for the band, the folders and the sizes; ``None`` when the user left at the band."""
    name = select("Select band:", choices=[
        {"name": f"{band.name:<4} ({band.pixel_scale_lr_arcsec:.2f}\"/pix, FWHM≈{band.psf_fwhm_arcsec}\")",
         "value": band.name} for band in Config.BANDS]).ask()
    if name is None:
        return None
    band = Config.get_band(name)
    cutouts = ask_folder("Select cutout source directory:", Config.cutout_dir_for_band(name),
                         label=f"default for {name}")
    psfs = ask_folder("Select PSF output directory:", Config.EUCLID_PSF_DIR)
    if cutouts is None or psfs is None:
        raise StopAction("Cancelled")
    if not os.path.exists(cutouts):
        raise StopAction(f"Cutout directory not found: {cutouts}")
    cutout_size = parsed(int, ask("Cutout size to use (default {}): ", Config.DEFAULT_CUTOUT_SIZE),
                         "Invalid cutout size: must be an integer")
    n_stars = _ask_star_count()
    psf_size = _ask_psf_size(cutout_size)
    return _Extraction(band, cutouts, psfs, cutout_size, n_stars, PSFExtractionConfig(
        psf_size=psf_size, output_size=_ask_output_size(), oversampling=band.epsf_oversampling,
        progress_bar=True))


def _ask_star_count() -> int | None:
    answer = input("Number of stars to use (default: all): ").strip()
    if not answer:
        return None
    number = parsed(int, answer, "Invalid number of stars: must be an integer")
    if number <= 0:
        raise StopAction(f"Number of stars must be positive, got {number}")
    return number


def _ask_psf_size(cutout_size: int) -> int:
    """An odd size, by default the largest that fits into a cutout whatever the place of the star's peak."""
    default = cutout_size - 1 if cutout_size % 2 == 0 else cutout_size - 2
    answer = input(f"PSF size in pixels (must be odd, default {default}): ").strip()
    if not answer:
        return default
    size = parsed(int, answer, "Invalid PSF size: must be an integer")
    if size <= 0 or size % 2 == 0:
        raise StopAction(f"PSF size must be a positive odd integer (got {size})")
    if size > cutout_size:
        raise StopAction(f"PSF size ({size}) cannot exceed cutout size ({cutout_size})")
    return size


def _ask_output_size() -> int | None:
    answer = input("Output PSF size in oversampled pixels "
                   "(blank = photutils default, e.g. 1024 → 1023 odd): ").strip()
    if not answer:
        return None
    size = parsed(int, answer, "Invalid output size: must be an integer")
    if size <= 0:
        raise StopAction(f"Output size must be positive, got {size}")
    return size


def _build(request: _Extraction, extractor: PSFExtractor, files: list[tuple[int, str]]) -> None:
    extractor.build_epsf(files)
    pixel_scale = request.band.epsf_pixel_scale_arcsec
    path = extractor.to_psf(pixel_scale).save(request.psf_folder, filename=request.band.psf_fits_filename)
    print_success(f"PSF extraction completed for band {request.band.name}!")
    print(f"  FITS file: {path}")
    summary = extractor.get_summary()
    print("\nPSF Summary:")
    print(f"  Shape: {summary['shape']}")
    print(f"  Pixel scale: {pixel_scale:.4f} arcsec/pix")
    print(f"  Oversampling: {summary['oversampling']}")
    print(f"  Data type: {summary['data_type']}")


# --- figure ------------------------------------------------------------------------------------------------

def visualize() -> None:
    """Draw the PSF of one band. Of a set of PSFs the mean over the field is drawn."""
    folder = ask_folder("Select PSF directory:", Config.EUCLID_PSF_DIR)
    if folder is None:
        print_cancelled()
        return
    if not os.path.exists(folder):
        raise StopAction(f"PSF directory not found: {folder}")
    band = ask_band()
    if band is None:
        return
    path = os.path.join(folder, Config.get_band(band).psf_fits_filename)
    if not os.path.exists(path):
        raise StopAction(f"PSF file not found: {path}")
    print(f"\nLoading PSF from {path}...")
    try:
        psf = PSF.from_fits(path)
    except ValueError as error:
        raise StopAction(str(error)) from error
    os.makedirs(Config.VIS_PSF_DIR, exist_ok=True)
    figure_path = os.path.join(Config.VIS_PSF_DIR, f"{os.path.basename(os.path.normpath(folder))}_{band}.png")
    _draw(psf, band, figure_path)
    print_success(f"PSF visualization saved to: {figure_path}")


def _draw(psf: PSF, band: str, path: str) -> None:
    pixels = psf.data
    figure = BaseVisualizer(rows=1, cols=3, figsize=(18, 6),
                            vmin=float(np.min(pixels)), vmax=float(np.max(pixels)))
    figure.add_scale_panel(pixels, title_suffix=f"\nEuclid {band} PSF")
    figure.add_scale_panel(pixels, stretch="log10")
    figure.add_statistics_panel(pixels, {
        "title": "PSF Statistics:", "stats": _statistics(psf), "include_data_stats": True})
    plt.suptitle(f"Euclid {band} PSF", fontsize=16, y=1.02)
    figure.save_figure(path)


def _statistics(psf: PSF) -> dict[str, Any]:
    pixels = psf.data
    y, x = pixels.shape[0] // 2, pixels.shape[1] // 2
    fwhm_x, fwhm_y = estimate_fwhm_pixels_1d(pixels[y, :]), estimate_fwhm_pixels_1d(pixels[:, x])
    both = fwhm_x + fwhm_y
    stats = {
        "Pixel Scale": f"{psf.pixel_scale} arcsec/pix",
        "Total Flux": f"{np.sum(pixels):.6f}",
        "Center": f"({x}, {y})",
        "FWHM X": f"{fwhm_x:.2f} pixels",
        "FWHM Y": f"{fwhm_y:.2f} pixels",
        "Ellipticity": f"{abs(fwhm_y - fwhm_x) / (both / 2) if both > 0 else 0:.4f}",
    }
    if psf.oversampling is not None:
        stats["Oversampling"] = f"{psf.oversampling}x"
    if psf.fwhm_arcsec is not None:
        stats["FWHM"] = f"{psf.fwhm_arcsec:.3f} arcsec"
    return stats


__all__ = ["ask_psf_folder", "extract", "show_inventory", "visualize"]
