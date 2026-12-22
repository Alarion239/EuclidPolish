#!/usr/bin/env python
"""Compare a folder of ePSFs with real stars, and fail if their shape is wrong.

The folder is the output of ``scripts/extract_all_band_psfs.py`` (``euclid_psf_<band>.fits``). ``--stars``
holds cutouts of unsaturated stars that did not go into the ePSFs, as ``<folder>/<band name>/*.fits`` with the
star in the middle. Per band the script checks the width against the stars (Moffat fit), the ripple of the
NISP kernels, and the light beyond 5.5 and 10 arcsec against the halo measured on bright stars. It prints a
table, and exits with 1 and the reasons if a band fails.

Usage:
    python scripts/check_psf_kernels.py --psf-dir new_psf --stars held_out_stars
    python scripts/check_psf_kernels.py --psf-dir data/euclid_psf --stars held_out_stars --wings halo_matched
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from euclid_polish.config import Config
from euclid_polish.psf.psf_library import load_band_psf_set, psf_path_for_band
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation.psf_wings import (
    AS_MEASURED,
    PSF_WINGS,
    expected_light_beyond,
    psf_wing_laws,
)
from euclid_polish_lab.image.saturation_hole import core_is_saturated
from euclid_polish_lab.psf.acceptance import KernelLimits, check_kernels, format_reports
from euclid_polish_lab.psf.psf_extractor import PSFExtractor

#: Radii in arcsec beyond which the light is compared: outside the bright-star join, and half way to the edge.
WING_RADII_ARCSEC = (5.5, 10.0)
_STAMP_HALF_PX = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    limits = KernelLimits()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psf-dir", required=True, help="Folder of the euclid_psf_<band>.fits files.")
    ap.add_argument("--stars", required=True, help="Folder with one folder of star cutouts per band name.")
    ap.add_argument("--bands", default=",".join(band.name for band in Config.BANDS),
                    help="Bands, comma-separated.")
    ap.add_argument("--wings", choices=PSF_WINGS, default=AS_MEASURED,
                    help="How the kernels are loaded. Default %(default)s.")
    ap.add_argument("--max-width-error", type=float, default=limits.width, help="Default %(default)s.")
    ap.add_argument("--max-ripple", type=float, default=limits.ripple,
                    help="Share of the peak, NISP only. Default %(default)s.")
    ap.add_argument("--max-wing-error", type=float, default=limits.wings, help="Default %(default)s.")
    return ap.parse_args(argv)


def star_stamps(folder: Path) -> list[np.ndarray]:
    """The middle 25 x 25 pixels of every cutout whose core is not saturated."""
    extractor = PSFExtractor()
    stamps = []
    for path in sorted(folder.glob("*.fits")):
        image = extractor.load_cutout(str(path))
        row, column = image.shape[0] // 2, image.shape[1] // 2
        if min(row, column) < _STAMP_HALF_PX or core_is_saturated(image):
            continue
        stamps.append(image[row - _STAMP_HALF_PX:row + _STAMP_HALF_PX + 1,
                            column - _STAMP_HALF_PX:column + _STAMP_HALF_PX + 1])
    return stamps


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    limits = KernelLimits(width=args.max_width_error, ripple=args.max_ripple, wings=args.max_wing_error)
    reports = []
    for name in args.bands.split(","):
        band = Config.get_band(name.strip())
        scale = PSFSet.from_fits(psf_path_for_band(band, args.psf_dir)).pixel_scale
        psf_set = load_band_psf_set(band, psf_dir=args.psf_dir, target_pixel_scale=scale,
                                    require_empirical=True, wing_laws=psf_wing_laws(args.wings))
        half = min(psf_set.shape) / 2.0 * scale
        expected = {r: expected_light_beyond(band.name, r, half) for r in WING_RADII_ARCSEC}
        stars = star_stamps(Path(args.stars) / band.name)
        reports.append(check_kernels(psf_set, band.name, stars, expected, limits))
    print(format_reports(reports))
    return 1 if any(report.failures for report in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
