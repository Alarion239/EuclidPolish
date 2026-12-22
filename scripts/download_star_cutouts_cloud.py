#!/usr/bin/env python
"""Download star cutouts from the public cloud copy of the Euclid Q1 mosaics, without a login.

``scripts/download_all_bands.py`` asks the archive for one cutout at a time. This script reads the mosaics,
which is faster for thousands of stars and gives the same pixels. The stars are the rows of a ``stars.csv``
(``id``, ``ra``, ``dec``); the files go to ``<output-dir>/cutouts/<band>/star_<id>_<size>.fits``, where
``scripts/extract_all_band_psfs.py`` looks for them. Files that exist are kept, so a stopped run goes on.

Usage:
    python scripts/download_star_cutouts_cloud.py --stars stars.csv --output-dir data/euclid_stars --bands VIS
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.config import Config
from euclid_polish_lab.catalog.q1_cloud import Target, cut_stars, cutout_path, mosaic_url, save_cutout
from euclid_polish_lab.catalog.q1_cutouts import choose_q1_tile
from euclid_polish_lab.psf.star_clusters import load_star_positions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stars", required=True, help="CSV with the columns id, ra and dec.")
    ap.add_argument("--output-dir", default=Config.DEFAULT_OUTPUT_DIR, help="Root of the star catalog.")
    ap.add_argument("--bands", default=",".join(b.name for b in Config.BANDS), help="Bands, comma-separated.")
    ap.add_argument("--size", type=int, default=511, help="Side of a cutout in pixels of 0.1 arcsec.")
    ap.add_argument("--workers", type=int, default=6, help="Mosaics read at once, about 0.6 GB each.")
    return ap.parse_args(argv)


def stars_by_tile(stars_csv: str, size: int) -> tuple[dict[str, list[Target]], int]:
    """The stars of every mosaic, and how many lie outside Q1."""
    tiles: dict[str, list[Target]] = defaultdict(list)
    outside = 0
    for star_id, (ra, dec) in load_star_positions(stars_csv).items():
        tile = choose_q1_tile(ra, dec, size * Config.BAND_VIS.pixel_scale_lr_arcsec)
        if tile is None:
            outside += 1
        else:
            tiles[tile.tile].append(Target(star_id, ra, dec))
    return dict(tiles), outside


def download_tile(tile: str, band: str, stars: list[Target], folder: str, size: int) -> int:
    """Write the missing cutouts of one mosaic; the number written."""
    missing = [s for s in stars if not os.path.exists(cutout_path(folder, s.star_id, size))]
    if not missing:
        return 0
    written = 0
    for star, hdu in cut_stars(mosaic_url(tile, band), missing, size):
        save_cutout(hdu, folder, star.star_id, size)
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tiles, outside = stars_by_tile(args.stars, args.size)
    print(f"{sum(map(len, tiles.values()))} stars in {len(tiles)} mosaics, {outside} outside Q1", flush=True)
    failed = 0
    for band in args.bands.split(","):
        folder = Config.cutout_dir_for_band(band, root=os.path.join(args.output_dir, Config.CUTOUTS_SUBDIR))
        os.makedirs(folder, exist_ok=True)
        written = left_out = 0
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(download_tile, tile, band, stars, folder, args.size): tile
                    for tile, stars in tiles.items()}
            for done, job in enumerate(as_completed(jobs), start=1):
                tile = jobs[job]
                try:
                    written += job.result()
                except Exception as error:  # noqa: BLE001 - one bad mosaic must not end the others
                    failed += 1
                    print(f"  {band} {tile}: {type(error).__name__}: {error}", flush=True)
                else:
                    left_out += sum(not os.path.exists(cutout_path(folder, s.star_id, args.size))
                                    for s in tiles[tile])
                print(f"  {band}: {done} of {len(jobs)} mosaics, {written} cutouts", flush=True)
        print(f"  {band}: {left_out} star(s) fit into no mosaic (too close to its edge)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
