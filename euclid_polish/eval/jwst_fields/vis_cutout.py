"""The Euclid VIS cutout of a pair: the first mosaic that observes the whole box."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astroquery.esa.euclid import Euclid

from euclid_polish.catalog import downloaded_fits, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.real_tiles import fits_images
from euclid_polish.io.archive_values import text_of
from euclid_polish.sky.observation import q1_mer_tiles


def vis_from_q1(
    ra: float, dec: float, size_arcsec: float, destination: Path, *,
    progress: Any | None, steps: int,
) -> tuple[tuple[dict[str, Any], str, np.ndarray, Any, Any, str] | None, dict[str, Any]]:
    """A pair's VIS cutout from the committed Q1 polygons: every tile that
    contains the point (observed tiles first, deepest inside first), the
    first whose cutout observes the whole box wins."""
    side = max(1, int(round(size_arcsec / float(Config.VIS_PIXEL_SCALE_ARCSEC))))
    tried: list[str] = []
    for number, q1_tile in enumerate(q1_mer_tiles.tiles_containing(ra, dec), start=1):
        if progress:
            progress(2, steps, f"downloading Euclid VIS from Q1 tile {q1_tile.tile} ({number})")
        with contextlib.suppress(OSError):
            destination.unlink()
        ok, error = q1_cutouts.fetch_q1_cutout(ra=ra, dec=dec, band_name="VIS", output_file=str(destination),
                                    cutout_size_vis_pixels=side, tile=q1_tile)
        if not ok or not downloaded_fits.is_readable_fits(destination):
            tried.append(f"Q1 tile {q1_tile.tile}: {error or 'unreadable cutout'}")
            continue
        data, header, wcs, hdu = fits_images.find_image(destination)
        fraction = registration.coverage_fraction(data)
        if fraction >= registration.FULL_COVERAGE_FRACTION:
            product = q1_cutouts.cached_mosaic_product(q1_tile.tile, "VIS") or {}
            tile_row = {"tile_index": q1_tile.tile, "file_name": text_of(product.get("file_name")),
                        "file_path": text_of(product.get("file_path"))}
            return ((tile_row, q1_cutouts.euclid_product_path(tile_row), data, header, wcs, hdu),
                    {"method": "q1_polygon", "tile": q1_tile.tile,
                     "coverage": round(fraction, 4), "tried": tried})
        tried.append(f"Q1 tile {q1_tile.tile}: only {fraction:.0%} of the box is observed")
    return None, {"method": "q1_polygon", "tile": None, "coverage": None, "tried": tried}


def vis_from_archive(
    row: Mapping[str, Any], tile_index: str, coordinate: Any, radius: Any, destination: Path, *,
    progress: Any | None, steps: int,
) -> tuple[tuple[dict[str, Any], str, np.ndarray, Any, Any, str] | None, dict[str, Any]]:
    """Fallback outside the committed Q1 table: the discovery row's tile,
    then every VIS product whose archive footprint INTERSECTS the point; the
    first cutout that observes the whole box wins."""
    tried: list[str] = []
    candidates: list[dict[str, Any]] = []
    try:
        candidates.append(dict(q1_cutouts.euclid_tile(tile_index, row)))
    except Exception as exc:  # noqa: BLE001 - keep trying the covering products
        tried.append(f"tile {tile_index} metadata: {exc}")
    try:
        candidates.extend(dict(item) for item in q1_cutouts.euclid_tiles_covering(
            float(coordinate.ra.deg), float(coordinate.dec.deg), strict=True))
    except Exception as exc:  # noqa: BLE001 - report with the other attempts
        tried.append(f"coverage query: {exc}")
    seen: set[str] = set()
    for number, candidate in enumerate(candidates, start=1):
        path = q1_cutouts.euclid_product_path(candidate)
        if not path or path in seen:
            continue
        seen.add(path)
        candidate_index = text_of(candidate.get("tile_index")) or tile_index
        if progress:
            progress(2, steps, f"downloading Euclid VIS product {number}/{len(candidates)}")
        try:
            q1_cutouts.download_euclid_cutout(Euclid, file_path=path, tile_index=candidate_index,
                                    coordinate=coordinate, radius=radius,
                                    destination=destination)
            data, header, wcs, hdu = fits_images.find_image(destination)
        except (OSError, RuntimeError, ValueError) as exc:
            tried.append(f"tile {candidate_index}: {exc}")
            continue
        fraction = registration.coverage_fraction(data)
        if fraction >= registration.FULL_COVERAGE_FRACTION:
            return ((candidate, path, data, header, wcs, hdu),
                    {"method": "archive_intersects", "tile": candidate_index,
                     "coverage": round(fraction, 4), "tried": tried})
        tried.append(f"tile {candidate_index}: only {fraction:.0%} of the box is observed")
    if not tried:
        tried.append("the Euclid archive lists no VIS product covering this position")
    return None, {"method": "archive_intersects", "tile": None, "coverage": None, "tried": tried}
