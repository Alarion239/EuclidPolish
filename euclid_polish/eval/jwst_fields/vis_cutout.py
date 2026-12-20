"""The Euclid VIS cutout of a pair: the first mosaic that observes the whole box."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.esa.euclid import Euclid

from euclid_polish.catalog import downloaded_fits, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish.io.archive_values import text_of
from euclid_polish.sky.observation import q1_mer_tiles


@dataclass(frozen=True)
class VisCutout:
    """A VIS cutout that observes the whole box, with the archive row of its mosaic."""

    tile: dict[str, Any]
    image: SkyImage


@dataclass(frozen=True)
class VisSearch:
    """How the cutout was searched for (``selection``, as a pair's manifest records it) and what was found."""

    cutout: VisCutout | None
    selection: dict[str, Any]

    @property
    def tried(self) -> list[str]:
        """One reason for each mosaic that was tried and not used."""
        return self.selection["tried"]


def _search(method: str, tried: list[str], cutout: VisCutout | None = None,
            tile: str | None = None, coverage: float | None = None) -> VisSearch:
    rounded = None if coverage is None else round(coverage, 4)
    return VisSearch(cutout, {"method": method, "tile": tile, "coverage": rounded, "tried": tried})


def vis_from_q1(
    ra: float, dec: float, size_arcsec: float, destination: Path, *,
    progress: Progress | None, steps: int,
) -> VisSearch:
    """A pair's VIS cutout from the committed Q1 polygons: every tile that contains the point (observed tiles
    first, deepest inside first), the first whose cutout observes the whole box wins."""
    tick = progress or no_progress
    side = max(1, int(round(size_arcsec / float(Config.VIS_PIXEL_SCALE_ARCSEC))))
    tried: list[str] = []
    for number, q1_tile in enumerate(q1_mer_tiles.tiles_containing(ra, dec), start=1):
        tick(2, steps, f"downloading Euclid VIS from Q1 tile {q1_tile.tile} ({number})")
        with contextlib.suppress(OSError):
            destination.unlink()
        ok, error = q1_cutouts.fetch_q1_cutout(
            ra=ra, dec=dec, band_name="VIS", output_file=str(destination),
            cutout_size_vis_pixels=side, tile=q1_tile)
        if not ok or not downloaded_fits.is_readable_fits(destination):
            tried.append(f"Q1 tile {q1_tile.tile}: {error or 'unreadable cutout'}")
            continue
        image = SkyImage.read(destination)
        fraction = registration.coverage_fraction(image.data)
        if fraction < registration.FULL_COVERAGE_FRACTION:
            tried.append(f"Q1 tile {q1_tile.tile}: only {fraction:.0%} of the box is observed")
            continue
        product = q1_cutouts.cached_mosaic_product(q1_tile.tile, "VIS") or {}
        tile_row = {"tile_index": q1_tile.tile, "file_name": text_of(product.get("file_name")),
                    "file_path": text_of(product.get("file_path"))}
        return _search("q1_polygon", tried, VisCutout(tile_row, image), q1_tile.tile, fraction)
    return _search("q1_polygon", tried)


def _archive_candidates(
    row: Mapping[str, Any], tile_index: str, ra: float, dec: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The VIS products to try, the discovery row's own tile first, and the queries that failed."""
    candidates: list[dict[str, Any]] = []
    failures: list[str] = []
    try:
        candidates.append(dict(q1_cutouts.euclid_tile(tile_index, row)))
    except Exception as exc:  # noqa: BLE001 - keep trying the covering products
        failures.append(f"tile {tile_index} metadata: {exc}")
    try:
        candidates.extend(dict(item) for item in q1_cutouts.euclid_tiles_covering(ra, dec, strict=True))
    except Exception as exc:  # noqa: BLE001 - report with the other attempts
        failures.append(f"coverage query: {exc}")
    return candidates, failures


def vis_from_archive(
    row: Mapping[str, Any], tile_index: str, ra: float, dec: float, size_arcsec: float, destination: Path, *,
    progress: Progress | None, steps: int,
) -> VisSearch:
    """Fallback outside the committed Q1 table: the discovery row's tile, then every VIS product whose archive
    footprint INTERSECTS the point; the first cutout that observes the whole box wins."""
    tick = progress or no_progress
    coordinate = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    candidates, tried = _archive_candidates(row, tile_index, ra, dec)
    seen: set[str] = set()
    for number, candidate in enumerate(candidates, start=1):
        path = q1_cutouts.euclid_product_path(candidate)
        if not path or path in seen:
            continue
        seen.add(path)
        candidate_index = text_of(candidate.get("tile_index")) or tile_index
        tick(2, steps, f"downloading Euclid VIS product {number}/{len(candidates)}")
        try:
            q1_cutouts.download_euclid_cutout(
                Euclid, file_path=path, tile_index=candidate_index, coordinate=coordinate,
                radius=(size_arcsec / 2.0) * u.arcsec, destination=destination)
            image = SkyImage.read(destination)
        except (OSError, RuntimeError, ValueError) as exc:
            tried.append(f"tile {candidate_index}: {exc}")
            continue
        fraction = registration.coverage_fraction(image.data)
        if fraction >= registration.FULL_COVERAGE_FRACTION:
            return _search("archive_intersects", tried, VisCutout(candidate, image),
                           candidate_index, fraction)
        tried.append(f"tile {candidate_index}: only {fraction:.0%} of the box is observed")
    if not tried:
        tried.append("the Euclid archive lists no VIS product covering this position")
    return _search("archive_intersects", tried)
