"""A whole NEXUS mosaic covered with tiles of Euclid."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish_lab.catalog import downloaded_fits, q1_cutouts
from euclid_polish_lab.eval.jwst_fields import nexus_bands, nexus_mosaics, nexus_tiles, pair_input
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import fits_images, headers, nexus
from euclid_polish_lab.io import fits_plane
from euclid_polish_lab.io.archive_values import number_of, write_json


def nexus_fields() -> list[dict[str, Any]]:
    """Return completed NEXUS field caches in stable display order."""
    root = nexus.nexus_field_root()
    if not root.is_dir():
        return []
    identity = nexus_tiles.production_identity()
    fields = []
    for directory in sorted(root.iterdir(), key=lambda path: path.name):
        manifest = nexus.read_field_manifest(directory.name) if directory.is_dir() else None
        if not manifest:
            continue
        tiles = manifest.get("tiles")
        if not isinstance(tiles, list) or not tiles:
            continue
        if not all(
            isinstance(tile, Mapping)
            and downloaded_fits.is_readable_fits(directory / str(tile.get("jwst_file", "")))
            and nexus_tiles.has_bands(directory, tile, ("VIS",))
            for tile in tiles
        ):
            continue
        complete = sum(
            nexus_tiles.has_bands(directory, tile, Config.LR_INPUT_BAND_NAMES)
            and nexus_tiles.has_registered_lr(directory, tile)
            for tile in tiles if isinstance(tile, Mapping)
        )
        sr_count = sum(
            isinstance(tile.get("inference"), Mapping)
            and downloaded_fits.is_readable_fits(directory / str(
                (tile.get("inference", {}).get("files", {}) or {}).get("starfull", "")
            ))
            for tile in tiles if isinstance(tile, Mapping)
        )
        current_sr_count = sum(
            nexus_tiles.sr_is_current(directory, tile, identity)
            for tile in tiles if isinstance(tile, Mapping)
        )
        matched = {
            name: sum(isinstance(tile, Mapping) and isinstance(
                (tile.get("jwst_band_files") or {}).get(name), str) for tile in tiles)
            for name in nexus_bands.nexus_matched_filters(manifest)
        }
        fields.append({
            **manifest,
            "matched_band_counts": matched,
            "four_band_count": complete,
            "sr_count": sr_count,
            "current_sr_count": current_sr_count,
            "stale_sr_count": sr_count - current_sr_count,
        })
    return fields


@dataclass(frozen=True)
class _FieldFill:
    """One pass over the tiles of a field: the open mosaic, the folder it fills and the report of the pass.

    Every readable file is used again, so a stopped pass continues where it ended."""

    directory: Path
    mosaic: fits_plane.FitsPlane
    tile_count: int
    tick: Progress

    def _fetch(self, band_name: str, path: Path, index: int, ra: float, dec: float) -> None:
        """Ask the archive for one band with the guard band of the registration; no file is written on
        failure.

        VIS has the guard band too: the archive rounds a cutout, and the exact centered 255-pixel grid must
        lie inside it."""
        step = index * 4 + 1 + Config.LR_INPUT_BAND_NAMES.index(band_name)
        self.tick(step, self.tile_count * 4, f"Euclid {band_name} tile {index + 1}/{self.tile_count}")
        q1_cutouts.fetch_q1_cutout(
            ra=ra, dec=dec, band_name=band_name, output_file=str(path),
            cutout_size_vis_pixels=nexus.NEXUS_TILE_SIDE + pair_input.REGISTRATION_PADDING)

    def _jwst_tile(self, path: Path, bounds: nexus_mosaics.TileBounds) -> SkyImage:
        if downloaded_fits.is_readable_fits(path):
            return SkyImage.read(path)
        return nexus_mosaics.write_source_tile(self.mosaic, bounds, path)

    def _vis_tile(self, path: Path, index: int, ra: float, dec: float) -> SkyImage | None:
        """The exact VIS tile, or None where the archive has no VIS light."""
        saved = downloaded_fits.is_readable_fits(path)
        vis = nexus_tiles.exact_vis_tile(path, ra=ra, dec=dec) if saved else None
        if vis is None:
            self._fetch("VIS", path, index, ra, dec)
            if downloaded_fits.is_readable_fits(path):
                vis = nexus_tiles.exact_vis_tile(path, ra=ra, dec=dec)
        return vis if vis is not None and fits_images.has_signal(vis.data) else None

    def tile(self, index: int, bounds: nexus_mosaics.TileBounds,
             earlier: Mapping[str, Any]) -> dict[str, Any] | None:
        """The manifest row of one tile with its files on disk, starting from the ``earlier`` row; None where
        Euclid has no VIS light (no NISP band is requested there, and a later pass asks again)."""
        ra, dec = nexus_tiles.tile_centre(self.mosaic.wcs, bounds)
        tile = {**earlier, "source_index": index, "ra_deg": ra, "dec_deg": dec}
        tile["jwst_file"] = str(tile.get("jwst_file") or f"tiles/jwst_{index:04d}.fits")
        tile["jwst_metadata"] = self._jwst_tile(self.directory / tile["jwst_file"], bounds).metadata()
        files = nexus.euclid_files(tile)
        files.setdefault("VIS", f"tiles/euclid_vis_{index:04d}.fits")
        vis = self._vis_tile(self.directory / files["VIS"], index, ra, dec)
        if vis is None:
            return None
        tile["euclid_file"] = files["VIS"]  # compatibility with the VIS-only cache
        tile["euclid_metadata"] = vis.metadata()
        tile["polygon"] = headers.grid_footprint(vis.wcs, vis.data.shape)
        q1_tile = q1_cutouts.choose_q1_tile(ra, dec, nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC)
        tile["euclid_tile_index"] = q1_tile.tile if q1_tile is not None else None
        for band_name in Config.LR_INPUT_BAND_NAMES[1:]:
            files.setdefault(band_name, f"tiles/euclid_{band_name.lower()}_padded_{index:04d}.fits")
            if not downloaded_fits.is_readable_fits(self.directory / files[band_name]):
                self._fetch(band_name, self.directory / files[band_name], index, ra, dec)
        tile["euclid_files"] = files
        tile["index"] = index
        if nexus_tiles.has_bands(self.directory, tile, Config.LR_INPUT_BAND_NAMES):
            try:
                nexus_tiles.cache_tile_lr(self.directory, tile)
            except (OSError, RuntimeError, ValueError) as exc:
                tile["four_band_error"] = str(exc)
            else:
                tile.pop("four_band_error", None)
        return tile


def _field_manifest(filter_name: str, mosaic: fits_plane.FitsPlane, tile_count: int) -> dict[str, Any]:
    """What a field's manifest says of the field as a whole."""
    product = nexus_mosaics.PRODUCTS[filter_name]
    return {
        "field_id": nexus_mosaics.nexus_field_id(filter_name), "source": "NEXUS QDR", "filter": filter_name,
        "target_name": f"NEXUS Deep Epoch 05 · {filter_name}",
        "tile_size_euclid_pixels": nexus.NEXUS_TILE_SIDE,
        "tile_size_arcsec": nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC,
        "tile_size_jwst_pixels": nexus_mosaics.jwst_tile_side(filter_name),
        "mosaic_file": mosaic.path.name,
        "mosaic_url": f"{nexus_mosaics.RELEASE_URL}/{product['filename']}",
        "mosaic_pixel_scale_mas": product["pixel_scale_mas"],
        "euclid_bands": list(Config.LR_INPUT_BAND_NAMES),
        "source_tile_count": tile_count,
        # Outline of the whole JWST mosaic grid (its data covers ~30 % of it;
        # the per-tile ``polygon`` rows draw the real footprint).
        "footprint": headers.grid_footprint(mosaic.wcs, mosaic.shape),
    }


def _saved_rows(identifier: str) -> dict[str, dict[str, Any]]:
    """The tiles of an earlier pass by :func:`.nexus_tiles.tile_key`."""
    manifest = nexus.read_field_manifest(identifier) or {}
    rows = {}
    for tile in manifest.get("tiles", []):
        if not isinstance(tile, Mapping):
            continue
        ra, dec = number_of(tile.get("ra_deg")), number_of(tile.get("dec_deg"))
        if ra is not None and dec is not None:
            rows[nexus_tiles.tile_key(ra, dec)] = dict(tile)
    return rows


def download_nexus_field(
    *, filter_name: str, progress: Progress | None = None,
) -> dict[str, Any]:
    """Download a full NEXUS mosaic and cover it with matched Euclid tiles.

    VIS is cropped to an exact 255×255-pixel native grid from a guard-banded
    archive cutout.  The three NISP inputs keep that guard band, so they can
    later be registered onto the VIS WCS for the four-band STARFULL input.
    Existing readable JWST or Euclid files are always reused; this operation
    only fills missing bands/tiles.
    """
    filter_name = filter_name.upper().strip()
    if filter_name not in nexus_mosaics.PRODUCTS:
        raise ValueError("NEXUS filter must be F200W or F444W")
    identifier = nexus_mosaics.nexus_field_id(filter_name)
    directory = nexus.nexus_field_root() / identifier
    rows = _saved_rows(identifier)
    tick = progress or no_progress
    with fits_plane.open_plane(nexus_mosaics.download_mosaic(filter_name, progress=progress)) as mosaic:
        source_tiles = nexus_mosaics.source_tiles(mosaic, filter_name=filter_name)
        keys = [nexus_tiles.tile_key(*nexus_tiles.tile_centre(mosaic.wcs, bounds)) for bounds in source_tiles]
        (directory / "tiles").mkdir(parents=True, exist_ok=True)
        field = _field_manifest(filter_name, mosaic, len(source_tiles))

        def write_manifest(tiles: list[dict[str, Any]]) -> dict[str, Any]:
            manifest = {**field, "tiles": tiles, "count": len(tiles)}
            write_json(directory / "manifest.json", manifest)
            return manifest

        fill = _FieldFill(directory, mosaic, len(source_tiles), tick)
        for index, (key, bounds) in enumerate(zip(keys, source_tiles, strict=True)):
            tile = fill.tile(index, bounds, rows.get(key, {}))
            if tile is not None:
                # Written after every tile and together with the rows of an earlier pass that this pass has
                # not reached: a stopped download keeps every good file and continues without asking for it
                # again.
                rows[key] = tile
                write_manifest(list(rows.values()))
        if not rows:
            raise RuntimeError("no NEXUS mosaic tiles have usable Euclid VIS coverage")
        manifest = write_manifest([rows[key] for key in keys if key in rows])
    tick(len(source_tiles) * 4, len(source_tiles) * 4, "NEXUS Euclid coverage cached")
    return manifest
