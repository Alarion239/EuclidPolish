"""A whole NEXUS mosaic covered with tiles of Euclid."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from euclid_polish.catalog import downloaded_fits, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import nexus_bands, nexus_mosaics, nexus_tiles
from euclid_polish.eval.real_tiles import fits_images, headers, nexus
from euclid_polish.io.archive_values import number_of, write_json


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


def download_nexus_field(
    *, filter_name: str, progress: Any | None = None,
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
    final_dir = nexus.nexus_field_root() / identifier
    existing = nexus.read_field_manifest(identifier)

    mosaic_path = nexus_mosaics.download_mosaic(filter_name, progress=progress)
    source_data, source_header, source_wcs, source_tiles = nexus_mosaics.source_tiles(
        mosaic_path, filter_name=filter_name,
    )
    try:
        return _fill_nexus_field(
            filter_name=filter_name, identifier=identifier, final_dir=final_dir,
            existing=existing, mosaic_path=mosaic_path, source_data=source_data,
            source_header=source_header, source_wcs=source_wcs,
            source_tiles=source_tiles, progress=progress,
        )
    finally:
        nexus_mosaics.close_plane(source_data)


def _fill_nexus_field(
    *, filter_name: str, identifier: str, final_dir: Path,
    existing: Mapping[str, Any] | None, mosaic_path: Path, source_data: Any,
    source_header: Any, source_wcs: Any,
    source_tiles: list[tuple[int, int, int, int]], progress: Any | None,
) -> dict[str, Any]:
    """The body of :func:`download_nexus_field` over an open source plane."""
    previous_tiles = existing.get("tiles", []) if isinstance(existing, Mapping) else []
    previous_by_centre = {
        nexus_tiles.tile_key(float(tile["ra_deg"]), float(tile["dec_deg"])): dict(tile)
        for tile in previous_tiles if isinstance(tile, Mapping)
        and number_of(tile.get("ra_deg")) is not None and number_of(tile.get("dec_deg")) is not None
    }
    total = len(source_tiles)
    product = nexus_mosaics.PRODUCTS[filter_name]
    nexus.nexus_field_root().mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "tiles").mkdir(exist_ok=True)

    # Write in place so a paused/failed archive job retains every good file
    # and the next invocation can resume without network work for it.
    # Start from the persisted rows.  Updating the manifest after each tile is
    # deliberate (a later run can resume), but must not hide unread rows from
    # an interrupted earlier pass.
    tiles_by_centre = dict(previous_by_centre)
    manifest_tiles: list[dict[str, Any]] = list(tiles_by_centre.values())
    source_padding = 8
    manifest = {
        "field_id": identifier, "source": "NEXUS QDR", "filter": filter_name,
        "target_name": f"NEXUS Deep Epoch 05 · {filter_name}",
        "tile_size_euclid_pixels": nexus.NEXUS_TILE_SIDE,
        "tile_size_arcsec": nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC,
        "tile_size_jwst_pixels": int(round(
            nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC
            / (float(product["pixel_scale_mas"]) / 1000.0)
        )),
        "mosaic_file": mosaic_path.name,
        "mosaic_url": f"{nexus_mosaics.RELEASE_URL}/{product['filename']}",
        "mosaic_pixel_scale_mas": product["pixel_scale_mas"],
        "euclid_bands": list(Config.LR_INPUT_BAND_NAMES),
        "source_tile_count": total,
        # Outline of the whole JWST mosaic grid (its data covers ~30 % of it;
        # the per-tile ``polygon`` rows draw the real footprint).
        "footprint": headers.grid_footprint(source_wcs, source_data.shape),
        "tiles": manifest_tiles,
    }
    for source_index, bounds in enumerate(source_tiles):
        ra, dec = nexus_tiles.tile_centre(source_wcs, bounds)
        tile = previous_by_centre.get(nexus_tiles.tile_key(ra, dec), {}).copy()
        tile.update({"source_index": source_index, "ra_deg": ra, "dec_deg": dec})
        jwst_relative = str(tile.get("jwst_file") or f"tiles/jwst_{source_index:04d}.fits")
        jwst_path = final_dir / jwst_relative
        if downloaded_fits.is_readable_fits(jwst_path):
            jwst_data, jwst_header, jwst_wcs, _ = fits_images.find_image(jwst_path)
        else:
            jwst_data, jwst_header, jwst_wcs, _ra, _dec = nexus_mosaics.write_source_tile(
                source_data, source_header, source_wcs, bounds, jwst_path,
                product_name=mosaic_path.name,
            )
        tile["jwst_file"] = jwst_relative
        tile["jwst_metadata"] = fits_images.pixel_metadata(jwst_data, jwst_wcs, jwst_header)

        euclid_files = nexus.euclid_files(tile)
        euclid_files.setdefault("VIS", f"tiles/euclid_vis_{source_index:04d}.fits")
        vis_path = final_dir / euclid_files["VIS"]
        vis_tile = (
            nexus_tiles.exact_vis_tile(vis_path, ra=ra, dec=dec)
            if downloaded_fits.is_readable_fits(vis_path) else None
        )
        if vis_tile is None:
            if progress:
                progress(source_index * 4 + 1, total * 4, f"Euclid VIS tile {source_index + 1}/{total}")
            # Request the same guard band as NISP so the rounded archive
            # cutout always contains the exact centred 255-pixel grid.
            _ok, _error = q1_cutouts.fetch_q1_cutout(
                ra=ra, dec=dec, band_name="VIS", output_file=str(vis_path),
                cutout_size_vis_pixels=nexus.NEXUS_TILE_SIDE + source_padding,
            )
            if downloaded_fits.is_readable_fits(vis_path):
                vis_tile = nexus_tiles.exact_vis_tile(vis_path, ra=ra, dec=dec)
        if vis_tile is None:
            # No point requesting NISP when this location has no released VIS
            # coverage.  The source tile is retried only if a later run finds
            # a new archive product.
            continue
        vis_data, vis_header, vis_wcs = vis_tile
        if not fits_images.has_signal(vis_data):
            continue
        tile["euclid_file"] = euclid_files["VIS"]  # compatibility with the VIS-only cache
        tile["euclid_metadata"] = fits_images.pixel_metadata(vis_data, vis_wcs, vis_header)
        tile["polygon"] = headers.grid_footprint(vis_wcs, vis_data.shape)
        q1_tile = q1_cutouts.choose_q1_tile(ra, dec, nexus.NEXUS_TILE_SIDE * Config.VIS_PIXEL_SCALE_ARCSEC)
        tile["euclid_tile_index"] = q1_tile.tile if q1_tile is not None else None
        for band_offset, band_name in enumerate(Config.LR_INPUT_BAND_NAMES[1:], start=2):
            euclid_files.setdefault(
                band_name, f"tiles/euclid_{band_name.lower()}_padded_{source_index:04d}.fits",
            )
            raw_path = final_dir / euclid_files[band_name]
            if downloaded_fits.is_readable_fits(raw_path):
                continue
            if progress:
                progress(source_index * 4 + band_offset, total * 4,
                         f"Euclid {band_name} tile {source_index + 1}/{total}")
            q1_cutouts.fetch_q1_cutout(
                ra=ra, dec=dec, band_name=band_name, output_file=str(raw_path),
                cutout_size_vis_pixels=nexus.NEXUS_TILE_SIDE + source_padding,
            )
        tile["euclid_files"] = euclid_files
        tile["index"] = source_index
        if nexus_tiles.has_bands(final_dir, tile, Config.LR_INPUT_BAND_NAMES):
            try:
                nexus_tiles.cache_tile_lr(final_dir, tile)
            except (OSError, RuntimeError, ValueError) as exc:
                tile["four_band_error"] = str(exc)
            else:
                tile.pop("four_band_error", None)
        tiles_by_centre[nexus_tiles.tile_key(ra, dec)] = tile
        manifest_tiles = list(tiles_by_centre.values())
        manifest["tiles"] = manifest_tiles
        manifest["count"] = len(manifest_tiles)
        # Persist after every completed VIS tile: subsequent invocations use
        # these files rather than fetching them again.
        write_json(final_dir / "manifest.json", manifest)
    if not manifest_tiles:
        raise RuntimeError("no NEXUS mosaic tiles have usable Euclid VIS coverage")
    # A completed scan has a deterministic source-mosaic order.  (The
    # in-place checkpoint ordering above prioritises resumability.)
    manifest_tiles = [
        tiles_by_centre[key]
        for bounds in source_tiles
        if (key := nexus_tiles.tile_key(*nexus_tiles.tile_centre(source_wcs, bounds))) in tiles_by_centre
    ]
    manifest["tiles"] = manifest_tiles
    manifest["count"] = len(manifest_tiles)
    write_json(final_dir / "manifest.json", manifest)
    if progress:
        progress(total * 4, total * 4, "NEXUS Euclid coverage cached")
    return manifest
