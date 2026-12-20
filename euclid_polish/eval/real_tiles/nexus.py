"""The NEXUS tiles: Euclid cutouts with JWST imaging of the same sky."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.catalog.jwst_overlap import overlap_root
from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import headers, legacy_outputs, tile_entry
from euclid_polish.eval.real_tiles.tile_source import TileSource, jwst_plane
from euclid_polish.io.archive_values import number_of, safe_name
from euclid_polish.io.fs_stamp import tree_stamp
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero

NEXUS_TILE_SIDE = 255


def nexus_field_root() -> Path:
    """Persistent tiled NEXUS/Euclid field comparisons."""
    return overlap_root() / "nexus_fields"


def nexus_tile_id(manifest: Mapping[str, Any], tile: Mapping[str, Any], position: int = 0) -> str:
    """Real-tile id of one NEXUS tile: ``<filter>-<source index:04d>``."""
    index = int(tile.get("source_index", tile.get("index", position)))
    return f"{safe_name(str(manifest.get('filter') or 'jwst')).lower()}-{index:04d}"


TILE_POLYGONS: dict[tuple[str, int], dict[int, list[list[float]]]] = {}


def nexus_tile_polygons(identifier: str) -> dict[int, list[list[float]]]:
    """``{list position: polygon}`` of a NEXUS field's tiles: the manifest's
    ``polygon`` when recorded, else the LR/VIS FITS header's grid corners
    (read-only; memoised per manifest mtime)."""
    path = nexus_field_root() / identifier / "manifest.json"
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return {}
    key = (identifier, stamp)
    if key in TILE_POLYGONS:
        return TILE_POLYGONS[key]
    manifest = read_field_manifest(identifier) or {}
    directory = path.parent
    out: dict[int, list[list[float]]] = {}
    for position, tile in enumerate(manifest.get("tiles") or []):
        if not isinstance(tile, Mapping):
            continue
        polygon = tile.get("polygon")
        if not (isinstance(polygon, list) and len(polygon) >= 3):
            polygon = None
            for relative in (tile.get("lr_file"), euclid_files(tile).get("VIS")):
                if not isinstance(relative, str) or not relative:
                    continue
                with contextlib.suppress(OSError, KeyError, IndexError, ValueError):
                    header = fits.getheader(directory / relative, 0)
                    polygon = headers.header_footprint(header)
                if polygon:
                    break
        if polygon:
            out[position] = [[float(p[0]), float(p[1])] for p in polygon]
    TILE_POLYGONS.clear()
    TILE_POLYGONS[key] = out
    return out


def read_field_manifest(identifier: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,220}", identifier):
        return None
    try:
        payload = json.loads((nexus_field_root() / identifier / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def euclid_files(tile: Mapping[str, Any]) -> dict[str, str]:
    """Return the archived Euclid files, accepting the initial VIS-only cache."""
    files = {
        str(band).upper(): str(path)
        for band, path in (tile.get("euclid_files", {}) or {}).items()
        if isinstance(path, str) and path
    }
    legacy_vis = tile.get("euclid_file")
    if isinstance(legacy_vis, str) and legacy_vis:
        files.setdefault("VIS", legacy_vis)
    return files


def manifests() -> list[tuple[str, dict[str, Any]]]:
    root = nexus_field_root()
    if not root.is_dir():
        return []
    out = []
    for directory in sorted(root.iterdir(), key=lambda path: path.name):
        manifest = read_field_manifest(directory.name) if directory.is_dir() else None
        if manifest and isinstance(manifest.get("tiles"), list):
            out.append((directory.name, manifest))
    return out


def _nexus_jwst_bands(directory: Path, manifest: Mapping[str, Any],
                      tile: Mapping[str, Any]) -> list[dict[str, str]]:
    """``[{filter, file}]`` of a NEXUS tile's NIRCam images: the filters
    matched to the Euclid bands in band order (VIS–F090W … H–F200W; the
    field's own filter is ``jwst_file``, the others
    ``nexus_bands.cache_nexus_matched_bands``'s ``jwst_band_files``), then
    the field's own filter when it matches no band (F444W)."""
    own = str(manifest.get("filter") or "JWST")
    files = {**{str(name): str(path) for name, path in (tile.get("jwst_band_files") or {}).items()},
             own: str(tile.get("jwst_file"))}
    order = [Config.JWST_PARTNER_FILTER[band] for band in tile_entry.BAND_NAMES]
    order += [own] if own not in order else []
    return [{"filter": name, "file": files[name]} for name in order
            if name in files and (directory / files[name]).is_file()]


def _directory(entry: tile_entry.TileEntry) -> Path:
    return nexus_field_root() / str(entry.extras["field_id"])


class NexusTiles(TileSource):
    """The tiles of the NEXUS fields."""

    id = "nexus"
    label = "NEXUS × Euclid tiles"
    description = "255² Euclid tiles covering the NEXUS F200W mosaic, with JWST."

    def stamp(self) -> tuple:
        return tree_stamp(nexus_field_root(), 2)

    def entries(self) -> list[tile_entry.TileEntry]:
        entries = []
        for field_id, manifest in manifests():
            directory = nexus_field_root() / field_id
            polygons = nexus_tile_polygons(field_id)
            for position, tile in enumerate(manifest["tiles"]):
                if not isinstance(tile, Mapping):
                    continue
                lr_file = tile.get("lr_file")
                has_lr = isinstance(lr_file, str) and (directory / lr_file).is_file()
                jwst_file = tile.get("jwst_file")
                has_jwst = isinstance(jwst_file, str) and (directory / jwst_file).is_file()
                legacy = legacy_outputs.legacy_record(tile.get("inference"), directory=directory,
                                                      origin="nexus-field")
                identifier = nexus_tile_id(manifest, tile, position)
                index = int(tile.get("source_index", tile.get("index", position)))
                jwst_bands = _nexus_jwst_bands(directory, manifest, tile) if has_jwst else []
                entries.append(tile_entry.TileEntry(
                    source=self.id, id=identifier,
                    label=f"NEXUS {manifest.get('filter') or ''} tile {index:04d}".strip(),
                    ra=number_of(tile.get("ra_deg")),
                    dec=number_of(tile.get("dec_deg")),
                    shape=(NEXUS_TILE_SIDE, NEXUS_TILE_SIDE),
                    bands=tile_entry.BAND_NAMES if has_lr else ("VIS",),
                    has_jwst=has_jwst, polygon=polygons.get(position),
                    extras={
                        "field_id": field_id, "position": position, "source_index": index,
                        "filter": manifest.get("filter"),
                        "lr_file": lr_file if has_lr else None,
                        "vis_file": euclid_files(tile).get("VIS"),
                        "jwst_file": jwst_file if has_jwst else None,
                        "jwst_bands": jwst_bands,
                        "euclid_tile_index": tile.get("euclid_tile_index"),
                        "legacy_sr": legacy,
                        "legacy_outputs": legacy_outputs.legacy_outputs(legacy),
                    },
                ))
        return entries

    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        path = self.lr_path(entry)
        if path is None:
            raise tile_entry.RealTileError(404, f"{entry.ref} has no cached Euclid LR")
        cube, header = headers.fits_cube(path)
        if cube.shape[-1] == 1:                      # VIS-only (ADU/s) cache
            cube = cube * adu_per_s_to_electrons_factor(
                header_magzero(header, source="NEXUS VIS"), Config.get_band("VIS"))
        return cube, header

    def lr_path(self, entry: tile_entry.TileEntry) -> Path | None:
        relative = entry.extras.get("lr_file") or entry.extras.get("vis_file")
        return _directory(entry) / str(relative) if relative else None

    def lr_header(self, entry: tile_entry.TileEntry) -> fits.Header | None:
        path = self.lr_path(entry)
        return headers.wcs_only_header(headers.read_header(path)) if path else None

    def jwst_planes(self, entry: tile_entry.TileEntry) -> list[dict[str, Any]]:
        if not entry.extras.get("jwst_file"):
            return []
        bands = entry.extras.get("jwst_bands") or [
            {"filter": entry.extras.get("filter") or "JWST", "file": entry.extras["jwst_file"]}]
        return [jwst_plane(_directory(entry) / str(band["file"]), str(band["filter"])) for band in bands]
