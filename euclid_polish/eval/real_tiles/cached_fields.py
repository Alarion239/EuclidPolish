"""The large archive fields that are cached as a grid of tiles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import headers, tile_entry
from euclid_polish.eval.real_tiles.tile_source import TileSource
from euclid_polish.io.fs_stamp import tree_stamp

FIELD_SIZE = 2560
TILE_SIZE = 256
GRID_SIDE = FIELD_SIZE // TILE_SIZE


def field_id(ra: float, dec: float) -> str:
    """Stable, filesystem-safe identity for a field centre."""
    return f"ra{ra:010.5f}_dec{dec:+010.5f}".replace("+", "p").replace("-", "m")


def fields_root() -> Path:
    return Path(Config.EUCLID_INFERENCE_DIR) / "real_fields"


def field_dir(identifier: str) -> Path:
    return fields_root() / identifier


def manifest_path(identifier: str) -> Path:
    return field_dir(identifier) / "manifest.json"


def read_manifest(identifier: str) -> dict[str, Any] | None:
    try:
        with manifest_path(identifier).open() as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def list_fields() -> list[dict[str, Any]]:
    """Every cached real field's manifest (not only the latest), newest first."""
    root = fields_root()
    candidates: list[tuple[float, str, dict[str, Any]]] = []
    if not root.is_dir():
        return []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        manifest = read_manifest(path.name)
        if manifest is not None:
            candidates.append((path.stat().st_mtime, path.name, manifest))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [manifest for _mtime, _name, manifest in candidates]


def latest_field() -> dict[str, Any] | None:
    fields = list_fields()
    return fields[0] if fields else None


class FieldTiles(TileSource):
    """The tiles of the cached fields."""

    id = "field"
    label = "Legacy real fields"
    description = "256″ real fields cut into 100 tiles (legacy inference)."

    def stamp(self) -> tuple:
        return tree_stamp(fields_root(), 2)

    def entries(self) -> list[tile_entry.TileEntry]:
        entries = []
        for manifest in list_fields():
            field_id = str(manifest.get("field_id") or "")
            if not tile_entry.TILE_ID.fullmatch(field_id):
                continue
            directory = field_dir(field_id)
            header = headers.read_header(directory / "original_stack.fits")
            tile = int(manifest.get("tile_size", TILE_SIZE) or TILE_SIZE)
            side = int(manifest.get("grid_side", GRID_SIDE) or GRID_SIDE)
            count = int(manifest.get("count", side * side) or 0)
            for index in range(count):
                row, col = divmod(index, side)
                tile_header = headers.shifted_header(header, col * tile, row * tile)
                wcs = headers.celestial(tile_header)
                ra, dec = headers.centre(wcs, (tile, tile))
                if not (directory / "cubes" / f"lr_{index:03d}.npy").is_file():
                    continue
                entries.append(tile_entry.TileEntry(
                    source=self.id, id=f"{field_id}-{index:03d}",
                    label=f"Field {field_id} · tile {index + 1:03d} (row {row + 1}, col {col + 1})",
                    ra=ra, dec=dec, shape=(tile, tile),
                    polygon=headers.footprint(tile_header, (tile, tile)),
                    extras={"field_id": field_id, "tile": index},
                ))
        return entries

    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        field_id, index = str(entry.extras["field_id"]), int(entry.extras["tile"])
        directory = field_dir(field_id)
        cube = np.load(directory / "cubes" / f"lr_{index:03d}.npy").astype(np.float32)
        manifest = read_manifest(field_id) or {}
        tile = int(manifest.get("tile_size", TILE_SIZE) or TILE_SIZE)
        side = int(manifest.get("grid_side", GRID_SIDE) or GRID_SIDE)
        row, col = divmod(index, side)
        stack = headers.read_header(directory / "original_stack.fits")
        return cube, headers.shifted_header(stack, col * tile, row * tile)

    def lr_path(self, entry: tile_entry.TileEntry) -> Path | None:
        """The stack of the whole field that the tile was cut from."""
        return field_dir(str(entry.extras["field_id"])) / "original_stack.fits"
