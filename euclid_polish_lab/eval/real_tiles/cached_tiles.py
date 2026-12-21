"""Single tiles cut out of the archive by position."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.io import tolerant
from euclid_polish_lab.eval.real_tiles import cached_fields, headers, tile_entry
from euclid_polish_lab.eval.real_tiles.tile_source import TileSource
from euclid_polish_lab.io.fs_stamp import tree_stamp

TILE_SIDE = 256


def tiles_root() -> Path:
    return Path(Config.EUCLID_INFERENCE_DIR) / "real_tiles"


def real_tile_id(ra: float, dec: float) -> str:
    return cached_fields.field_id(float(ra), float(dec))


class CachedTiles(TileSource):
    """The tiles that the atlas cached."""

    id = "tile"
    label = "Cached 25.6″ tiles"
    description = "Four-band Euclid tiles cached anywhere in Q1 from the atlas."

    def stamp(self) -> tuple:
        return tree_stamp(tiles_root(), 2)

    def entries(self) -> list[tile_entry.TileEntry]:
        root = tiles_root()
        if not root.is_dir():
            return []
        entries = []
        for directory in sorted(root.iterdir(), key=lambda path: path.name):
            manifest = tolerant.read_json(directory / "manifest.json") if directory.is_dir() else None
            if not manifest or not (directory / "lr_e.npy").is_file():
                continue
            rows, columns = (manifest.get("shape") or (TILE_SIDE, TILE_SIDE))[:2]
            entries.append(tile_entry.TileEntry(
                source=self.id, id=directory.name,
                label=str(manifest.get("label") or "").strip()
                or f"Tile {float(manifest['ra']):.5f}, {float(manifest['dec']):+.5f}",
                ra=float(manifest["ra"]), dec=float(manifest["dec"]),
                shape=(rows, columns),
                polygon=manifest.get("polygon"),
                extras={"euclid_tile_index": manifest.get("euclid_tile_index"),
                        "created": manifest.get("created"), "size_arcsec": manifest.get("size_arcsec"),
                        "group": manifest.get("group")},
            ))
        return entries

    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        directory = self.own_directory(entry)
        cube = np.load(directory / "lr_e.npy").astype(np.float32)
        return cube, headers.wcs_only_header(headers.read_header(directory / "lr.fits"))

    def lr_path(self, entry: tile_entry.TileEntry) -> Path | None:
        return self.own_directory(entry) / "lr.fits"

    def own_directory(self, entry: tile_entry.TileEntry) -> Path:
        return tiles_root() / entry.id
