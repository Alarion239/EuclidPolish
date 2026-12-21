"""The archive pointings of the noise and population comparisons, as tiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from euclid_polish_lab.eval.real_tiles import archive_fields, headers, tile_entry
from euclid_polish_lab.eval.real_tiles.archive_manifest import TILE_SIZE, ArchiveFieldError
from euclid_polish_lab.eval.real_tiles.tile_source import TileSource
from euclid_polish_lab.io.fs_stamp import stat_key, tree_stamp


class ArchiveTiles(TileSource):
    """The downloaded fields of the archive collection."""

    id = "archive"
    label = "Archive fields"
    description = "220 multipoint 25.6″ archive samples (Synthetic–Real)."

    def stamp(self) -> tuple:
        return (tree_stamp(archive_fields.collection_root(), 1),
                stat_key(archive_fields.source_manifest_path(), "source"))

    def entries(self) -> list[tile_entry.TileEntry]:
        if not archive_fields.manifest_path().is_file():
            return []
        try:
            fields = archive_fields.load_collection().fields
        except ArchiveFieldError as exc:
            raise tile_entry.RealTileError(500, str(exc)) from exc
        shape = (TILE_SIZE, TILE_SIZE)
        return [tile_entry.TileEntry(
            source=self.id, id=f"{field.sample_id:03d}",
            label=(f"Archive {archive_fields.position_field(field)} · pointing "
                   f"{field.source_sample_id + 1} · {field.position_name}"),
            ra=field.ra, dec=field.dec, shape=shape,
            polygon=headers.footprint(headers.read_header(field.path, 1), shape),
            extras={"sample_id": field.sample_id, "parent_id": field.parent_id,
                    "position_name": field.position_name, "stored_field": field.field,
                    "path": str(field.path)},
        ) for field in fields]

    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        try:
            collection = archive_fields.load_collection()
            field = collection.field(int(entry.extras["sample_id"]))
        except ArchiveFieldError as exc:
            raise tile_entry.RealTileError(404, str(exc)) from exc
        try:
            cube = collection.load(field)
        except ArchiveFieldError as exc:
            raise tile_entry.RealTileError(415, str(exc)) from exc
        return cube, headers.wcs_only_header(headers.read_header(field.path, 1))

    def lr_path(self, entry: tile_entry.TileEntry) -> Path:
        return Path(str(entry.extras["path"]))
