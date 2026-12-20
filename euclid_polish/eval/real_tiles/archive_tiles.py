"""The archive pointings of the noise and population comparisons, as tiles."""

from __future__ import annotations

import numpy as np
from astropy.io import fits

from euclid_polish.eval.real_tiles import archive_fields, headers, tile_entry


def _archive_fields() -> list[archive_fields.ArchiveField]:
    if not archive_fields.manifest_path().is_file():
        return []
    try:
        return list(archive_fields.iter_fields())
    except (archive_fields.ArchiveFieldError, OSError, ValueError, KeyError, TypeError):
        return []


def entries() -> list[tile_entry.TileEntry]:
    entries = []
    for sample in _archive_fields():
        header = headers.read_header(sample.path, 1)
        entries.append(tile_entry.TileEntry(
            source="archive", id=f"{sample.sample_id:03d}",
            label=(f"Archive {archive_fields.position_field(sample)} · pointing "
                   f"{sample.source_sample_id + 1} · {sample.position_name}"),
            ra=float(sample.ra), dec=float(sample.dec),
            shape=(archive_fields.TILE_SIZE, archive_fields.TILE_SIZE),
            polygon=headers.footprint(header, (archive_fields.TILE_SIZE, archive_fields.TILE_SIZE)),
            extras={"sample_id": sample.sample_id, "parent_id": sample.parent_id,
                    "position_name": sample.position_name, "stored_field": sample.field,
                    "path": str(sample.path)},
        ))
    return entries


def load(entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
    sample_id = int(entry.extras["sample_id"])
    sample = next((item for item in _archive_fields() if item.sample_id == sample_id), None)
    if sample is None:
        raise tile_entry.RealTileError(404, f"archive sample {sample_id} is unavailable")
    try:
        cube = archive_fields.load_field(sample)      # ADU/s → e⁻ (MAGZERO) per band
    except archive_fields.ArchiveFieldError as exc:
        raise tile_entry.RealTileError(415, str(exc)) from exc
    return cube, headers.wcs_only_header(headers.read_header(sample.path, 1))
