"""The tiles of every source, listed once and read by name."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish_lab.eval.real_tiles import headers, tile_entry
from euclid_polish_lab.eval.real_tiles.archive_tiles import ArchiveTiles
from euclid_polish_lab.eval.real_tiles.cached_fields import FieldTiles
from euclid_polish_lab.eval.real_tiles.cached_tiles import CachedTiles
from euclid_polish_lab.eval.real_tiles.catalog_targets import CatalogTargets
from euclid_polish_lab.eval.real_tiles.nexus import NexusTiles
from euclid_polish_lab.eval.real_tiles.pairs import PairTiles
from euclid_polish_lab.eval.real_tiles.poster import PosterTargets
from euclid_polish_lab.eval.real_tiles.tile_source import TileSource
from euclid_polish_lab.sky.observation import q1_mer_tiles

#: Every source by its id, in the order the pages show them.
TILE_SOURCES: dict[str, TileSource] = {source.id: source for source in (
    NexusTiles(), CachedTiles(), FieldTiles(), ArchiveTiles(), CatalogTargets(), PosterTargets(),
    PairTiles())}


def tile_source(source: str) -> TileSource:
    """The source of that id; :class:`~.tile_entry.RealTileError` (404) when there is none."""
    found = TILE_SOURCES.get(source)
    if found is None:
        raise tile_entry.RealTileError(404, f"unknown real-tile source {source!r}")
    return found


def source_stamp(source: str) -> tuple:
    """The on-disk stamp of one source's listing (:meth:`.TileSource.stamp`)."""
    return tile_source(source).stamp()


def sources_stamp() -> tuple:
    """The stamps of every source (the experiments layer resolves any ref)."""
    return tuple(source_stamp(source) for source in TILE_SOURCES)


#: ``source`` → (stamp, entries). A listing is re-read only when its
#: :func:`source_stamp` changes (or after :func:`invalidate`): a warm atlas
#: click never re-reads FITS headers, however long the server idled.
_LIST_CACHE: dict[str, tuple[tuple, list[tile_entry.TileEntry]]] = {}
_LIST_LOCK = threading.Lock()


def invalidate(source: str | None = None) -> None:
    """Forget cached listings (all sources, or one)."""
    with _LIST_LOCK:
        if source is None:
            _LIST_CACHE.clear()
        else:
            _LIST_CACHE.pop(source, None)


def list_entries(source: str) -> list[tile_entry.TileEntry]:
    """Every tile of one source (cheap: no pixels; memoised on its stamp)."""
    # The stamp is taken BEFORE listing: a write racing the listing leaves
    # a newer stamp on disk, so the next call lists again.
    stamp = source_stamp(source)
    with _LIST_LOCK:
        cached = _LIST_CACHE.get(source)
    if cached is not None and cached[0] == stamp:
        return list(cached[1])
    entries = tile_source(source).entries()
    with _LIST_LOCK:
        _LIST_CACHE[source] = (stamp, entries)
    return list(entries)


def get_entry(source: str, identifier: str) -> tile_entry.TileEntry:
    tile_entry.check_id(identifier)
    for entry in list_entries(source):
        if entry.id == identifier:
            return entry
    raise tile_entry.RealTileError(404, f"unknown real tile {source}/{identifier}")


def get_tile(source: str, identifier: str, *, entry: tile_entry.TileEntry | None = None
             ) -> tile_entry.RealTile:
    """Load one tile's LR (electrons, ``(H, W, C)``) and its WCS header."""
    entry = entry or get_entry(source, identifier)
    cube, header = tile_source(entry.source).load(entry)
    return tile_entry.RealTile(entry=entry, lr_e=np.ascontiguousarray(cube, np.float32),
                               wcs_header=headers.wcs_only_header(header))


def parse_refs(raw: str | list[str]) -> list[tuple[str, str]]:
    """``source/id`` references (comma list) → validated pairs, order kept."""
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[tuple[str, str]] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        source, _, identifier = text.partition("/")
        pair = (tile_source(source).id, tile_entry.check_id(identifier))
        if pair not in out:
            out.append(pair)
    return out


def jwst_planes(entry: tile_entry.TileEntry) -> list[dict[str, Any]]:
    """Native JWST images of a tile: ``[{band, data (H, W), header, unit}]``."""
    return tile_source(entry.source).jwst_planes(entry)


def lr_header(entry: tile_entry.TileEntry) -> fits.Header | None:
    """The celestial WCS of a tile's LR grid, without loading its pixels where the source allows."""
    return tile_source(entry.source).lr_header(entry)


def required_lr_header(entry: tile_entry.TileEntry) -> fits.Header:
    """:func:`lr_header` of a tile that must have one; :class:`~.tile_entry.RealTileError` otherwise."""
    header = lr_header(entry)
    if header is None:
        raise tile_entry.RealTileError(404, f"{entry.ref} has no sky coordinates")
    return header


def lr_path(entry: tile_entry.TileEntry) -> Path | None:
    """The FITS file that "Open in Files" opens for a tile, ``None`` when it is not on disk.

    A tile of a cached field names the stack of the whole field.
    """
    path = tile_source(entry.source).lr_path(entry)
    return path if path is not None and path.is_file() else None


def entries_containing(source: str, ra: float, dec: float) -> list[tile_entry.TileEntry]:
    """The tiles of one source whose footprint contains a sky position."""
    return [entry for entry in list_entries(source)
            if entry.polygon and q1_mer_tiles.point_in_polygon(
                ra, dec, [(corner[0], corner[1]) for corner in entry.polygon])]
