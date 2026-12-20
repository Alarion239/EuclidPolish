"""The tiles of every source, listed once and read by name."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import (
    archive_fields,
    archive_tiles,
    cached_fields,
    cached_tiles,
    catalog_targets,
    headers,
    nexus,
    pairs,
    poster,
    tile_entry,
)
from euclid_polish.io.fs_stamp import stat_key, tree_stamp
from euclid_polish.sky.observation import q1_mer_tiles

_LISTERS: dict[str, Callable[[], list[tile_entry.TileEntry]]] = {
    "nexus": nexus.entries, "tile": cached_tiles.entries, "field": cached_fields.entries,
    "archive": archive_tiles.entries, "eval": catalog_targets.entries, "poster": poster.entries,
    "pair": pairs.entries,
}
_LOADERS: dict[str, Callable[[tile_entry.TileEntry], tuple[np.ndarray, fits.Header | None]]] = {
    "nexus": nexus.load, "tile": cached_tiles.load, "field": cached_fields.load,
    "archive": archive_tiles.load, "eval": catalog_targets.load, "poster": poster.load,
    "pair": pairs.load,
}

#: What each lister reads, as a cheap on-disk stamp (tens of ``stat`` calls):
#: manifests, the tile directories (their mtimes move when a file is added
#: or atomically rewritten) — never pixels or headers.
_STAMPS: dict[str, Callable[[], tuple]] = {
    "nexus": lambda: tree_stamp(nexus.nexus_field_root(), 2),
    "tile": lambda: tree_stamp(cached_tiles.tiles_root(), 2),
    "field": lambda: tree_stamp(cached_fields.fields_root(), 2),
    "archive": lambda: (tree_stamp(archive_fields.collection_root(), 1),
                        stat_key(archive_fields.source_manifest_path(), "source")),
    "eval": catalog_targets.stamp,
    "poster": lambda: tree_stamp(poster.poster_root(), 1),
    "pair": lambda: tree_stamp(pairs.pair_root(), 2),
}


def source_stamp(source: str) -> tuple:
    """The on-disk stamp of one source's listing (see :data:`_STAMPS`)."""
    return _STAMPS[tile_entry.check_source(source)]()


def sources_stamp() -> tuple:
    """The stamps of every source (the experiments layer resolves any ref)."""
    return tuple(source_stamp(source) for source in tile_entry.SOURCES)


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
    tile_entry.check_source(source)
    # The stamp is taken BEFORE listing: a write racing the listing leaves
    # a newer stamp on disk, so the next call lists again.
    stamp = source_stamp(source)
    with _LIST_LOCK:
        cached = _LIST_CACHE.get(source)
    if cached is not None and cached[0] == stamp:
        return list(cached[1])
    entries = _LISTERS[source]()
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
    cube, header = _LOADERS[entry.source](entry)
    return tile_entry.RealTile(entry=entry, lr_e=np.ascontiguousarray(cube, np.float32),
                               wcs_header=headers.wcs_only_header(header) if header is not None else None)


def parse_refs(raw: str | list[str]) -> list[tuple[str, str]]:
    """``source/id`` references (comma list) → validated pairs, order kept."""
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[tuple[str, str]] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        source, _, identifier = text.partition("/")
        pair = (tile_entry.check_source(source), tile_entry.check_id(identifier))
        if pair not in out:
            out.append(pair)
    return out


def jwst_planes(entry: tile_entry.TileEntry) -> list[dict[str, Any]]:
    """Native JWST images of a tile: ``[{band, data (H, W), header, unit}]``."""
    if entry.source == "nexus" and entry.extras.get("jwst_file"):
        directory = nexus.nexus_field_root() / str(entry.extras["field_id"])
        bands = entry.extras.get("jwst_bands") or [
            {"filter": entry.extras.get("filter") or "JWST", "file": entry.extras["jwst_file"]}]
        planes = []
        for band in bands:
            data, header = headers.fits_cube(directory / str(band["file"]))
            planes.append({"band": str(band["filter"]), "data": data[..., 0],
                           "header": header, "unit": "MJy/sr"})
        return planes
    if entry.source == "pair":
        directory = pairs.pair_root() / entry.id
        planes = []
        for band in entry.extras.get("jwst_bands") or []:
            relative = band.get("file")
            if not relative or not (directory / str(relative)).is_file():
                continue
            data, header = headers.fits_cube(directory / str(relative))
            planes.append({"band": str(band.get("filter") or "JWST"), "data": data[..., 0],
                           "header": header, "unit": "MJy/sr"})
        return planes
    return []


def required_lr_header(entry: tile_entry.TileEntry) -> fits.Header:
    """:func:`lr_header` of a tile that must have one; :class:`RealTileError` otherwise."""
    header = lr_header(entry)
    if header is None:
        raise tile_entry.RealTileError(404, f"{entry.ref} has no sky coordinates")
    return header


def lr_header(entry: tile_entry.TileEntry) -> fits.Header | None:
    """The celestial WCS of a tile's LR grid, without loading its pixels
    where the source allows (NEXUS / pair headers, poster construction)."""
    if entry.source in ("nexus", "pair"):
        directory = (nexus.nexus_field_root() / str(entry.extras["field_id"])
                     if entry.source == "nexus" else pairs.pair_root() / entry.id)
        relative = entry.extras.get("lr_file") or entry.extras.get("vis_file")
        return headers.wcs_only_header(headers.read_header(directory / str(relative))) if relative else None
    if entry.source == "poster":
        primary = headers.read_header(poster.poster_root() / str(entry.extras["file"]), 0)
        if primary is None or entry.shape is None:
            return None
        return poster.poster_wcs_header(primary, entry.shape)
    return get_tile(entry.source, entry.id, entry=entry).wcs_header


def sources_payload() -> dict[str, Any]:
    """``GET /api/real/sources``."""
    out = []
    for source in tile_entry.SOURCES:
        try:
            entries = list_entries(source)
            reason = None
        except Exception as exc:  # noqa: BLE001 - one broken source must not hide the others
            entries, reason = [], f"{type(exc).__name__}: {exc}"
        out.append({
            "id": source, **tile_entry.SOURCE_INFO[source], "count": len(entries),
            "model_ready": sum(entry.model_ready for entry in entries),
            "has_jwst": any(entry.has_jwst for entry in entries),
            "ready": bool(entries), "reason": reason,
        })
    return {"sources": out}


def lr_path(entry: tile_entry.TileEntry) -> Path | None:
    """The FITS file a tile's LR is read from (``None`` when it is not one
    FITS file on disk): what "Open in Files" opens. A legacy-field tile names
    its whole field's stack, an archive sample its archive FITS."""
    if entry.source == "nexus":
        relative = entry.extras.get("lr_file") or entry.extras.get("vis_file")
        path = (nexus.nexus_field_root() / str(entry.extras.get("field_id") or "")
                / str(relative)) if relative else None
    elif entry.source == "pair":
        relative = entry.extras.get("lr_file") or entry.extras.get("vis_file")
        path = pairs.pair_root() / entry.id / str(relative) if relative else None
    elif entry.source == "tile":
        path = cached_tiles.tiles_root() / entry.id / "lr.fits"
    elif entry.source == "field":
        path = cached_fields.field_dir(str(entry.extras.get("field_id") or "")) / "original_stack.fits"
    elif entry.source == "archive":
        path = Path(str(entry.extras["path"])) if entry.extras.get("path") else None
    elif entry.source == "eval":
        path = Path(Config.EVAL_RESULTS_DIR) / entry.id / "original_stack.fits"
    elif entry.source == "poster":
        path = poster.poster_root() / str(entry.extras.get("file") or "")
    else:
        path = None
    return path if path is not None and path.is_file() else None


def entries_containing(ra: float, dec: float, *, sources: tuple[str, ...] = tile_entry.SOURCES
                       ) -> list[tile_entry.TileEntry]:
    """Real tiles whose footprint polygon contains a sky position."""
    out = []
    for source in sources:
        with contextlib.suppress(Exception):
            for entry in list_entries(source):
                if entry.polygon and q1_mer_tiles.point_in_polygon(
                        ra, dec, [(corner[0], corner[1]) for corner in entry.polygon]):
                    out.append(entry)
    return out
