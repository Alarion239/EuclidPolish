"""The model outputs of a tile: the output store joined with the older files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish_lab.eval.real_tiles import headers, listing, tile_entry
from euclid_polish_lab.eval.stored_models import locations, model_specs, output_store


def _pick(store: Mapping[str, Any] | None, legacy: Mapping[str, Any] | None,
          current: str | None) -> Mapping[str, Any] | None:
    """The store output wins unless only the legacy SR is current."""
    if store is None or legacy is None:
        return store if store is not None else legacy
    if current and store.get("fingerprint") != current and legacy.get("fingerprint") == current:
        return legacy
    return store


def tile_outputs(entry: tile_entry.TileEntry, current: Mapping[str, str | None] | None = None
                 ) -> dict[str, dict[str, Any]]:
    """``{spec: sidecar}`` of every model output of a tile: the output store
    plus the tile's legacy SRs (``legacy: true``, read in place). Where both
    hold a spec the store wins, unless ``current`` (``{spec: fingerprint}``)
    shows that only the legacy SR is current."""
    store = output_store.list_outputs(entry.source, entry.id)
    legacy = entry.extras.get("legacy_outputs") or {}
    out: dict[str, dict[str, Any]] = {}
    for spec in list(store) + [spec for spec in legacy if spec not in store]:
        chosen = _pick(store.get(spec), legacy.get(spec), (current or {}).get(spec))
        if chosen is not None:
            out[spec] = {"legacy": False, **dict(chosen)}
    return out


def load_output(entry: tile_entry.TileEntry, spec: str, *, current: str | None = None
                ) -> tuple[np.ndarray, fits.Header, dict[str, Any]]:
    """``(SR cube (2H, 2W, C) electrons, SR header, sidecar)`` of one spec on
    a tile — the store output or the legacy SR (:func:`tile_outputs` rules,
    ``current`` = the spec's fingerprint now). A legacy SR's header is the
    LR WCS ×2 (:func:`.output_store.sr_header`), never the file's own.
    :class:`FileNotFoundError` when the spec has no output on the tile."""
    spec = model_specs.canonical_spec(spec)
    store = output_store.list_outputs(entry.source, entry.id).get(spec)
    legacy = (entry.extras.get("legacy_outputs") or {}).get(spec)
    chosen = _pick(store, legacy, current)
    if chosen is None:
        raise FileNotFoundError(f"no {spec} output for {entry.ref}")
    if not chosen.get("legacy"):
        cube, header, meta = output_store.load_output(entry.source, entry.id, spec)
        return cube, header, {"legacy": False, **meta}
    cube, _header_unused = headers.fits_cube(Path(str(chosen["path"])))
    header = output_store.sr_header(listing.lr_header(entry))
    header["BUNIT"] = ("electron", "SR electrons per SR pixel")
    header["SPEC"] = (spec[:68], "model spec")
    header["LEGACYSR"] = (str(chosen.get("file") or "")[:68], "pre-C9 SR file (read in place)")
    return cube, header, dict(chosen)


def disk_usage(entry: tile_entry.TileEntry) -> dict[str, int]:
    """Bytes a tile occupies: the directory of its own, its model
    outputs, its member-SR cache and its legacy SR files (NEXUS / pair
    inference); ``total_bytes`` sums them."""
    def size(path: Path) -> int:
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

    directory = listing.tile_source(entry.source).own_directory(entry)
    own = size(directory) if directory is not None else 0
    outputs = size(locations.output_dir(entry.source, entry.id))
    cache = size(locations.member_cache_dir(entry.source, entry.id))
    legacy = sum(size(Path(str(record["path"])))
                 for record in (entry.extras.get("legacy_outputs") or {}).values())
    return {"tile_bytes": own, "output_bytes": outputs, "cache_bytes": cache,
            "legacy_bytes": legacy, "total_bytes": own + outputs + cache + legacy}


def output_path(entry: tile_entry.TileEntry, spec: str, meta: Mapping[str, Any]) -> Path | None:
    """The FITS file one model output of a tile lives in (the store's
    ``<slug>.fits`` or a legacy SR read in place; ``None`` when missing)."""
    if meta.get("legacy"):
        raw = meta.get("path")
        path = Path(str(raw)) if raw else None
    else:
        name = meta.get("file")
        path = locations.output_dir(entry.source, entry.id) / str(name) if name else None
    return path if path is not None and path.is_file() else None
