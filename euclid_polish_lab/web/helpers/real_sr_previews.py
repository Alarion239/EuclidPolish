"""Previews of the cached production SRs of real tiles, for Home's strip.

The output store and the older SRs that lie beside their tiles (the ones Sky counts); nothing here runs a
model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

from euclid_polish.config import Config
from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.eval.real_tiles import listing, tile_results
from euclid_polish_lab.eval.stored_models import locations, model_list, model_specs, output_store
from euclid_polish_lab.web.helpers import nexus_plates

DEFAULT_LIMIT = 6
MAX_LIMIT = 24
DEFAULT_SIDE = 240
_MIN_SIDE, _MAX_SIDE = 64, 640


def real_sr_items(limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """The newest cached production SRs: ``{total, items:[{ref, source, id,
    source_label, label, created, state, made_by, thumb}]}``. ``made_by`` is the
    number of the one model that made the image, when the record says."""
    current = model_list.current_fingerprints()
    outputs = _production_outputs(current.get(model_specs.SPEC_PRODUCTION))
    items = []
    for meta in outputs[:max(0, limit)]:
        source, identifier = str(meta["source"]), str(meta["id"])
        items.append({
            "ref": f"{source}/{identifier}", "source": source, "id": identifier,
            "source_label": (
                listing.TILE_SOURCES[source].label if source in listing.TILE_SOURCES else source),
            "label": meta.get("label"), "created": meta.get("created"),
            "state": output_store.output_state(meta, current),
            "made_by": _made_by(meta),
            "thumb": f"/api/figures/real-sr/{source}/{identifier}.jpg",
        })
    return {"total": len(outputs), "items": items}


def _made_by(meta: Mapping[str, Any]) -> str | None:
    labels = meta.get("member_labels") or []
    found = re.match(r"(\d+)(?:\D|$)", str(labels[0])) if len(labels) == 1 else None
    return found.group(1) if found else None


def _production_outputs(current: str | None) -> list[dict[str, Any]]:
    """The record of every production output that has its image, newest first."""
    slug = model_specs.spec_slug(model_specs.SPEC_PRODUCTION)
    outputs: dict[tuple[str, str], dict[str, Any]] = {}
    for sidecar in locations.outputs_root().glob(f"*/*/{slug}.json"):
        meta = read_json(sidecar)
        if meta is None or not (sidecar.parent / str(meta.get("file") or f"{slug}.fits")).is_file():
            continue
        source, identifier = sidecar.parent.parent.name, sidecar.parent.name
        outputs[source, identifier] = {"source": source, "id": identifier} | meta
    for source in listing.TILE_SOURCES:
        for entry in listing.list_entries(source):
            if model_specs.SPEC_PRODUCTION not in (entry.extras.get("legacy_outputs") or {}):
                continue
            chosen = tile_results.tile_outputs(entry, {model_specs.SPEC_PRODUCTION: current})[
                model_specs.SPEC_PRODUCTION]
            outputs[entry.source, entry.id] = chosen | {"source": entry.source, "id": entry.id}
    return sorted(outputs.values(), key=lambda meta: str(meta.get("created") or ""), reverse=True)


def real_sr_thumbnail(source: str, identifier: str, side: int = DEFAULT_SIDE) -> bytes:
    """A colour JPEG (the viewer's Temp rendering, longest side ≤ ``side``) of one cached production SR.

    Raises
    ------
    FileNotFoundError
        When the tile has no cached production SR.
    """
    path = locations.output_dir(source, identifier) / (
        f"{model_specs.spec_slug(model_specs.SPEC_PRODUCTION)}.fits")
    legacy = _legacy_entry(source, identifier)
    if legacy is not None:
        current = model_list.current_fingerprints().get(model_specs.SPEC_PRODUCTION)
        chosen = tile_results.tile_outputs(legacy, {model_specs.SPEC_PRODUCTION: current})[
            model_specs.SPEC_PRODUCTION]
        if chosen.get("legacy"):
            path = Path(str(chosen["path"]))
        else:
            legacy = None
    if not path.is_file():
        raise FileNotFoundError(f"no cached production SR for {source}/{identifier}")
    return _rendered_thumbnail(
        path, path.stat().st_mtime_ns, source, identifier, max(_MIN_SIDE, min(int(side), _MAX_SIDE)),
        legacy is not None)


def _legacy_entry(source: str, identifier: str):
    """The tile, when it has an older production SR beside it; else None."""
    if source not in listing.TILE_SOURCES:
        return None
    return next((entry for entry in listing.list_entries(source)
                 if entry.id == identifier
                 and model_specs.SPEC_PRODUCTION in (entry.extras.get("legacy_outputs") or {})), None)


@lru_cache(maxsize=48)
def _rendered_thumbnail(
    _path: Path, _mtime_ns: int, source: str, identifier: str, side: int, legacy: bool,
) -> bytes:
    """The path and its time are in the key only: a new output is drawn again."""
    if legacy:
        cube = tile_results.load_output(listing.get_entry(source, identifier), model_specs.SPEC_PRODUCTION)[0]
    else:
        cube = output_store.load_output(source, identifier, model_specs.SPEC_PRODUCTION)[0]
    bands = tuple(Config.LR_INPUT_BAND_NAMES[:cube.shape[-1]])
    image, _style = nexus_plates.panel_image(
        _block_mean(np.nan_to_num(cube), side), {"bands": bands, "asinh": Config.STRETCH_SCALE_E}, "temp")
    pixels = np.asarray(image, np.float32)
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=-1)
    picture = PILImage.fromarray((np.clip(pixels[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")
    picture.thumbnail((side, side), PILImage.Resampling.LANCZOS)
    buffer = BytesIO()
    picture.save(buffer, format="JPEG", quality=85, optimize=True)
    return buffer.getvalue()


def _block_mean(cube: np.ndarray, side: int) -> np.ndarray:
    """Shrink ``(H, W, C)`` by an integer block mean to roughly 2× ``side``."""
    factor = max(1, min(cube.shape[0], cube.shape[1]) // max(1, 2 * side))
    if factor == 1:
        return cube
    rows, columns = cube.shape[0] // factor, cube.shape[1] // factor
    trimmed = cube[:rows * factor, :columns * factor]
    return trimmed.reshape(rows, factor, columns, factor, -1).mean(axis=(1, 3))
