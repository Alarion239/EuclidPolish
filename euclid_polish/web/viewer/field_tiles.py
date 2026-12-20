"""``real-field``: the tiles of one cached Euclid field and their SRs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import (
    cached_fields,
)
from euclid_polish.image.wcs_keywords import scaled_wcs_keywords, shifted_wcs_keywords
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, as_hwc
from euclid_polish.web.viewer.headers import file_wcs, world_centre


def _manifest(params: dict[str, str]) -> dict[str, Any]:
    identifier = (params.get("field") or "").strip()
    if identifier:
        try:
            with cached_fields.manifest_path(identifier).open() as f:
                return json.load(f)
        except (OSError, ValueError):
            raise ViewerError(404, "real field not cached") from None
    manifest = cached_fields.latest_field()
    if manifest is None:
        raise ViewerError(404, "no real Euclid field cached")
    return manifest


def _geometry(manifest: Mapping[str, Any]) -> tuple[int, int]:
    """``(tile_size, grid_side)`` of a cached field (LR pixels, tiles/side)."""
    tile = int(manifest.get("tile_size", cached_fields.TILE_SIZE) or cached_fields.TILE_SIZE)
    side = int(manifest.get("grid_side", cached_fields.GRID_SIDE) or cached_fields.GRID_SIDE)
    return tile, side


def _tile_wcs(manifest: Mapping[str, Any], index: int) -> dict[str, Any] | None:
    """LR WCS of one tile: the field's ``original_stack.fits`` WCS shifted by
    the tile's pixel offset (tiles are ``tile_size`` squares, row-major)."""
    field = file_wcs(cached_fields.field_dir(str(manifest["field_id"]))
                      / "original_stack.fits")
    tile, side = _geometry(manifest)
    row, col = divmod(int(index), side)
    return shifted_wcs_keywords(field, dx=col * tile, dy=row * tile)


#: Labels of the SR cubes a field can hold beside its LR, by file prefix. ``sr``
#: is the mean of the networks that ran; ``comb_*`` combined them.
_SR_LABELS = {
    "sr": "SR (mean)",
    "comb_spatial_gate": "spatial gate (convolutional, convex)",
    "comb_raw_incremental_minmeanmax_rbf": "minibatched convex all-asinh RBF",
    "comb_raw_incremental_frozen_minmeanmax_rbf": "frozen-block convex all-asinh RBF",
}


def _cube_path(manifest: Mapping[str, Any], tier: str, index: int) -> Path:
    return (cached_fields.field_dir(str(manifest["field_id"])) / "cubes"
            / f"{tier}_{index:03d}.npy")


def _meta(params: dict[str, str]) -> dict[str, Any]:
    manifest = _manifest(params)
    labels = list(manifest.get("member_labels", []) or [])
    saved = {"lr": "LR", **_SR_LABELS, **{f"member{i}": f"SR {lb}" for i, lb in enumerate(labels)}}
    tiers = [{"key": key, "label": label, "unit": "e-",
              **({"hidden": True} if key.startswith("member") else {})}
             for key, label in saved.items()
             if _cube_path(manifest, key, 0).is_file()]
    keys = [t["key"] for t in tiers]
    count = int(manifest.get("count", 0) or 0)
    tile, side = _geometry(manifest)
    identifier = str(manifest.get("field_id", ""))
    objects = []
    for i in range(count):
        centre = world_centre(_tile_wcs(manifest, i), tile, tile)
        objects.append({
            "id": f"{identifier}/{i:03d}",
            "label": f"tile {i + 1:03d} · row {i // side + 1}, col {i % side + 1}",
            "tiers": keys,
            **({"ra": centre[0], "dec": centre[1]} if centre else {}),
        })
    return {
        "count": count, "tiers": tiers, "default_tier": "sr" if "sr" in keys else "lr",
        "band_names": list(BAND_NAMES), "member_labels": labels, "objects": objects,
    }


def _cube(index: int, tier: str, params: dict[str, str]):
    manifest = _manifest(params)
    count = int(manifest.get("count", 0) or 0)
    if index < 0 or index >= count:
        raise ViewerError(404, "tile index out of range")
    path = _cube_path(manifest, tier, index)
    if not path.is_file():
        raise ViewerError(404, f"{tier} cube is not cached")
    cube = as_hwc(np.load(path), layout="hwc")
    labels = list(manifest.get("member_labels", []) or [])
    if tier.startswith("member") and tier[6:].isdigit():
        mi = int(tier[6:])
        label = f"SR {labels[mi]}" if mi < len(labels) else tier
    else:
        label = "LR" if tier == "lr" else _SR_LABELS.get(tier, tier)
    is_lr = tier.lower() == "lr"
    tier_scale = (Config.VIS_PIXEL_SCALE_ARCSEC if is_lr
                  else Config.DEFAULT_PIXEL_SCALE)
    lr_wcs = _tile_wcs(manifest, index)
    return cube, {"label": f"{label} · tile {index + 1:03d}",
                  "asinh": float(Config.STRETCH_SCALE_E),
                  "pixscale": float(tier_scale),
                  "unit": "e-",
                  "wcs": lr_wcs if is_lr else scaled_wcs_keywords(lr_wcs, 2)}


COLLECTION = Collection("real-field", _meta, _cube)
