"""``real-field``: the tiles of one cached Euclid field and their SRs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.eval.real_tiles import cached_fields
from euclid_polish_lab.image.wcs_keywords import scaled_wcs_keywords, shifted_wcs_keywords
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError
from euclid_polish_lab.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    LR_PIXEL_SCALE,
    SR_PIXEL_SCALE,
    as_hwc,
)
from euclid_polish_lab.web.viewer.headers import file_wcs, world_center

#: Names of the cubes that a field can hold, by the start of their file name. Fields on disk hold the mean of
#: several networks (``sr``) and the output of networks that combined them (``comb_*``); both still open.
_CUBE_LABELS = {
    "lr": "LR",
    "sr": "SR (mean)",
    "comb_spatial_gate": "spatial gate (convolutional, convex)",
    "comb_raw_incremental_minmeanmax_rbf": "minibatched convex all-asinh RBF",
    "comb_raw_incremental_frozen_minmeanmax_rbf": "frozen-block convex all-asinh RBF",
}


def _manifest(params: Params) -> dict[str, Any]:
    """The manifest of the field in the request, of the newest one when it names none."""
    identifier = (params.get("field") or "").strip()
    if identifier:
        manifest = read_json(cached_fields.manifest_path(identifier))
        if manifest is None:
            raise ViewerError(404, "real field not cached")
        return manifest
    manifest = cached_fields.latest_field()
    if manifest is None:
        raise ViewerError(404, "no real Euclid field cached")
    return manifest


@dataclass(frozen=True)
class _Field:
    """A cached field: ``side`` × ``side`` square tiles of ``tile`` LR pixels, numbered row by row."""

    identifier: str
    tile: int
    side: int
    count: int
    member_labels: list[str]

    @classmethod
    def of(cls, manifest: dict[str, Any]) -> _Field:
        return cls(
            identifier=str(manifest.get("field_id", "")),
            tile=int(manifest.get("tile_size") or cached_fields.TILE_SIZE),
            side=int(manifest.get("grid_side") or cached_fields.GRID_SIDE),
            count=int(manifest.get("count") or 0),
            member_labels=list(manifest.get("member_labels") or []),
        )

    @property
    def cube_labels(self) -> dict[str, str]:
        return _CUBE_LABELS | {f"member{i}": f"SR {label}" for i, label in enumerate(self.member_labels)}

    def cube_path(self, tier: str, index: int) -> Path:
        return cached_fields.field_dir(self.identifier) / "cubes" / f"{tier}_{index:03d}.npy"

    def lr_wcs(self, index: int) -> dict[str, Any] | None:
        """The LR WCS of a tile: that of the stack of the whole field, moved to the tile's corner."""
        row, column = divmod(index, self.side)
        stack = file_wcs(cached_fields.field_dir(self.identifier) / "original_stack.fits")
        return shifted_wcs_keywords(stack, dx=column * self.tile, dy=row * self.tile)


def _meta(params: Params) -> dict[str, Any]:
    field = _Field.of(_manifest(params))
    labels = {key: label for key, label in field.cube_labels.items() if field.cube_path(key, 0).is_file()}
    objects = []
    for index in range(field.count):
        center = world_center(field.lr_wcs(index), field.tile, field.tile)
        objects.append({
            "id": f"{field.identifier}/{index:03d}",
            "label": f"tile {index + 1:03d} · row {index // field.side + 1}, col {index % field.side + 1}",
            "tiers": list(labels),
            **({"ra": center[0], "dec": center[1]} if center else {}),
        })
    return {
        "count": field.count,
        "tiers": [{"key": key, "label": label, "unit": "e-",
                   **({"hidden": True} if key.startswith("member") else {})}
                  for key, label in labels.items()],
        "default_tier": "sr" if "sr" in labels else "lr",
        "band_names": list(BAND_NAMES),
        "member_labels": field.member_labels,
        "objects": objects,
    }


def _cube(index: int, tier: str, params: Params) -> Served:
    field = _Field.of(_manifest(params))
    if not 0 <= index < field.count:
        raise ViewerError(404, "tile index out of range")
    path = field.cube_path(tier, index)
    if not path.is_file():
        raise ViewerError(404, f"{tier} cube is not cached")
    is_lr = tier.lower() == "lr"
    wcs = field.lr_wcs(index)
    return as_hwc(np.load(path), layout="hwc"), {
        "label": f"{field.cube_labels.get(tier, tier)} · tile {index + 1:03d}",
        "asinh": ASINH_KNEE_E,
        "pixscale": LR_PIXEL_SCALE if is_lr else SR_PIXEL_SCALE,
        "unit": "e-",
        "wcs": wcs if is_lr else scaled_wcs_keywords(wcs, 2),
    }


COLLECTION = Collection("real-field", _meta, _cube, real_sky=True, saved_params=frozenset({"field"}))
