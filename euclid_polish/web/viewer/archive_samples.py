"""``archive-fields``: four-band samples of the multipoint archive collection."""

from __future__ import annotations

from typing import Any

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import (
    archive_fields,
)
from euclid_polish.eval.real_tiles.archive_manifest import ArchiveFieldError
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES
from euclid_polish.web.viewer.headers import file_wcs


def _meta(_params: dict[str, str]) -> dict[str, Any]:
    status = archive_fields.availability()
    # This collection is the real side of the Synthetic–Real comparison, so it
    # offers only tiles that were not steered away from bright stars.
    fields = (
        archive_fields.load_collection().comparison_fields if status["ready"] else ()
    )
    tier = {"key": "lr", "label": "Archive LR", "unit": "e-"}
    objects = []
    for field in fields:
        label_field = archive_fields.position_field(field)
        objects.append({
            "id": str(field.sample_id),
            "label": (
                f"{label_field} · pointing {field.source_sample_id + 1} · "
                f"{field.position_name} · sample {field.sample_id + 1}"
            ),
            "tiers": ["lr"],
            "sample_id": field.sample_id,
            "source_sample_id": field.source_sample_id,
            "parent_id": field.parent_id,
            # Position-derived label; the manifest's own string is kept.
            "field": label_field,
            "stored_field": field.field,
            "ra": field.ra,
            "dec": field.dec,
            "position_name": field.position_name,
        })
    return {
        "count": len(fields),
        "tiers": [tier],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "archive": status,
        "objects": objects,
    }


def _cube(index: int, tier: str, _params: dict[str, str]):
    if tier.lower() != "lr":
        raise ViewerError(400, "archive fields provide only the LR tier")
    status = archive_fields.availability()
    if not status["ready"]:
        raise ViewerError(404, "multipoint archive collection is unavailable")
    collection = archive_fields.load_collection()
    fields = collection.comparison_fields
    if index < 0 or index >= len(fields):
        raise ViewerError(404, "archive sample index out of range")
    field = fields[index]
    try:
        cube = collection.load(field)
    except ArchiveFieldError as exc:
        raise ViewerError(415, str(exc)) from exc
    return cube, {
        "label": (
            f"Archive LR · {archive_fields.position_field(field)} · pointing "
            f"{field.source_sample_id + 1} · {field.position_name} · "
            f"sample {field.sample_id + 1}"
        ),
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
        "bands": list(BAND_NAMES),
        "transfer_group": "euclid",
        # Collection.load converts every band to electrons on the VIS grid.
        "unit": "e-",
        "wcs": file_wcs(field.path, 1),
    }


COLLECTION = Collection("archive-fields", _meta, _cube)
