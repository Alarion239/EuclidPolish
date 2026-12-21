"""``archive-fields``: four-band samples of the multipoint archive collection."""

from __future__ import annotations

from typing import Any

from euclid_polish_lab.eval.real_tiles import archive_fields
from euclid_polish_lab.eval.real_tiles.archive_manifest import ArchiveField, ArchiveFieldError
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish_lab.web.viewer.display import ASINH_KNEE_E, BAND_NAMES, LR_PIXEL_SCALE
from euclid_polish_lab.web.viewer.headers import file_wcs


def _label(field: ArchiveField) -> str:
    return (f"{archive_fields.position_field(field)} · pointing {field.source_sample_id + 1} · "
            f"{field.position_name} · sample {field.sample_id + 1}")


def _meta(_params: Params) -> dict[str, Any]:
    status = archive_fields.availability()
    # The real side of the Synthetic–Real comparison: only samples not placed away from bright stars.
    fields = archive_fields.load_collection().comparison_fields if status["ready"] else ()
    return {
        "count": len(fields),
        "tiers": [{"key": "lr", "label": "Archive LR", "unit": "e-"}],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "archive": status,
        "objects": [{
            "id": str(field.sample_id),
            "label": _label(field),
            "tiers": ["lr"],
            "sample_id": field.sample_id,
            "source_sample_id": field.source_sample_id,
            "parent_id": field.parent_id,
            # The field by position, and the one that the manifest names.
            "field": archive_fields.position_field(field),
            "stored_field": field.field,
            "ra": field.ra,
            "dec": field.dec,
            "position_name": field.position_name,
        } for field in fields],
    }


def _cube(index: int, tier: str, _params: Params) -> Served:
    if tier.lower() != "lr":
        raise ViewerError(400, "archive fields provide only the LR tier")
    if not archive_fields.availability()["ready"]:
        raise ViewerError(404, "multipoint archive collection is unavailable")
    collection = archive_fields.load_collection()
    field = item_at(collection.comparison_fields, index, "archive sample index out of range")
    try:
        cube = collection.load(field)
    except ArchiveFieldError as exc:
        raise ViewerError(415, str(exc)) from exc
    return cube, {
        "label": f"Archive LR · {_label(field)}",
        "asinh": ASINH_KNEE_E,
        "pixscale": LR_PIXEL_SCALE,
        "bands": list(BAND_NAMES),
        "transfer_group": "euclid",
        "unit": "e-",
        "wcs": file_wcs(field.path, 1),
    }


COLLECTION = Collection("archive-fields", _meta, _cube, real_sky=True, saved_params=frozenset())
