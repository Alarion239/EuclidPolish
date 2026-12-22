"""What the console lists about saved results: no checksums and no absolute paths."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from euclid_polish_lab.web.helpers import viewer_data
from euclid_polish_lab.web.helpers.paths import safe_relpath
from euclid_polish_lab.web.saved_results import grid_geometry
from euclid_polish_lab.web.saved_results.bundles import (
    LOGICAL_TIER_ORDER,
    RESULT_ID,
    SCHEMA_VERSION,
    bundle_file,
    get_result,
    load_manifest,
    model_of,
    ordered_tiers,
    results_root,
)
from euclid_polish_lab.web.saved_results.panels import ASINH_KNEE_E, ASINH_WHITE_E
from euclid_polish_lab.web.saved_results.recipes import (
    DISPLAY_MODES,
    JWST_F200W_LABEL,
    recipe_label,
    supported_recipes,
    thumbnail_recipe,
)
from euclid_polish_lab.web.viewer.model_names import compact_name

_PUBLIC_KEYS = (
    "filename", "shape_hwc", "bands", "pixscale_arcsec", "source_tier", "source_label",
    "display_scale", "direct_rgb", "transfer_group",
)


def public_source_label(logical: str, entry: Mapping[str, Any]) -> object:
    """The stored label of a tier's image. A crop saved before kept the label of the whole NEXUS cube for
    the one F200W plane it holds, so the JWST image is named by what its file has."""
    label = entry.get("source_label")
    if logical == "jwst" and list(entry.get("bands", [])) == ["F200W"] and str(label).startswith("NEXUS"):
        return JWST_F200W_LABEL
    return label


def source_label(source: Mapping[str, Any]) -> str:
    """The label of a result that nobody renamed: that of the object it was cut from."""
    obj = source.get("object")
    label = obj.get("label") if isinstance(obj, Mapping) else None
    if isinstance(label, str) and label.strip():
        return label
    return f"{source.get('collection', 'viewer')} {source.get('index', '')}".strip()


def result_label(manifest: Mapping[str, Any]) -> str:
    """The label that a person gave the result, else :func:`source_label`."""
    label = manifest.get("label")
    return label.strip() if isinstance(label, str) and label.strip() else source_label(_source(manifest))


def _source(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    source = manifest.get("source")
    return source if isinstance(source, Mapping) else {}


def _regime(source: Mapping[str, Any]) -> str:
    """``real`` or ``synthetic`` sky. The first results that were saved do not record it."""
    if source.get("regime") in {"real", "synthetic"}:
        return source["regime"]
    collection = viewer_data.COLLECTIONS.get(str(source.get("collection")))
    return "real" if collection is not None and collection.real_sky else "synthetic"


def _total_bytes(paths: Mapping[str, Path]) -> int:
    total = 0
    for path in paths.values():
        with contextlib.suppress(OSError):
            total += path.stat().st_size
    return total


def _center(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    center = manifest.get("center")
    if not isinstance(center, Mapping):
        return None
    return dict(center) if all(isinstance(center.get(key), (int, float)) for key in ("ra", "dec")) else None


def _model(entry: Mapping[str, Any]) -> dict[str, Any]:
    """``{"model": {spec, label}}`` of a saved SR that one model made."""
    spec = model_of(entry)
    return {"model": {"spec": spec, "label": compact_name(spec)}} if spec else {}


def _public_file(logical: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    public = {key: entry[key] for key in _PUBLIC_KEYS if key in entry}
    if "source_label" in public:
        public["source_label"] = public_source_label(logical, entry)
    return public | _model(entry)


def result_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    source = _source(manifest)
    files = manifest["files"]
    entries = {logical: files[logical] for logical in ordered_tiers(files)}
    folder = results_root() / str(manifest["id"])
    paths = {logical: path for logical, entry in entries.items()
             if (path := bundle_file(folder, entry.get("filename"))) is not None}
    wcs_tiers = [logical for logical, entry in entries.items() if entry.get("wcs") is True]
    recipes = supported_recipes(manifest)
    return {
        "id": manifest["id"],
        "created_utc": manifest.get("created_utc"),
        "label": result_label(manifest),
        "default_label": source_label(source),
        "regime": _regime(source),
        "source": source,
        "selection": manifest.get("selection"),
        "logical_tiers": manifest.get("logical_tiers", []),
        "bands": manifest.get("bands", {}),
        "pixscale_arcsec": manifest.get("pixscale_arcsec", {}),
        "recipes": [f"{logical}:{mode}" for logical, mode in recipes],
        "recipe_options": [{
            "tier": logical,
            "mode": mode,
            "key": f"{logical}:{mode}",
            "label": recipe_label(logical, mode),
        } for logical, mode in recipes],
        "thumbnail": thumbnail_recipe(recipes),
        "files": {logical: _public_file(logical, entry) | {"wcs": logical in wcs_tiers}
                  for logical, entry in entries.items()},
        "bytes": _total_bytes(paths),
        "inspect_paths": {logical: safe_relpath(os.fspath(path)) for logical, path in paths.items()},
        "display": manifest.get("display", {}),
        "wcs_preserved": len(wcs_tiers) == len(entries),
        "wcs_tiers": wcs_tiers,
        "center": _center(manifest),
    }


def get_result_summary(result_id: str) -> dict[str, Any]:
    return result_summary(get_result(result_id))


def list_results() -> dict[str, Any]:
    """Every complete result, the newest first, and what sheets of them can look like."""
    root = results_root()
    folders = sorted(root.iterdir()) if root.is_dir() else []
    manifests = [load_manifest(folder, expected_id=folder.name, verify_hashes=True)
                 for folder in folders if folder.is_dir() and RESULT_ID.fullmatch(folder.name)]
    summaries = [result_summary(manifest) for manifest in manifests if manifest is not None]
    summaries.sort(key=lambda item: str(item.get("created_utc") or ""), reverse=True)
    return {
        "schema_version": SCHEMA_VERSION,
        "axis_defaults": {"columns": "results", "rows": "recipes"},
        "limits": {
            "max_results": grid_geometry.MAX_GRID_RESULTS,
            "max_rows": grid_geometry.MAX_GRID_ROWS,
        },
        "supported": {
            "logical_tiers": list(LOGICAL_TIER_ORDER),
            "modes": list(DISPLAY_MODES),
            "transfer": {"kind": "asinh_absolute", "knee_e": ASINH_KNEE_E, "white_e": ASINH_WHITE_E},
            "dpi": {
                "preview": 120,
                "default": grid_geometry.DEFAULT_GRID_DPI,
                "min": grid_geometry.MIN_GRID_DPI,
                "max": grid_geometry.MAX_GRID_DPI,
            },
        },
        "results": summaries,
    }
