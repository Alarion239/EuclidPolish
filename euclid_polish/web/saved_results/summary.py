"""What the console lists about saved results."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from typing import Any

from euclid_polish.web.helpers import paths
from euclid_polish.web.saved_results.bundles import (
    LOGICAL_TIER_ORDER,
    RESULT_ID,
    SCHEMA_VERSION,
    bundle_file,
    get_result,
    load_manifest,
    results_root,
)
from euclid_polish.web.saved_results.grid_geometry import (
    DEFAULT_GRID_DPI,
    MAX_GRID_DPI,
    MAX_GRID_RESULTS,
    MAX_GRID_ROWS,
    MIN_GRID_DPI,
)
from euclid_polish.web.saved_results.panels import ASINH_KNEE_E, ASINH_WHITE_E
from euclid_polish.web.saved_results.recipes import DISPLAY_MODES, supported_recipes, thumbnail_recipe

REAL_COLLECTIONS = frozenset({
    "archive-fields", "cutouts", "real-field", "jwst-euclid", "nexus-field", "real",
})


def source_label(source: Mapping[str, Any]) -> str:
    obj = source.get("object")
    label = obj.get("label") if isinstance(obj, Mapping) else None
    if not isinstance(label, str) or not label.strip():
        label = f"{source.get('collection', 'viewer')} {source.get('index', '')}".strip()
    return label

_PUBLIC_FILE_KEYS = (
    "filename", "shape_hwc", "bands", "pixscale_arcsec", "source_tier", "source_label",
    "display_scale", "direct_rgb", "transfer_group",
)


def _public_files(manifest: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], int, dict[str, str]]:
    """``({logical: public entry}, bundle bytes, {logical: inspect path})``
    — no checksums, no absolute paths."""
    files = manifest.get("files")
    directory = results_root() / str(manifest.get("id") or "")
    out: dict[str, dict[str, Any]] = {}
    inspect: dict[str, str] = {}
    total = 0
    if not isinstance(files, Mapping):
        return out, total, inspect
    for logical in LOGICAL_TIER_ORDER:
        entry = files.get(logical)
        if not isinstance(entry, Mapping):
            continue
        public = {key: entry.get(key) for key in _PUBLIC_FILE_KEYS if key in entry}
        public["wcs"] = entry.get("wcs") is True
        out[logical] = public
        path = bundle_file(directory, entry.get("filename"))
        if path is not None:
            with contextlib.suppress(OSError):
                total += path.stat().st_size
            inspect[logical] = paths._safe_relpath(os.fspath(path))
    return out, total, inspect



def result_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    raw_source = manifest.get("source", {})
    source = raw_source if isinstance(raw_source, Mapping) else {}
    default_label = source_label(source)
    user_label = manifest.get("label")
    label = user_label.strip() if isinstance(user_label, str) and user_label.strip() else default_label
    recipe_options = supported_recipes(manifest)
    recipes = [recipe["key"] for recipe in recipe_options]
    regime = source.get("regime") if isinstance(source, Mapping) else None
    if regime not in {"real", "synthetic"}:
        regime = "real" if source.get("collection") in REAL_COLLECTIONS else "synthetic"
    files, total_bytes, inspect_paths = _public_files(manifest)
    wcs_tiers = [tier for tier in LOGICAL_TIER_ORDER if files.get(tier, {}).get("wcs")]
    center = manifest.get("center")
    if not (isinstance(center, Mapping) and all(
            isinstance(center.get(key), (int, float)) for key in ("ra", "dec"))):
        center = None
    return {
        "id": manifest["id"],
        "created_utc": manifest.get("created_utc"),
        "label": label,
        "default_label": default_label,
        "regime": regime,
        "source": source,
        "selection": manifest.get("selection"),
        "logical_tiers": manifest.get("logical_tiers", []),
        "bands": manifest.get("bands", {}),
        "pixscale_arcsec": manifest.get("pixscale_arcsec", {}),
        "recipes": recipes,
        "recipe_options": recipe_options,
        "thumbnail": thumbnail_recipe(recipes),
        "files": files,
        "bytes": total_bytes,
        "inspect_paths": inspect_paths,
        "display": manifest.get("display", {}),
        "wcs_preserved": bool(files) and len(wcs_tiers) == len(files),
        "wcs_tiers": wcs_tiers,
        "center": dict(center) if center else None,
    }



def get_result_summary(result_id: str) -> dict[str, Any]:
    """Return the public, path-free summary for one complete saved result."""
    return result_summary(get_result(result_id))



def list_results() -> dict[str, Any]:
    root = results_root()
    summaries = []
    if root.is_dir():
        for directory in sorted(root.iterdir(), key=lambda path: path.name):
            if not directory.is_dir() or not RESULT_ID.fullmatch(directory.name):
                continue
            manifest = load_manifest(
                directory, expected_id=directory.name, verify_hashes=True,
            )
            if manifest is not None:
                summaries.append(result_summary(manifest))
    summaries.sort(key=lambda item: str(item.get("created_utc") or ""), reverse=True)
    return {
        "schema_version": SCHEMA_VERSION,
        "axis_defaults": {"columns": "results", "rows": "recipes"},
        "limits": {
            "max_results": MAX_GRID_RESULTS,
            "max_rows": MAX_GRID_ROWS,
        },
        "supported": {
            "logical_tiers": list(LOGICAL_TIER_ORDER),
            "modes": list(DISPLAY_MODES),
            "transfer": {
                "kind": "asinh_absolute",
                "knee_e": ASINH_KNEE_E,
                "white_e": ASINH_WHITE_E,
            },
            "dpi": {
                "preview": 120,
                "default": DEFAULT_GRID_DPI,
                "min": MIN_GRID_DPI,
                "max": MAX_GRID_DPI,
            },
        },
        "results": summaries,
    }

