"""Named grid layouts: which results and rows a sheet shows."""

from __future__ import annotations

import json
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish.web.saved_results.bundles import ViewerResultError, get_result, results_root, write_json
from euclid_polish.web.saved_results.grid_geometry import MAX_GRID_RESULTS, MAX_GRID_ROWS
from euclid_polish.web.saved_results.recipes import parse_recipe
from euclid_polish.web.saved_results.request import clean_label

_LAYOUT_ID = re.compile(r"^gl-[0-9a-f]{12}$")
MAX_LAYOUT_NAME_CHARS = 80
MAX_LAYOUTS = 200
LAYOUTS_FILE = "grid_layouts.json"
_LAYOUT_LOCK = threading.Lock()


def _layouts_path() -> Path:
    return results_root() / LAYOUTS_FILE



def _read_layouts() -> list[dict[str, Any]]:
    try:
        raw = json.loads(_layouts_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        raise ViewerResultError(500, "the saved grid layouts are unreadable") from exc
    items = raw.get("layouts") if isinstance(raw, Mapping) else None
    if not isinstance(items, list):
        return []
    return [dict(item) for item in items
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
            and _LAYOUT_ID.fullmatch(item["id"])]



def _write_layouts(layouts: list[dict[str, Any]]) -> None:
    root = results_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
        write_json(_layouts_path(), {"schema_version": 1, "layouts": layouts})
    except OSError as exc:
        raise ViewerResultError(500, "could not save the grid layouts") from exc



def forget_results(removed_ids: set[str]) -> None:
    with _LAYOUT_LOCK:
        layouts = _read_layouts()
        changed = False
        for layout in layouts:
            kept = [item for item in layout.get("results", []) if item not in removed_ids]
            if kept != layout.get("results", []):
                layout["results"] = kept
                changed = True
        if changed:
            _write_layouts(layouts)



def _id_list(value: Any, name: str) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise ViewerResultError(400, f"{name} must be a list")
    return [str(item).strip() for item in value]



def list_layouts() -> dict[str, Any]:
    with _LAYOUT_LOCK:
        layouts = _read_layouts()
    layouts.sort(key=lambda item: str(item.get("updated_utc") or ""), reverse=True)
    return {"layouts": layouts}



def save_layout(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Create or update a named grid layout: ``{name, results, rows, regime?,
    id?}``. An existing ``id`` — or the same name, any case — is updated in
    place. Returns ``(layout, created)``."""
    name = clean_label(payload.get("name"), name="name", maximum=MAX_LAYOUT_NAME_CHARS,
                        allow_empty=False)
    result_ids = _id_list(payload.get("results"), "results")
    if len(result_ids) > MAX_GRID_RESULTS:
        raise ViewerResultError(400, f"a layout holds at most {MAX_GRID_RESULTS} results")
    if len(set(result_ids)) != len(result_ids):
        raise ViewerResultError(400, "a layout lists each result once")
    for result_id in result_ids:
        try:
            get_result(result_id)
        except ViewerResultError as exc:
            raise ViewerResultError(400, f"unknown saved result: {result_id}") from exc
    rows = _id_list(payload.get("rows"), "rows")
    if not rows:
        raise ViewerResultError(400, "a layout needs at least one row recipe")
    if len(rows) > MAX_GRID_ROWS:
        raise ViewerResultError(400, f"a layout holds at most {MAX_GRID_ROWS} rows")
    recipes = [":".join(parse_recipe(row)) for row in rows]
    regime = payload.get("regime")
    if regime not in (None, "", "real", "synthetic"):
        raise ViewerResultError(400, "regime must be real or synthetic")
    layout_id = str(payload.get("id") or "").strip()
    if layout_id and not _LAYOUT_ID.fullmatch(layout_id):
        raise ViewerResultError(400, "layout id is invalid")
    now = datetime.now(UTC).isoformat()
    with _LAYOUT_LOCK:
        layouts = _read_layouts()
        existing = next((item for item in layouts if layout_id and item["id"] == layout_id), None)
        if existing is None and layout_id:
            raise ViewerResultError(404, "grid layout not found")
        if existing is None:
            existing = next((item for item in layouts
                             if str(item.get("name", "")).casefold() == name.casefold()), None)
        created = existing is None
        if created:
            if len(layouts) >= MAX_LAYOUTS:
                raise ViewerResultError(409, f"at most {MAX_LAYOUTS} grid layouts; delete one first")
            existing = {"id": f"gl-{secrets.token_hex(6)}", "created_utc": now}
            layouts.append(existing)
        existing.update({
            "name": name, "results": result_ids, "rows": recipes,
            "regime": regime or None, "updated_utc": now,
        })
        _write_layouts(layouts)
    return dict(existing), created



def delete_layout(layout_id: str) -> str:
    if not _LAYOUT_ID.fullmatch(layout_id or ""):
        raise ViewerResultError(404, "grid layout not found")
    with _LAYOUT_LOCK:
        layouts = _read_layouts()
        kept = [item for item in layouts if item["id"] != layout_id]
        if len(kept) == len(layouts):
            raise ViewerResultError(404, "grid layout not found")
        _write_layouts(kept)
    return layout_id

