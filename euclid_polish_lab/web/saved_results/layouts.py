"""Named grid layouts: which saved results and rows a sheet shows. They are in one file beside the results."""

from __future__ import annotations

import json
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from euclid_polish.io.tolerant import comma_list
from euclid_polish_lab.web.saved_results.bundles import (
    ViewerResultError,
    get_result,
    results_root,
    write_json,
)
from euclid_polish_lab.web.saved_results.grid_geometry import MAX_GRID_RESULTS, MAX_GRID_ROWS
from euclid_polish_lab.web.saved_results.recipes import parse_recipe
from euclid_polish_lab.web.saved_results.request import clean_label

_LAYOUT_ID = re.compile(r"^gl-[0-9a-f]{12}$")
MAX_LAYOUT_NAME_CHARS = 80
MAX_LAYOUTS = 200
LAYOUTS_FILE = "grid_layouts.json"
#: Held from reading the file to writing it, so that two requests do not undo each other.
_LOCK = threading.Lock()


def _read_layouts() -> list[dict[str, Any]]:
    try:
        stored = json.loads((results_root() / LAYOUTS_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        raise ViewerResultError(500, "the saved grid layouts are unreadable") from exc
    items = stored.get("layouts") if isinstance(stored, Mapping) else None
    if not isinstance(items, list):
        return []
    return [dict(item) for item in items if isinstance(item, Mapping)
            and isinstance(item.get("id"), str) and _LAYOUT_ID.fullmatch(item["id"])]


def _write_layouts(layouts: list[dict[str, Any]]) -> None:
    root = results_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / LAYOUTS_FILE, {"schema_version": 1, "layouts": layouts})
    except OSError as exc:
        raise ViewerResultError(500, "could not save the grid layouts") from exc


def forget_result(result_id: str) -> None:
    """Take a deleted result out of every layout."""
    with _LOCK:
        layouts = _read_layouts()
        if any(result_id in layout.get("results", []) for layout in layouts):
            for layout in layouts:
                layout["results"] = [item for item in layout.get("results", []) if item != result_id]
            _write_layouts(layouts)


def list_layouts() -> dict[str, Any]:
    with _LOCK:
        layouts = _read_layouts()
    layouts.sort(key=lambda item: str(item.get("updated_utc") or ""), reverse=True)
    return {"layouts": layouts}


# ------------------------------------------------------------------ saving

def _text_list(value: object, name: str) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        value = comma_list(value)
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise ViewerResultError(400, f"{name} must be a list")
    return [str(item).strip() for item in value]


def _layout_results(value: object) -> list[str]:
    result_ids = _text_list(value, "results")
    if len(result_ids) > MAX_GRID_RESULTS:
        raise ViewerResultError(400, f"a layout holds at most {MAX_GRID_RESULTS} results")
    if len(set(result_ids)) != len(result_ids):
        raise ViewerResultError(400, "a layout lists each result once")
    for result_id in result_ids:
        try:
            get_result(result_id)
        except ViewerResultError as exc:
            raise ViewerResultError(400, f"unknown saved result: {result_id}") from exc
    return result_ids


def _layout_rows(value: object) -> list[str]:
    rows = _text_list(value, "rows")
    if not rows:
        raise ViewerResultError(400, "a layout needs at least one row recipe")
    if len(rows) > MAX_GRID_ROWS:
        raise ViewerResultError(400, f"a layout holds at most {MAX_GRID_ROWS} rows")
    return [":".join(parse_recipe(row)) for row in rows]


def save_layout(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Save ``{name, results, rows, regime?, id?}``; returns ``(layout, whether it is new)``.

    A layout with the same id, or without an id the one with the same name in any case, is replaced.
    """
    name = clean_label(payload.get("name"), name="name", maximum=MAX_LAYOUT_NAME_CHARS, allow_empty=False)
    contents = {
        "name": name,
        "results": _layout_results(payload.get("results")),
        "rows": _layout_rows(payload.get("rows")),
        "regime": payload.get("regime") or None,
    }
    if contents["regime"] not in (None, "real", "synthetic"):
        raise ViewerResultError(400, "regime must be real or synthetic")
    layout_id = str(payload.get("id") or "").strip()
    if layout_id and not _LAYOUT_ID.fullmatch(layout_id):
        raise ViewerResultError(400, "layout id is invalid")
    now = datetime.now(UTC).isoformat()
    with _LOCK:
        layouts = _read_layouts()
        position = next((index for index, item in enumerate(layouts)
                         if (item["id"] == layout_id if layout_id
                             else str(item.get("name", "")).casefold() == name.casefold())), None)
        if position is not None:
            layout = layouts[position] = layouts[position] | contents | {"updated_utc": now}
        elif layout_id:
            raise ViewerResultError(404, "grid layout not found")
        elif len(layouts) >= MAX_LAYOUTS:
            raise ViewerResultError(409, f"at most {MAX_LAYOUTS} grid layouts; delete one first")
        else:
            layout = {"id": f"gl-{secrets.token_hex(6)}", "created_utc": now, **contents, "updated_utc": now}
            layouts.append(layout)
        _write_layouts(layouts)
    return layout, position is None


def delete_layout(layout_id: str) -> str:
    with _LOCK:
        layouts = _read_layouts()
        kept = [item for item in layouts if item["id"] != layout_id]
        if len(kept) == len(layouts):
            raise ViewerResultError(404, "grid layout not found")
        _write_layouts(kept)
    return layout_id
