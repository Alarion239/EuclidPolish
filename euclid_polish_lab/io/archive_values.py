"""Values of archive tables and FITS headers, which may be masked, numpy scalars or the text ``"nan"``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish_lab.io import atomic

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def text_of(value: Any) -> str:
    """``value`` as stripped text, empty when the archive gives no value."""
    if value is None:
        return ""
    try:
        if np.ma.is_masked(value):
            return ""
        value = value.item() if hasattr(value, "item") else value
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text in {"--", "nan", "None", "null"} else text


def number_of(value: Any) -> float | None:
    """``value`` as a finite number, ``None`` when it is masked or not one."""
    return None if np.ma.is_masked(value) else finite(value)


def safe_name(value: str, fallback: str = "unknown") -> str:
    """``value`` with every character that a file name should not hold replaced by a dash."""
    return _UNSAFE.sub("-", text_of(value)).strip("-._") or fallback


def row_value(row: Mapping[str, Any], *names: str) -> Any:
    """The value under the first of ``names`` in ``row``; the archives name the same column differently."""
    for name in names:
        if name in row:
            return row[name]
    return None


def jsonable(value: Any) -> Any:
    """``value`` with numpy scalars and arrays as plain Python values and masked values as ``None``."""
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        if np.ma.is_masked(value):
            return None
        if hasattr(value, "item"):
            return jsonable(value.item())
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return text_of(value)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write archive values as readable JSON, atomically."""
    atomic.write_json(path, jsonable(payload), indent=2, sort_keys=True)


def table_rows(table: Any) -> list[dict[str, Any]]:
    """The Astropy table of an archive response as dictionaries."""
    if table is None:
        raise ValueError("The archive returned no table")
    names = list(getattr(table, "colnames", []))
    return [{name: jsonable(row[name]) for name in names} for row in table]


__all__ = ["jsonable", "number_of", "row_value", "safe_name", "table_rows", "text_of", "write_json"]
