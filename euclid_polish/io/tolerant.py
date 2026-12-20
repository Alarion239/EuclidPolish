"""Reading values and files that may be missing or damaged: they read as ``None``.

For logs, job records and sidecars that another process may still be writing, or
that an older version wrote without the value.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any


def finite(value: Any) -> float | None:
    """``value`` as a float, ``None`` when it is not a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def as_int(value: Any) -> int | None:
    """``value`` as an integer, cut toward zero, ``None`` when it is not a finite number."""
    number = finite(value)
    return None if number is None else int(number)


def truthy(value: Any) -> bool:
    """A recorded flag (``True``, ``"1"``, ``"1.0"``, ``"true"``, ``"yes"``, ``"on"``) as a bool."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "1.0", "true", "yes", "on")
    return bool(value)


def read_json(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The object in a JSON file, ``None`` when the file does not hold one."""
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


__all__ = ["as_int", "finite", "read_json", "truthy"]
