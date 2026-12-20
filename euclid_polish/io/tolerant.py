"""Reading values and files that may be missing or damaged: they read as ``None``.

For logs, job records and sidecars that another process may still be writing, or
that an older version wrote without the value.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from typing import Any

_FLAG_WORDS = {"1": True, "true": True, "yes": True, "on": True,
               "0": False, "false": False, "no": False, "off": False}


def finite(value: Any) -> float | None:
    """``value`` as a float, ``None`` when it is not a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def finite_list(values: Iterable[Any]) -> list[float | None]:
    """The numbers of a curve as JSON can hold them: ``None`` where they are not finite."""
    return [finite(value) for value in values]


def as_int(value: Any) -> int | None:
    """``value`` as an integer, cut toward zero, ``None`` when it is not a finite number."""
    number = finite(value)
    return None if number is None else int(number)


def as_flag(value: Any) -> bool | None:
    """A typed flag (``1``/``0``, ``true``/``false``, ``yes``/``no``, ``on``/``off``) as a bool.

    ``None`` when it is another word, for a caller that refuses what it does not understand.
    """
    return value if isinstance(value, bool) else _FLAG_WORDS.get(str(value).strip().lower())


def truthy(value: Any) -> bool:
    """A recorded flag (``True``, ``"1"``, ``"1.0"``, ``"true"``, ``"yes"``, ``"on"``) as a bool."""
    if isinstance(value, str):
        return as_flag(value) is True or value.strip() == "1.0"
    return bool(value)


def comma_list(text: Any) -> list[str]:
    """The entries of a text separated by commas, without white space and empty entries."""
    return [entry.strip() for entry in str(text or "").split(",") if entry.strip()]


def read_json(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The object in a JSON file, ``None`` when the file does not hold one."""
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


__all__ = ["as_flag", "as_int", "comma_list", "finite", "finite_list", "read_json", "truthy"]
