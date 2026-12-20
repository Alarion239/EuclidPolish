"""What a reference keeps of a JSON document: no times and folders, and facts that every platform reproduces."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from typing import Any

import numpy as np

#: Values that differ between two runs of the same code: times, folders, and digests and sizes that
#: contain them.
_VOLATILE = re.compile(r"(_at|path|mtime|mtime_ns|_cache|elapsed|size_bytes|input_fingerprint)$|^size$")


def without_volatile(value: Any, folder: str) -> Any:
    """The value without times, folders and what depends on them; arrays as their digest."""
    if isinstance(value, dict):
        return {key: without_volatile(item, folder) for key, item in value.items()
                if not _VOLATILE.search(str(key))}
    if isinstance(value, list):
        return [without_volatile(item, folder) for item in value]
    if isinstance(value, np.ndarray):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return value.replace(folder, "<folder>") if isinstance(value, str) else value


def _numbers(value: Any) -> Iterator[float]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield float(value)


def summary(value: Any) -> dict[str, Any]:
    """Facts that another platform reproduces: the names, the count and the size of the numbers."""
    numbers = np.fromiter(_numbers(value), np.float64)
    numbers = numbers[np.abs(numbers) < 1e12]           # leaves object ids and digests out
    facts: dict[str, Any] = {"numbers": int(numbers.size)}
    if numbers.size:
        facts["sum"] = float(f"{np.sum(numbers):.7g}")
        facts["absolute_sum"] = float(f"{np.sum(np.abs(numbers)):.7g}")
    if isinstance(value, dict):
        facts["keys"] = sorted(value)
    return facts
