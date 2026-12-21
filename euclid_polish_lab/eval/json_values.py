"""Measurements as the values that JSON has."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def json_values(value: Any) -> Any:
    """``value`` with numpy arrays and scalars as plain Python values and paths as text.

    A number that is not finite becomes None: JSON has no NaN, and a missing measurement is one.
    :func:`euclid_polish_lab.io.archive_values.jsonable` keeps it, as the stored archive answers do.
    """
    if isinstance(value, Mapping):
        return {str(key): json_values(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_values(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_values(value.tolist())
    if isinstance(value, np.generic):
        return json_values(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
