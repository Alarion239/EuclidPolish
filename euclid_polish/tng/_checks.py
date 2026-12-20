"""Checks of numbers that several modules of the package take."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def positive_finite(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


def four_floats(values: Iterable[float]) -> tuple[float, float, float, float]:
    """One value per TNG band as a tuple."""
    result = tuple(float(value) for value in values)
    if len(result) != 4:
        raise ValueError(f"expected four TNG band values, got {len(result)}")
    return result[0], result[1], result[2], result[3]
