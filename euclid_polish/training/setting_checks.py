"""The checks of the training settings.

A check takes the name of a setting and a value. It returns the value in the type that the setting keeps, or
raises a ``ValueError`` that names the setting.
"""

from __future__ import annotations

import difflib
import math
import numbers
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import Any

from euclid_polish.config import Config
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases
from euclid_polish.sky.observation.bright_star_recipe import canonical_bright_star_recipe

Scales = tuple[tuple[float, float, float, float], ...]
Check = Callable[[str, Any], Any]


def finite(name: str, value: Any) -> float:
    """A finite number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Between:
    """A number in ``[low, high]``, or ``(low, high]`` with ``above``."""

    low: float
    high: float = math.inf
    above: bool = False
    unit: str = ""

    def __call__(self, name: str, value: Any) -> float:
        number = finite(name, value)
        if not self.low <= number <= self.high or (self.above and number == self.low):
            raise ValueError(f"{name} must be {self._allowed()}, got {value!r}")
        return number

    def _allowed(self) -> str:
        if math.isinf(self.high):
            return f"{'greater than' if self.above else 'at least'} {self.low:g}{self.unit}"
        return f"in {'(' if self.above else '['}{self.low:g}, {self.high:g}]{self.unit}"


@dataclass(frozen=True)
class Whole:
    """A whole number of at least ``low``."""

    low: int

    def __call__(self, name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < self.low:
            raise ValueError(f"{name} must be a whole number of at least {self.low}, got {value!r}")
        return int(value)


def flag(name: str, value: Any) -> bool:
    """``True`` or ``False``, and no number."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def one_of(options: Iterable[str]) -> Check:
    """One of these words."""
    options = tuple(options)

    def check(name: str, value: Any) -> str:
        if value not in options:
            raise ValueError(f"{name} must be one of {options}, got {value!r}")
        return value
    return check


@dataclass(frozen=True)
class Optional:
    """``None``, or a value that passes ``check``."""

    check: Check

    def __call__(self, name: str, value: Any) -> Any:
        return None if value is None else self.check(name, value)


def sequence(name: str, value: Any) -> tuple:
    """A list of anything; a text is no list."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{name} must be a list, got {value!r}")
    return tuple(value)


def distinct_knees(name: str, value: Any) -> tuple[float, ...]:
    """At least two knees, all above 0 and different."""
    knees = tuple(finite(name, item) for item in sequence(name, value))
    if len(knees) < 2 or min(knees) <= 0 or len(set(knees)) != len(knees):
        raise ValueError(f"{name} needs at least two distinct positive knees, got {value!r}")
    return knees


def step_list(name: str, value: Any) -> tuple[int, ...]:
    """Steps of a run, returned in order and once each."""
    return tuple(sorted({Whole(1)(name, step) for step in sequence(name, value)}))


def period_scales(name: str, value: Any) -> Scales:
    """``(window, shortest period, longest period[, weight])`` entries of the isotropy penalty."""
    scales = []
    for item in sequence(name, value):
        numbers_ = tuple(finite(name, part) for part in sequence(name, item))
        if len(numbers_) not in (3, 4):
            raise ValueError(f"{name} must hold (window, shortest, longest[, weight]) entries, got {item!r}")
        window, shortest, longest, weight = (*numbers_, 1.0)[:4]
        good_window = window >= 16 and window == int(window)
        if not (good_window and 2 <= shortest < longest <= window / 2 and weight > 0):
            raise ValueError(f"{name} entry {item!r} needs a whole window of at least 16 px, "
                             "2 <= shortest < longest <= window/2 and a positive weight")
        scales.append((window, shortest, longest, weight))
    if not scales:
        raise ValueError(f"{name} must hold at least one scale, got {value!r}")
    return tuple(scales)


def fraction_pair(name: str, value: Any) -> tuple[float, float]:
    """Two fractions of a run, in order."""
    ramp = tuple(finite(name, part) for part in sequence(name, value))
    if len(ramp) != 2 or not 0 <= ramp[0] <= ramp[1] <= 1:
        raise ValueError(f"{name} must be two fractions 0 <= start <= full <= 1, got {value!r}")
    return ramp


def pixel_pair(name: str, value: Any) -> tuple[int, int]:
    """Two widths in pixels."""
    parts = sequence(name, value)
    if len(parts) != 2:
        raise ValueError(f"{name} must be two whole numbers (border, blank margin), got {value!r}")
    border, margin = (Whole(0)(name, part) for part in parts)
    return border, margin


def blank_pixel_release(name: str, value: Any) -> str:
    """A Euclid release with blank-pixel rates, or ``"off"``."""
    return one_of((*blank_pixel_releases(), "off"))(name, value or "off")


def artefact_mode(_name: str, value: Any) -> str:
    """What to do about NISP artifacts."""
    return nisp_artefacts.validate_mode(value)


def bright_star_recipe(_name: str, value: Any) -> str:
    """A bright-star recipe in its canonical spelling."""
    return canonical_bright_star_recipe(value, default_cap=Config.TRAIN_INFIELD_BRIGHT_MAG_MIN)


PROBABILITY = Between(0, 1)
POSITIVE = Between(0, above=True)
NON_NEGATIVE = Between(0)


def close_names(name: str, known: Collection[str]) -> str:
    """``"; did you mean 'x'?"`` for the known names near ``name``, else the known names."""
    near = difflib.get_close_matches(name, list(known), n=3, cutoff=0.6)
    if near:
        return "; did you mean " + " or ".join(repr(item) for item in near) + "?"
    return f"; the known names are {sorted(known)}"


def need(condition: Any, message: str) -> None:
    """Raise a ``ValueError`` with ``message`` unless ``condition`` is true."""
    if not condition:
        raise ValueError(message)
