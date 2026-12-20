"""What one collection of the viewer is, and the error that its loaders raise."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


class ViewerError(Exception):
    """Raised by a collection loader; ``code`` maps to an HTTP status."""

    def __init__(self, code: int, message: str = ""):
        super().__init__(message or f"viewer error {code}")
        self.code = code


Meta = Callable[[dict[str, str]], dict[str, Any]]
Cube = Callable[[int, str, dict[str, str]], tuple[np.ndarray, dict[str, Any]]]


@dataclass(frozen=True)
class Collection:
    """A named source of cutouts: ``meta(params)`` lists them, ``cube(index, tier, params)`` reads one."""

    name: str
    meta: Meta
    cube: Cube
