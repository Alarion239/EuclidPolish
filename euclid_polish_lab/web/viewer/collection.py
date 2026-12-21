"""What one collection of the viewer is, and the error that its loaders raise."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Query parameters of a request.
Params = Mapping[str, str]
#: A float32 cube ``(H, W, C)`` and what the viewer is told about it (see :mod:`..helpers.viewer_data`).
Served = tuple[np.ndarray, dict[str, Any]]


class ViewerError(Exception):
    """A request that a collection cannot serve; ``code`` is the HTTP status."""

    def __init__(self, code: int, message: str = ""):
        super().__init__(message or f"viewer error {code}")
        self.code = code


@dataclass(frozen=True)
class Collection:
    """A named source of cutouts: ``meta(params)`` lists them, ``cube(index, tier, params)`` reads one.

    Attributes
    ----------
    real_sky : bool
        Whether the cutouts show the real sky.
    saved_params : frozenset[str] or None
        The parameters that a saved crop records, None when crops of this collection cannot be saved.
    shows_jwst_in_color : bool
        Whether the JWST tier combines several filters unless the request names one.
    """

    name: str
    meta: Callable[[Params], dict[str, Any]]
    cube: Callable[[int, str, Params], Served]
    real_sky: bool = False
    saved_params: frozenset[str] | None = None
    shows_jwst_in_color: bool = False


def item_at[ItemT](items: Sequence[ItemT], index: int, message: str = "index out of range") -> ItemT:
    """The item at ``index``; :class:`ViewerError` 404 when the list has none there."""
    if not 0 <= index < len(items):
        raise ViewerError(404, message)
    return items[index]
