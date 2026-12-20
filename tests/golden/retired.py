"""The settings that are gone, taken out of references that were recorded with them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from euclid_polish.training.kinds import RETIRED, check_retired

#: ``Model.train`` had one of them under another name.
_KEYWORDS = {"lupton": "lupton_loss"}


def without_retired(recorded: Mapping[str, Any]) -> dict[str, Any]:
    """Return the recorded settings that are left; fail if one that is gone had an effect."""
    left = {}
    for key, value in recorded.items():
        name = _KEYWORDS.get(key, key)
        if name not in RETIRED:
            left[key] = value
        elif name != "knee_loss" or recorded.get("asinh_knees"):     # one knee never used knee_loss
            check_retired(name, value)
    return left
