"""The settings added since the references were written, taken out of what is compared with them.

Such a setting is left out only while it is unset, which is how it changes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ADDED = ("scored_knees",)


def without_added(found: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``found`` without the settings of :data:`ADDED` that are unset."""
    return {key: value for key, value in found.items() if key not in ADDED or value is not None}
