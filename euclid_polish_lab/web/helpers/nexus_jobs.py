"""Background jobs that read a NEXUS mosaic.

They stream a plane of several GB, so the console runs one at a time: a second one is answered with 409
``busy``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from euclid_polish_lab.web.jobs import start_exclusive


def start(label: str, target: Callable[..., Any], *, key: str) -> tuple[dict[str, Any], int]:
    """Start a job for the mosaic work ``key``; the payload and the HTTP status of the attempt."""
    return start_exclusive(label, target, kind="nexus-mosaic", key=key, busy="a NEXUS mosaic job is running")
