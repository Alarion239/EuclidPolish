"""The last validation of the TNG radius manifest on FASRC, kept on this machine."""

from __future__ import annotations

import os
import time
from typing import Any

from euclid_polish.config import Config
from euclid_polish.io.tolerant import finite, read_json

#: An older answer is stale: the page then offers to validate again.
TTL_S = 3600.0
#: A failure is often a lost connection, so a retry is offered after minutes.
FAILED_TTL_S = 300.0


def status_path() -> str:
    """The file that the validation job writes."""
    return os.path.join(Config.DATA_DIR, "_tng_infographics", "tng_radius_manifest_status.json")


def last_validation() -> dict[str, Any] | None:
    """The last answer of the validator, ``None`` before the first one."""
    return read_json(status_path())


def is_stale(validation: dict[str, Any], now: float | None = None) -> bool:
    """Whether an answer is too old to rely on; one without a time always is."""
    checked_at = finite(validation.get("checked_at")) or 0.0
    ttl = FAILED_TTL_S if validation.get("failed") else TTL_S
    return (time.time() if now is None else now) - checked_at > ttl
