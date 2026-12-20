"""Time stamps and JSON files of the tracking package."""

from __future__ import annotations

import datetime
import json
import os
from typing import Any


def _now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _write_json(path: str, obj: Any) -> None:
    """Atomic JSON write (makedirs + tmp + os.replace)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fp:
        json.dump(obj, fp, indent=2, sort_keys=True)
        fp.write("\n")
    os.replace(tmp, path)
