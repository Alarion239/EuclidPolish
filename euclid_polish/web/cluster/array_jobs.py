"""The tasks of a recorded submission: one for a plain job, one per model for an array."""

from __future__ import annotations

import json
from typing import Any


def submitted_params(job: dict[str, Any]) -> dict[str, Any]:
    """What a recorded job was submitted with; ``{}`` if the record cannot be read."""
    try:
        params = json.loads(job.get("params_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return params if isinstance(params, dict) else {}


def task_count(params: dict[str, Any]) -> int:
    """The number of tasks of a submission, 1 for a plain job."""
    try:
        return max(1, int(params.get("array_count", 1) or 1))
    except (TypeError, ValueError):
        return 1


def task_names(params: dict[str, Any]) -> list[str]:
    """The model each task trains, in the order of the tasks; ``task 3`` where no name was recorded."""
    key = "members" if params.get("mode") == "continue" else "member_names"
    names = [name.strip() for name in str(params.get(key) or "").split(",") if name.strip()]
    count = task_count(params)
    return [*names[:count], *(f"task {i}" for i in range(len(names), count))]
