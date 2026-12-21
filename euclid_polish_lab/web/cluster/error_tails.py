"""The last lines of the error log of a run that failed, kept here so they can be read without the cluster.

The accounting of a finished job stores them (:func:`~euclid_polish_lab.web.cluster.accounting.collect`);
nothing else reads the logs for this. A tail is kept under the name of its file, which has the time of the
submission in it, in a folder beside the job log.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster import logs
from euclid_polish_lab.web.cluster.squeue import expand_array_path
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.remote import SSHError, SSHRunner

#: Lines kept of one error log.
TAIL_LINES = 60
#: At most this many tasks of an array are read.
MAX_TASKS = 32
FAILED_STATES = frozenset({"FAILED", "OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL"})


def _folder() -> str:
    return os.path.join(os.path.dirname(fasrc_jobs.JOBLOG.csv_path), "fasrc_err_tails")


def _file(path: str) -> str:
    return os.path.join(_folder(), os.path.basename(path) + ".json")


def error_paths(row: Mapping[str, Any]) -> list[str]:
    """The ``.err`` files of the run of one row of the job log: one per task for an array."""
    pattern = str(row.get("err_path") or "")
    if not pattern.endswith(".err"):
        return []
    if "%" not in pattern:
        return [pattern]
    params = row.get("params")
    if not isinstance(params, Mapping):
        with contextlib.suppress(ValueError, TypeError):
            params = json.loads(row.get("params_json") or "{}")
    tasks = tolerant.as_int(params.get("array_count")) if isinstance(params, Mapping) else None
    return [path for i in range(min(tasks or 0, MAX_TASKS))
            if (path := expand_array_path(pattern, str(row.get("jobid")), i))]


def save(ssh: SSHRunner, row: Mapping[str, Any]) -> None:
    """Read and keep the tails of a failed run; a log that cannot be read is left out."""
    for path in error_paths(row):
        try:
            content = logs.tail(ssh, path, TAIL_LINES)["content"]
        except (Refused, SSHError, subprocess.TimeoutExpired, OSError):
            continue
        if not content.strip():
            continue
        os.makedirs(_folder(), exist_ok=True)
        with open(_file(path), "w", encoding="utf-8") as f:
            json.dump({"path": path, "content": content,
                       "saved_at": datetime.now(UTC).isoformat(timespec="seconds")}, f)


def load(path: str) -> dict[str, Any] | None:
    """The kept tail of the log ``path``, or None."""
    try:
        with open(_file(path), encoding="utf-8") as f:
            kept = json.load(f)
    except (OSError, ValueError):
        return None
    return kept if isinstance(kept, dict) and kept.get("path") == path else None


def saved_paths(row: Mapping[str, Any]) -> list[str]:
    """The error logs of a run that are kept here."""
    if not os.path.isdir(_folder()):
        return []
    return [path for path in error_paths(row) if os.path.exists(_file(path))]


def answer(kept: Mapping[str, Any], *, search: str | None, paged: bool) -> dict[str, Any]:
    """A kept tail in the shape of the log route: its lines, a page of them or those that hold ``search``."""
    lines = str(kept["content"]).splitlines()
    base = {"ok": True, "path": kept["path"], "saved": True, "saved_at": kept.get("saved_at")}
    if search is not None:
        matches = [{"line": i, "text": line} for i, line in enumerate(lines, start=1)
                   if search and search.lower() in line.lower()]
        return {**base, "grep": search, "matches": matches, "truncated": False}
    base["content"] = kept["content"]
    if not paged:
        return {**base, "lines": TAIL_LINES}
    return {**base, "page": 0, "page_size": TAIL_LINES, "total_lines": len(lines),
            "start_line": 1 if lines else 0, "end_line": len(lines), "has_older": False, "has_newer": False}
