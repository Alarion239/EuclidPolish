"""Asking ``squeue`` for the user's jobs and reading what it prints."""

from __future__ import annotations

from typing import Any

from euclid_polish.web.remote import SSHRunner

SQUEUE_FMT = "%i|%j|%T|%M|%l|%D|%R|%S"
#: The names of the columns of :data:`SQUEUE_FMT`.
_COLUMNS = ("jobid", "name", "state", "time", "time_limit", "nodes", "reason", "start_time")


class SqueueError(RuntimeError):
    """``squeue`` failed; the message is what it printed."""


def queued_jobs(ssh: SSHRunner) -> list[dict[str, str]]:
    """The user's waiting and running jobs, one row per task of an array."""
    rc, out, err = ssh.run(f"squeue -r -h -u $USER --format='{SQUEUE_FMT}'", timeout=15)
    if rc != 0:
        raise SqueueError(err.strip())
    return parse_squeue(out)


def parse_squeue(text: str) -> list[dict[str, str]]:
    """The rows ``squeue`` prints with :data:`SQUEUE_FMT`.

    SLURM does not expand ``\\t`` in a format, so the columns are divided by a pipe. Text divided by tabs or
    spaces is read too.
    """
    rows: list[dict[str, str]] = []
    for line in map(str.strip, text.splitlines()):
        if not line or line.startswith("JOBID"):
            continue
        separator = next((mark for mark in "|\t" if mark in line), None)
        values = line.split(separator)
        values += [""] * (len(_COLUMNS) - len(values))
        rows.append(dict(zip(_COLUMNS, values, strict=False)))
    return rows


def array_squeue_rows(jobid: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the live rows belonging to a parent job or its array tasks."""
    parent = str(jobid)
    return [r for r in rows
            if str(r.get("jobid", "")) == parent
            or str(r.get("jobid", "")).startswith(parent + "_")]


def aggregate_squeue_state(rows: list[dict[str, Any]]) -> str | None:
    """Fold array-task states into the parent state used by the local queue."""
    states = [str(r.get("state", "")).upper() for r in rows]
    if not states:
        return None
    if "RUNNING" in states:
        return "RUNNING"
    if "PENDING" in states:
        return "PENDING"
    failed = next((s for s in states if s not in ("COMPLETED", "")), None)
    return failed or "COMPLETED"


def expand_array_path(path: str | None, parent_jobid: str, index: int) -> str | None:
    """Resolve SLURM's ``%A``/``%a`` filename tokens for one array task."""
    if not path:
        return None
    return str(path).replace("%A", str(parent_jobid)).replace("%a", str(index))


def parse_slurm_time(t: str | None) -> float:
    """SLURM ``d-hh:mm:ss`` / ``hh:mm:ss`` / ``mm:ss`` → seconds.

    Returns 0.0 on anything we can't parse rather than raising — the
    elapsed field can be blank for pending jobs.
    """
    if not t:
        return 0.0
    s = 0.0
    if "-" in t:
        days, t = t.split("-", 1)
        try:
            s += int(days) * 86400
        except ValueError:
            return 0.0
    parts = [int(x) for x in t.split(":") if x.isdigit()]
    while len(parts) < 3:
        parts.insert(0, 0)
    s += parts[0] * 3600 + parts[1] * 60 + parts[2]
    return s
