"""Reading the output of ``squeue``."""

from __future__ import annotations

from typing import Any

SQUEUE_FMT = "%i|%j|%T|%M|%l|%D|%R|%S"


def parse_squeue(text: str) -> list[dict[str, str]]:
    """Parse our fixed-format ``squeue`` output.

    We invoke squeue with ``--format`` and a pipe separator. The literal
    ``\\t`` in modern SLURM's format string is NOT expanded — it shows up
    as the two characters ``\t`` in the output, which silently broke the
    earlier tab-based split. Pipes are passed through literally.
    """
    rows: list[dict[str, str]] = []
    keys = ["jobid", "name", "state", "time", "time_limit",
            "nodes", "reason", "start_time"]
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("JOBID"):
            continue
        # Tolerate both pipe and tab separation so old runs of the helper
        # (or anyone pasting squeue output directly) still parse.
        if "|" in line:
            parts = line.split("|")
        elif "\t" in line:
            parts = line.split("\t")
        else:
            parts = line.split()
        if len(parts) < len(keys):
            parts += [""] * (len(keys) - len(parts))
        rows.append(dict(zip(keys, parts[: len(keys)], strict=False)))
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
