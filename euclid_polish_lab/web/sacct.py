"""SLURM ``sacct`` accounting client.

Pulls per-job resource usage from SLURM's accounting database via the
``sacct`` command over SSH, then folds the multi-row output into one
flat dict that :class:`euclid_polish_lab.observability.job_log.JobLog` can persist.

Why this is non-trivial
-----------------------
``sacct`` emits one row per *job step*, not per job. A typical batch
job ``12345`` will have three rows:

  * ``12345`` — top-level job record (Start / End / Elapsed / State /
    ExitCode / ReqMem / AllocCPUS / AllocTRES live here).
  * ``12345.batch`` — the script body's step (MaxRSS / AveRSS
    typically live here, not on the top row; TotalCPU is read from here
    first, falling back to the top row).
  * ``12345.extern`` — SLURM-internal accounting step, usually empty.

We need fields from both the main row (for state / timing /
allocation) and the ``.batch`` row (for peak memory / CPU seconds), so
the parser folds the rows together and returns the union.

Memory formatting
-----------------
SLURM reports memory with suffixes (``K`` / ``M`` / ``G`` / ``T``) and
sometimes per-core (``Mc``) or per-node (``Mn``). :func:`_parse_mem_mb`
normalizes everything to megabytes for storage.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from euclid_polish_lab.web.cluster.durations import parse_duration_s
from euclid_polish_lab.web.remote import SSHRunner

#: Fields fetched from ``sacct``. Order is enforced via ``-o`` so we
#: can index reliably. Pipe-separated (``-P``) so values containing
#: spaces (like start/end timestamps) don't break parsing.
_SACCT_FIELDS: tuple[str, ...] = (
    "JobID",
    "State",
    "ExitCode",
    "Start",
    "End",
    "ElapsedRaw",
    "CPUTimeRAW",
    "TotalCPU",
    "MaxRSS",
    "ReqMem",
    "ReqCPUS",
    "ReqTRES",
    "AllocCPUS",
    "AllocTRES",
    "Timelimit",
    # NVML job accounting (on FASRC's gpu partition): mean GPU compute util %
    # and peak GPU memory live here as gres/gpuutil + gres/gpumem on the batch
    # step — so GPU util is recoverable post-mortem for any job sacct still has.
    "TRESUsageInTot",
)


def build_sacct_command(jobid: str) -> str:
    """Return the exact shell command we run for one job's accounting."""
    fields = ",".join(_SACCT_FIELDS)
    # ``-P`` pipes, ``--noheader`` skips the header row, ``-j`` filters
    # to one job. ``-X`` would give us only the top-level row but we
    # need the ``.batch`` step's MaxRSS / TotalCPU too — fold below.
    return f"sacct -j {shlex.quote(str(jobid))} -P --noheader -o {fields}"


def fetch_sacct_stats(ssh: SSHRunner, jobid: str) -> dict[str, Any] | None:
    """Run ``sacct`` for ``jobid`` and return the folded post-mortem dict.

    Returns ``None`` when SSH is unavailable, when ``sacct`` errors, or
    when no rows come back (job never made it into the accounting DB,
    e.g. ``sbatch`` rejected it). The caller should leave the CSV row's
    post-mortem columns blank in that case rather than overwriting them
    with placeholders.
    """
    if ssh is None or not ssh.is_connected():
        return None
    rc, out, _err = ssh.run(build_sacct_command(jobid), timeout=15)
    if rc != 0 or not out.strip():
        return None
    return parse_sacct_output(out)


# ---------------------------------------------------------------------------
# Parser (pure, unit-testable)
# ---------------------------------------------------------------------------

def parse_sacct_output(text: str) -> dict[str, Any]:
    """Fold the rows of one job into the columns of a job record.

    The columns are those of :class:`~euclid_polish_lab.observability.job_log.JobRecord`.

    A job has a row of its own and rows for its steps. The peak memory, the CPU time and the GPU use are in
    the ``.batch`` step. The columns of the GPU are left out for a job without one.
    """
    rows = [
        dict(zip(_SACCT_FIELDS, line.split("|"), strict=False))
        for line in text.splitlines()
        if line.strip() and "|" in line
    ]
    if not rows:
        return {}
    tasks = [row for row in rows if re.fullmatch(r"\d+_\d+", row["JobID"])]
    batches = [row for row in rows if row["JobID"].endswith(".batch")]
    job = next((row for row in rows if re.fullmatch(r"\d+", row["JobID"])), tasks[0] if tasks else rows[0])
    if len(tasks) > 1:
        job = {**job, **_outcome_of_tasks(tasks)}

    cpu_seconds = _cpu_seconds(job, batches)
    granted = job.get("AllocTRES", "")
    granted_mb = _tres_mem_mb(granted)
    peaks = [peak for row in batches if (peak := _parse_mem_mb(row.get("MaxRSS"))) is not None]
    out: dict[str, Any] = {
        "state":           _clean_state(job.get("State")),
        "exit_code":       (job.get("ExitCode") or "").strip(),
        "started_at":      _normalize_sacct_time(job.get("Start")),
        "ended_at":        _normalize_sacct_time(job.get("End")),
        "elapsed_seconds": float(_parse_int(job.get("ElapsedRaw")) or 0),
        "cpu_seconds":     cpu_seconds,
        "cpu_efficiency":  _cpu_efficiency(cpu_seconds, job, tasks if len(tasks) > 1 else [job]),
        "max_rss_mb":      max(peaks, default=None),
        "alloc_cpus":      _parse_int(job.get("AllocCPUS")) or 0,
        "alloc_gpus":      _gres_count_from_tres(granted, "gres/gpu"),
        "alloc_memory_mb": granted_mb if granted_mb is not None else _parse_mem_mb(job.get("ReqMem")),
    }
    used = (batches[0].get("TRESUsageInTot") if batches else "") or job.get("TRESUsageInTot") or ""
    gpu_util = _parse_float(_tres_field(used, "gres/gpuutil"))
    if gpu_util is not None:
        out["gpu_util_mean"] = gpu_util
    gpu_mem_mb = _parse_mem_mb(_tres_field(used, "gres/gpumem"))
    if gpu_mem_mb is not None:
        # ``gpu_mem_peak`` is in MB here and in percent from the job's own samples; the second key is never
        # ambiguous.
        out["gpu_mem_peak"] = out["gpu_mem_peak_mb"] = gpu_mem_mb
    return out


def _outcome_of_tasks(tasks: list[dict[str, str]]) -> dict[str, str]:
    """State, exit code and time of an array: it completed only if every task did, and took as long as the
    longest one. What was granted stays that of one task."""
    failed = next((row for row in tasks if _clean_state(row.get("State")) not in ("", "COMPLETED")), None)
    elapsed = max(_parse_int(row.get("ElapsedRaw")) or 0 for row in tasks)
    outcome = {"State": "COMPLETED", "ElapsedRaw": str(elapsed)}
    if failed is not None:
        outcome.update(State=_clean_state(failed.get("State")), ExitCode=failed.get("ExitCode", ""))
    return outcome


def _cpu_seconds(job: dict[str, str], batches: list[dict[str, str]]) -> float:
    """The CPU time that was used. ``CPUTimeRAW`` is the time that was granted, so it says nothing."""
    used = sum(parse_duration_s(row.get("TotalCPU")) or 0.0 for row in batches)
    return used if used or len(batches) > 1 else parse_duration_s(job.get("TotalCPU")) or 0.0


def _cpu_efficiency(cpu_seconds: float, job: dict[str, str], tasks: list[dict[str, str]]) -> float | None:
    """The used part of the CPU time granted to the tasks (a plain job is its own only task)."""
    granted = sum((_parse_int(task.get("ElapsedRaw")) or 0)
                  * (_parse_int(task.get("AllocCPUS")) or _parse_int(job.get("AllocCPUS")) or 0)
                  for task in tasks)
    return cpu_seconds / granted if granted > 0 else None


# ---------------------------------------------------------------------------
# Field parsers
# ---------------------------------------------------------------------------

_STATE_TAIL_RE = re.compile(r"\s+by\s+\S+$")


def _clean_state(s: str | None) -> str:
    """``"CANCELLED by 1234"`` → ``"CANCELLED"``; everything else passes through."""
    if not s:
        return ""
    return _STATE_TAIL_RE.sub("", s.strip())


def _parse_int(s: Any) -> int | None:
    if s is None or s == "":
        return None
    try:
        return int(str(s).strip())
    except (TypeError, ValueError):
        return None


def _parse_float(s: Any) -> float | None:
    if s is None or s == "":
        return None
    try:
        return float(str(s).strip())
    except (TypeError, ValueError):
        return None


def _tres_field(tres: str | None, key: str) -> str | None:
    """Value of ``key`` in a comma-separated TRES string.

    e.g. ``_tres_field("cpu=1,gres/gpuutil=42,gres/gpumem=79638M", "gres/gpuutil")
    -> "42"``. Returns ``None`` when the key is absent.
    """
    for part in (tres or "").split(","):
        k, sep, v = part.partition("=")
        if sep and k.strip() == key:
            return v.strip()
    return None


_MEM_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([KMGT]?)\s*([cn]?)\s*$",
                     re.IGNORECASE)
_MEM_UNIT_MB = {"": 1.0 / 1024.0 / 1024.0,   # bytes → MB (rare)
                "K": 1.0 / 1024.0,           # KB
                "M": 1.0,                    # MB
                "G": 1024.0,                 # GB
                "T": 1024.0 * 1024.0}        # TB


def _parse_mem_mb(s: Any) -> float | None:
    """Parse a SLURM memory string into MB.

    Handles ``"1234K"`` (KB), ``"5.5G"`` (GB), ``"512M"`` (MB),
    ``"8000Mc"`` (per-core suffix — we drop the suffix, the value is
    still per-allocated-unit), and bare numbers (assumed bytes).
    """
    if not s:
        return None
    m = _MEM_RE.match(str(s))
    if not m:
        return None
    val   = float(m.group(1))
    unit  = m.group(2).upper()
    return val * _MEM_UNIT_MB.get(unit, 1.0)


def _normalize_sacct_time(s: Any) -> str:
    """``sacct`` emits ``"2026-05-26T14:33:21"`` (local time) or
    ``"Unknown"``. Pass through the ISO-looking ones, drop the rest."""
    if not s:
        return ""
    raw = str(s).strip()
    if raw in ("Unknown", "None", "N/A"):
        return ""
    return raw


_TRES_GPU_RE = re.compile(r"(?:^|,)\s*gres/gpu(?:[^=,]*)=(\d+)")
_TRES_MEM_RE = re.compile(r"(?:^|,)\s*mem=([0-9]+\.?[0-9]*)([KMGT]?)",
                          re.IGNORECASE)


def _gres_count_from_tres(tres: str | None, key_prefix: str) -> int:
    """Count GPUs from an ``AllocTRES`` string.

    SLURM emits ``"cpu=4,gres/gpu=1,mem=8000M"`` for a one-GPU job.
    Some sites tag the GPU type as ``gres/gpu:a100=1`` — accept any
    suffix after ``gres/gpu``.
    """
    if not tres or key_prefix not in tres:
        return 0
    m = _TRES_GPU_RE.search(tres)
    return int(m.group(1)) if m else 0


def _tres_mem_mb(tres: str | None) -> float | None:
    """Parse the ``mem=`` field from a TRES string into MB."""
    if not tres:
        return None
    m = _TRES_MEM_RE.search(tres)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2).upper()
    return val * _MEM_UNIT_MB.get(unit, 1.0)
