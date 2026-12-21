"""What a finished job used: ``jobstats``, ``sacct`` and the samples of its own event stream."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from euclid_polish_lab.observability.job_log import JobLog
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster import error_tails
from euclid_polish_lab.web.cluster.states import (
    LIVE_STATES,
    SPECULATIVE_TERMINAL,
    is_unresolved,
    ledger_is_final,
    normalize_state,
)
from euclid_polish_lab.web.fasrc_jobs import JobDB
from euclid_polish_lab.web.job_status import fold_events
from euclid_polish_lab.web.jobs import REGISTRY as JOB_REGISTRY
from euclid_polish_lab.web.jobs import Job
from euclid_polish_lab.web.jobstats import fetch_jobstats_stats
from euclid_polish_lab.web.remote import SSHError, SSHRunner
from euclid_polish_lab.web.sacct import fetch_sacct_stats

#: Which jobs a refresh asks about: every finished one, or those whose outcome is not known.
REFRESH_SCOPES = ("all", "unresolved")


def fetch_resource_summary(ssh: SSHRunner | None, events_path: str | None) -> dict[str, Any]:
    """The GPU and CPU use a job wrote into its event stream, as columns of :class:`JobRecord`.

    ``{}`` when the stream cannot be read or holds no samples.
    """
    if not events_path or ssh is None or not ssh.is_connected():
        return {}
    try:
        rc, out, _err = ssh.run(f"cat {events_path} 2>/dev/null || true", timeout=10)
    except (subprocess.TimeoutExpired, SSHError):
        return {}
    used = fold_events(out).resources if rc == 0 and out else None
    if used is None or used.n_samples == 0:
        return {}
    percent = {
        "gpu_util_mean": used.gpu_mean,
        "gpu_util_peak": used.gpu_peak,
        "gpu_mem_peak":  used.gpu_mem_peak,
        "gpu_mem_util_peak": used.gpu_mem_peak,
        "cpu_util_mean": used.cpu_mean,
        "cpu_util_peak": used.cpu_peak,
    }
    return {column: f"{value:.1f}" for column, value in percent.items() if value is not None}


def fetch_accounting_stats(ssh: SSHRunner, jobid: str) -> dict[str, Any] | None:
    """What ``sacct`` and ``jobstats`` know of a job, or ``None``.

    Jobstats has the use of the job and advice on it; ``sacct`` has the exit code and the peak memory, and
    also the jobs that are too short or too old for Jobstats. Where both have a value, Jobstats is taken.
    """
    jobstats = fetch_jobstats_stats(ssh, jobid)
    sacct = fetch_sacct_stats(ssh, jobid)
    if not jobstats and not sacct:
        return None
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not jobstats:
        return {**(sacct or {}), "accounting_source": "sacct", "accounting_collected_at": now}
    return {**(sacct or {}), **jobstats,
            "accounting_source": "jobstats+sacct" if sacct else "jobstats",
            "accounting_collected_at": jobstats.get("jobstats_collected_at") or now}


def collect(ssh: SSHRunner, job_log: JobLog, jobid: str, events_path: str | None) -> dict[str, Any] | None:
    """Everything known about a finished job. The attempt is logged, so a job without an answer is not asked
    about on every poll. Of a job that failed, the end of the error log is kept too."""
    job_log.mark_accounting_attempt(jobid)
    try:
        stats = fetch_accounting_stats(ssh, jobid)
    except (subprocess.TimeoutExpired, SSHError):
        return None
    if stats:
        stats.update(fetch_resource_summary(ssh, events_path))
        row = job_log.get(jobid)
        if row and normalize_state(stats.get("state")) in error_tails.FAILED_STATES:
            error_tails.save(ssh, row)
    return stats


_LIVE_JOBSTATS_TTL_S = 30.0
_live_jobstats_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}


def fetch_live_jobstats(ssh: SSHRunner, jobid: str) -> dict[str, Any] | None:
    """Jobstats of a running job, asked at most every 30 s: the page polls faster than the report changes."""
    now = time.monotonic()
    cached = _live_jobstats_cache.get(str(jobid))
    if cached is not None and (now - cached[0]) < _LIVE_JOBSTATS_TTL_S:
        return cached[1]
    stats = fetch_jobstats_stats(ssh, jobid)
    _live_jobstats_cache[str(jobid)] = (now, stats)
    return stats


def _refreshable(row: dict[str, str], db_state: Any, scope: str) -> bool:
    """Whether a refresh of ``scope`` asks about this row of the log. A row without any state may belong to a
    job that has not started; only ``unresolved`` asks about it."""
    logged = normalize_state(row.get("state"))
    if scope == "unresolved" or logged in LIVE_STATES:
        return is_unresolved(logged, db_state)
    return bool(logged)


def refresh_all_post_mortems(
    ssh: SSHRunner | None, *, job_log: JobLog | None = None, db: JobDB | None = None,
    scope: str = "all",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Ask again what finished jobs used, and record the answers.

    ``scope="all"`` asks about every finished job of the log, which is how a new column gets filled for old
    jobs. ``scope="unresolved"`` asks about the jobs whose outcome is not known
    (:func:`~euclid_polish_lab.web.cluster.states.is_unresolved`). A job the accounting has forgotten keeps
    its values. A final state from ``sacct`` also replaces a state the database only assumed.

    ``progress(i, n, jobid)`` runs before job ``i`` of ``n``, counted from 1; it may raise to stop.
    Returns ``{ok, updated, total, scope, resolved: {jobid: state}}``.
    """
    if scope not in REFRESH_SCOPES:
        raise ValueError(f"scope must be one of {REFRESH_SCOPES}, got {scope!r}")
    log = job_log if job_log is not None else fasrc_jobs.JOBLOG
    jobs = db if db is not None else fasrc_jobs.DB
    if ssh is None or not ssh.is_connected():
        return {"ok": False, "error": "not connected", "updated": 0, "total": 0,
                "scope": scope, "resolved": {}}
    rows = [row for row in log.list_all() if row.get("jobid")
            and _refreshable(row, (jobs.get(row["jobid"]) or {}).get("state"), scope)]
    updated = 0
    resolved: dict[str, str] = {}
    for i, row in enumerate(rows, start=1):
        jobid = row["jobid"]
        db_row = jobs.get(jobid)
        db_state = normalize_state((db_row or {}).get("state"))
        if progress is not None:
            progress(i, len(rows), jobid)
        stats = collect(ssh, log, jobid, row.get("events_path"))
        if not stats:
            continue
        updated += bool(log.record_post_mortem(jobid, stats))
        verdict = normalize_state(stats.get("state"))
        if not ledger_is_final(verdict):
            continue
        assumed = db_state in SPECULATIVE_TERMINAL
        if db_row is not None and assumed:
            jobs.update_state(jobid, state=verdict)
        if assumed or is_unresolved(row.get("state"), db_state):
            resolved[jobid] = verdict
    return {"ok": True, "updated": updated, "total": len(rows), "scope": scope, "resolved": resolved}


def start_refresh(ssh: SSHRunner, scope: str) -> tuple[Job, bool]:
    """Refresh in a local job that can be cancelled between two cluster jobs: ``(job, whether it is new)``."""
    def run(cap: Any) -> dict[str, Any]:
        def progress(i: int, n: int, jobid: str) -> None:
            cap.tick(i - 1, n, f"sacct {jobid}")
        result = refresh_all_post_mortems(ssh, scope=scope, progress=progress)
        if not result["ok"]:
            raise RuntimeError(result["error"])
        cap.write(f"{result['updated']} of {result['total']} job(s) re-recorded\n")
        for jobid, state in sorted(result["resolved"].items()):
            cap.write(f"  {jobid}: {state}\n")
        return result

    label = ("FASRC: reconcile unresolved job states" if scope == "unresolved"
             else "FASRC: re-pull accounting for every job")
    return JOB_REGISTRY.spawn_exclusive(label, run, kind="fasrc-accounting")
