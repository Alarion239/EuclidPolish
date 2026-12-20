"""What a finished job used: ``jobstats``, ``sacct`` and the samples of its own event stream."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from euclid_polish.observability import JobLog
from euclid_polish.web import fasrc_jobs
from euclid_polish.web.cluster.states import (
    _LIVE_DB_STATES,
    SPECULATIVE_TERMINAL,
    is_unresolved,
    ledger_is_final,
    normalize_state,
)
from euclid_polish.web.fasrc_jobs import JobDB
from euclid_polish.web.job_status import fold_events
from euclid_polish.web.jobstats import fetch_jobstats_stats
from euclid_polish.web.sacct import fetch_sacct_stats


def fetch_resource_summary(ssh: Any, events_path: str | None) -> dict[str, Any]:
    """Fold a job's ``resource`` samples into post-mortem summary fields.

    ``cat``s the remote events file, folds it (reusing the same
    :func:`fold_events` the live status uses) and projects the
    :class:`ResourceUsage` aggregates onto :class:`JobRecord`'s
    ``gpu_util_*`` / ``gpu_mem_peak`` / ``cpu_util_*`` columns. Returns
    ``{}`` when SSH is down, the file is missing, or the job emitted no
    samples — so a job from before this feature simply leaves the columns
    blank. Percentages are rounded for a tidy CSV.
    """
    if not events_path or ssh is None or not ssh.is_connected():
        return {}
    try:
        rc, out, _err = ssh.run(
            f"cat {events_path} 2>/dev/null || true", timeout=10,
        )
    except Exception:
        return {}
    if rc != 0 or not out:
        return {}
    res = fold_events(out).resources
    if res is None or res.n_samples == 0:
        return {}

    def _r(x: float | None) -> str | None:
        return None if x is None else f"{x:.1f}"

    stats = {
        "gpu_util_mean": _r(res.gpu_mean),
        "gpu_util_peak": _r(res.gpu_peak),
        "gpu_mem_peak":  _r(res.gpu_mem_peak),
        "gpu_mem_util_peak": _r(res.gpu_mem_peak),
        "cpu_util_mean": _r(res.cpu_mean),
        "cpu_util_peak": _r(res.cpu_peak),
    }
    return {k: v for k, v in stats.items() if v is not None}


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_accounting_stats(ssh: Any, jobid: str) -> dict[str, Any] | None:
    """Collect authoritative Jobstats data with a sacct fallback.

    Jobstats supplies the job-scoped utilization and advisory notes while
    sacct remains useful for exit codes, MaxRSS, and accounting rows that are
    too short, too old, or otherwise unavailable to Jobstats.  A successful
    Jobstats lookup is therefore complemented by sacct when possible; a
    sacct-only result is still a valid post-mortem.
    """
    jobstats_stats = fetch_jobstats_stats(ssh, jobid)
    sacct_stats = fetch_sacct_stats(ssh, jobid)
    if not jobstats_stats and not sacct_stats:
        return None

    merged: dict[str, Any] = dict(sacct_stats or {})
    merged.update(jobstats_stats or {})
    if jobstats_stats:
        merged["accounting_source"] = (
            "jobstats+sacct" if sacct_stats else "jobstats"
        )
        merged["accounting_collected_at"] = (
            jobstats_stats.get("jobstats_collected_at") or _utc_now_iso()
        )
    else:
        merged["accounting_source"] = "sacct"
        merged["accounting_collected_at"] = _utc_now_iso()
    return merged


_LIVE_JOBSTATS_TTL_S = 30.0

_live_jobstats_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}


def fetch_live_jobstats(ssh: Any, jobid: str) -> dict[str, Any] | None:
    """Return a throttled Jobstats snapshot for a running job.

    The current-submission endpoint polls every few seconds.  Jobstats is a
    login-node report backed by cluster monitoring, so querying it on every
    UI poll would add needless SSH work.  A short in-process TTL keeps the
    live view useful without turning the dashboard into an accounting loop.
    """
    now = time.monotonic()
    cached = _live_jobstats_cache.get(str(jobid))
    if cached is not None and (now - cached[0]) < _LIVE_JOBSTATS_TTL_S:
        return cached[1]
    stats = fetch_jobstats_stats(ssh, jobid)
    _live_jobstats_cache[str(jobid)] = (now, stats)
    return stats


REFRESH_SCOPES = ("all", "unresolved")


def _refresh_candidates(scope: str, target_log: JobLog,
                        target_db: JobDB) -> list[dict[str, str]]:
    rows = [r for r in target_log.list_all() if r.get("jobid")]
    out = []
    for r in rows:
        db_row = target_db.get(r["jobid"]) or {}
        db_state = db_row.get("state")
        ledger = normalize_state(r.get("state"))
        if scope == "all":
            # Every finished row: any recorded non-live ledger state, plus a
            # stale live ledger state the DB has finalised. A blank row
            # (never accounted, maybe not even started) is left out.
            if (ledger and ledger not in _LIVE_DB_STATES) or (
                    ledger in _LIVE_DB_STATES and is_unresolved(ledger, db_state)):
                out.append(r)
        elif is_unresolved(ledger, db_state):
            out.append(r)
    return out


def refresh_all_post_mortems(
    ssh: Any, *, job_log: JobLog | None = None, db: JobDB | None = None,
    scope: str = "all",
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Re-pull Jobstats plus sacct for finalised jobs and re-record them.

    ``scope="all"`` re-queries every finished job of the CSV ledger — the
    one-shot backfill after a post-mortem field's computation changes (the
    normal reconcile only retries rows with a blank state); jobs whose
    accounting has expired keep their old values.

    ``scope="unresolved"`` reconciles the jobs whose outcome is unknown
    (:func:`is_unresolved`: a blank / ``UNKNOWN`` / ``DONE`` ledger state, or
    a stale ``RUNNING``/``PENDING`` one the DB has finalised), skipping jobs
    the DB still sees live (the same rule as the history's ``unresolved``
    filter).
    sacct's verdict fills the ledger and also replaces a speculative DB
    state (an authoritative one — FAILED/CANCELLED/TIMEOUT/COMPLETED — is
    never overwritten), so a job that vanished from squeue reads COMPLETED
    or FAILED again instead of UNKNOWN.

    ``progress(i, n, jobid)`` runs before job ``i`` of ``n`` (1-based) — a
    local job passes ``cap.tick`` so a cancel lands between jobs. Returns
    ``{ok, updated, total, scope, resolved: {jobid: sacct state}}``.
    """
    if scope not in REFRESH_SCOPES:
        raise ValueError(f"scope must be one of {REFRESH_SCOPES}, got {scope!r}")
    target_log = job_log if job_log is not None else fasrc_jobs.JOBLOG
    target_db = db if db is not None else fasrc_jobs.DB
    if ssh is None or not ssh.is_connected():
        return {"ok": False, "error": "not connected", "updated": 0, "total": 0,
                "scope": scope, "resolved": {}}
    candidates = _refresh_candidates(scope, target_log, target_db)
    updated = 0
    resolved: dict[str, str] = {}
    for i, r in enumerate(candidates, start=1):
        jobid = r["jobid"]
        db_row = target_db.get(jobid)
        db_state = normalize_state((db_row or {}).get("state"))
        was_unresolved = is_unresolved(r.get("state"), db_state)
        if progress is not None:
            progress(i, len(candidates), jobid)
        target_log.mark_accounting_attempt(jobid)
        try:
            stats = fetch_accounting_stats(ssh, jobid)
        except Exception:
            stats = None
        if not stats:
            continue
        # Fold the events stream's resource samples in alongside the
        # sacct actuals so the history panel keeps GPU/CPU util.
        stats.update(fetch_resource_summary(ssh, r.get("events_path")))
        if target_log.record_post_mortem(jobid, stats):
            updated += 1
        verdict = normalize_state(stats.get("state"))
        # Only a final verdict resolves anything: a live one (sacct still
        # reports RUNNING) never overwrites the DB.
        if not ledger_is_final(verdict):
            continue
        if db_row is not None and db_state in SPECULATIVE_TERMINAL:
            target_db.update_state(jobid, state=verdict)
        if was_unresolved or db_state in SPECULATIVE_TERMINAL:
            resolved[jobid] = verdict
    return {"ok": True, "updated": updated, "total": len(candidates),
            "scope": scope, "resolved": resolved}
