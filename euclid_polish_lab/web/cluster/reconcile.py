"""Bringing the recorded jobs in line with the cluster: what ``squeue`` lists, and a cancelled job."""

from __future__ import annotations

import contextlib
import re
import subprocess
import time
from typing import Any

from euclid_polish_lab.observability.job_log import JobLog
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster.accounting import collect
from euclid_polish_lab.web.cluster.durations import parse_duration_s
from euclid_polish_lab.web.cluster.squeue import (
    SqueueError,
    aggregate_squeue_state,
    array_squeue_rows,
    queued_jobs,
)
from euclid_polish_lab.web.cluster.states import SPECULATIVE_TERMINAL, TERMINAL_STATES
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_jobs import JobDB
from euclid_polish_lab.web.remote import SSHError, SSHRunner

#: ``sbatch`` answers before ``squeue`` lists the job, so a job missing this soon after it was sent is not
#: lost.
SUBMIT_GRACE_S = 120.0
#: ASCII digits only: the id goes into a shell command as it is.
_JOBID = re.compile(r"[0-9]+(?:_[0-9]+)?")


def refresh_from_squeue(ssh: SSHRunner) -> list[dict[str, str]]:
    """Ask ``squeue`` for the user's jobs, bring the recorded ones in line with it, and return its rows."""
    rows = queued_jobs(ssh)
    reconcile_with_squeue(rows, ssh=ssh)
    fasrc_jobs.mark_checked()
    return rows


def sync_pending_on_connect(
    ssh: SSHRunner | None,
    *,
    db: JobDB | None = None,
    job_log: JobLog | None = None,
    recent_limit: int = 50,
) -> dict[str, str]:
    """Settle the jobs that ended while the console was off or disconnected.

    Called whenever a session opens. Returns the changed states like :func:`reconcile_with_squeue`, and
    ``{}`` without a session or an answer from ``squeue``: connecting must not fail because of it.
    """
    if ssh is None or not ssh.is_connected():
        return {}
    try:
        rows = queued_jobs(ssh)
    except (SqueueError, SSHError, subprocess.TimeoutExpired):
        return {}
    changes = reconcile_with_squeue(rows, db=db, job_log=job_log, recent_limit=recent_limit, ssh=ssh)
    fasrc_jobs.mark_checked()
    return changes


def reconcile_with_squeue(squeue_rows: list[dict[str, Any]],
                          *, db: JobDB | None = None,
                          recent_limit: int = 50,
                          ssh: SSHRunner | None = None,
                          job_log: JobLog | None = None) -> dict[str, str]:
    """Set the state of the ``recent_limit`` newest recorded jobs from a list of ``squeue``.

    A listed job takes the state shown there. A job that is gone is ``DONE`` if it was seen running, else
    ``UNKNOWN``. Both are assumptions: a job so marked that is listed again goes back to its live state.

    With ``ssh``, the jobs that ended are also looked up in the accounting (:func:`_account`).
    Returns ``{jobid: new state}`` of the jobs that changed. ``db`` and ``job_log`` default to the
    console's own.
    """
    jobs = db if db is not None else fasrc_jobs.DB
    log = job_log if job_log is not None else fasrc_jobs.JOBLOG
    recorded = jobs.list_recent(recent_limit)
    changes: dict[str, str] = {}
    for job in recorded:
        state = _settle(jobs, job, squeue_rows)
        if state is not None and state != job.get("state"):
            changes[job["jobid"]] = state
    if ssh is not None:
        just_ended = [jobid for jobid, state in changes.items() if state in TERMINAL_STATES]
        ended_before = [job["jobid"] for job in recorded
                        if job.get("state") in TERMINAL_STATES and job["jobid"] not in just_ended]
        _account(ssh, log, just_ended, ended_before)
    return changes


def cancel_job(ssh: SSHRunner, jobid: str) -> None:
    """Cancel a job, or one task of an array (``123_4``). The record of an array stays as it is after a task
    was cancelled: its other tasks run on."""
    if not _JOBID.fullmatch(jobid):
        raise Refused("bad job id")
    rc, _out, err = ssh.run(f"scancel {jobid}", timeout=10)
    if rc != 0:
        raise Refused(err.strip(), 500)
    if "_" not in jobid:
        fasrc_jobs.DB.update_state(jobid, state="CANCELLED", ended_at=time.time())


def _settle(jobs: JobDB, job: dict[str, Any], squeue_rows: list[dict[str, Any]]) -> str | None:
    """Store the state ``squeue`` gives one recorded job, and return it; ``None`` when the record stays."""
    jobid, recorded = job["jobid"], job.get("state")
    listed = array_squeue_rows(jobid, squeue_rows)
    live = aggregate_squeue_state(listed)
    revived = recorded in SPECULATIVE_TERMINAL and live in ("RUNNING", "PENDING")
    if recorded in TERMINAL_STATES and not revived:
        return None
    now = time.time()
    if live is not None:
        started = (now - max(parse_duration_s(row.get("time")) or 0.0 for row in listed)
                   if live == "RUNNING" else None)
        jobs.update_state(jobid, state=live, started_at=started, clear_ended=revived)
        return live
    if job.get("started_at"):
        state = "DONE"
    elif now - (job.get("submitted_at") or 0.0) < SUBMIT_GRACE_S:
        return None
    else:
        state = "UNKNOWN"
    jobs.update_state(jobid, state=state, ended_at=now)
    return state


def _account(ssh: SSHRunner, log: JobLog, just_ended: list[str], ended_before: list[str]) -> None:
    """Record what ended jobs used, and the state ``squeue`` cannot tell (``CANCELLED``, ``TIMEOUT``).

    The accounting can lag the end of a job by minutes, so the jobs that ended earlier are asked about
    again as long as the log has no state for them.
    """
    logged = log.get_many(ended_before) if ended_before else {}
    without_answer = [jobid for jobid in ended_before
                      if jobid in logged and not (logged[jobid].get("state") or "").strip()]
    for jobid in (*just_ended, *without_answer):
        # A job without an answer is asked about again on a later pass; a page that polls must not fail on it.
        with contextlib.suppress(Exception):
            if not log.accounting_attempt_due(jobid):
                continue
            row = log.get(jobid)
            stats = collect(ssh, log, jobid, row.get("events_path") if row else None)
            if stats:
                log.record_post_mortem(jobid, stats)
