"""Bringing the recorded jobs in line with what ``squeue`` lists."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from euclid_polish.observability import JobLog
from euclid_polish.web import fasrc_jobs
from euclid_polish.web.cluster.accounting import fetch_accounting_stats, fetch_resource_summary
from euclid_polish.web.cluster.squeue import (
    SQUEUE_FMT,
    aggregate_squeue_state,
    array_squeue_rows,
    parse_slurm_time,
    parse_squeue,
)
from euclid_polish.web.cluster.states import SPECULATIVE_TERMINAL, TERMINAL_STATES
from euclid_polish.web.fasrc_jobs import JobDB

#: Grace period (seconds) before a submitted-but-never-seen-in-squeue job is
#: flagged UNKNOWN. ``sbatch`` returns before the controller reliably lists the
#: job, so a fresh job briefly absent from squeue is normal, not lost.
SUBMIT_GRACE_S = 120.0


def sync_pending_on_connect(
    ssh: Any,
    *,
    db: JobDB | None = None,
    job_log: JobLog | None = None,
    recent_limit: int = 50,
) -> dict[str, str]:
    """Re-sync every non-terminal DB row against SLURM, fill missing post-mortems.

    Called whenever the SSH session becomes available — at server
    startup (auto-connect succeeded) and at the manual
    ``/api/fasrc/connect`` POST handler. Catches the case where a job
    ran to completion while the server was offline: ``squeue`` no
    longer lists it, so :func:`reconcile_with_squeue` marks it
    ``DONE`` and (because ``ssh`` is passed) fetches its ``sacct``
    accounting row into the CSV log.

    Returns the same change dict as :func:`reconcile_with_squeue`.
    Silently returns ``{}`` if SSH is missing, disconnected, or the
    squeue call fails — startup sync must never break the connect
    handshake.
    """
    if ssh is None:
        return {}
    try:
        if not ssh.is_connected():
            return {}
        rc, out, _err = ssh.run(
            f"squeue -r -h -u $USER --format='{SQUEUE_FMT}'", timeout=15,
        )
    except Exception:
        return {}
    if rc != 0:
        return {}
    squeue_rows = parse_squeue(out)
    return reconcile_with_squeue(
        squeue_rows, db=db, job_log=job_log,
        recent_limit=recent_limit, ssh=ssh,
    )


def reconcile_with_squeue(squeue_rows: list[dict[str, Any]],
                          *, db: JobDB | None = None,
                          recent_limit: int = 50,
                          ssh: Any | None = None,
                          job_log: JobLog | None = None) -> dict[str, str]:
    """Cross-check the JobDB against a live ``squeue`` snapshot.

    For every non-terminal row among the ``recent_limit`` newest DB rows:

      * if its jobid IS in ``squeue_rows`` → set the DB state to whatever
        squeue says it is (RUNNING / PENDING / FAILED / …);
      * if its jobid is NOT in ``squeue_rows`` and the row has a
        ``started_at`` → the job ran and has since finished, mark
        ``DONE`` with ``ended_at = now``;
      * if its jobid is NOT in ``squeue_rows`` and ``started_at`` is
        missing → we never saw it start *and* it isn't queued anywhere
        we can ask about, so mark ``UNKNOWN`` (only once it is more than
        :data:`SUBMIT_GRACE_S` past submission).

    A speculatively finalised row (``DONE``/``UNKNOWN``,
    :data:`SPECULATIVE_TERMINAL`) that is alive in squeue again is re-synced
    the same way, with its ``ended_at`` cleared.

    Side effect: when a job transitions to a terminal state *and* an
    SSH handle is provided, Jobstats plus ``sacct`` are queried for that
    job and its post-mortem stats are folded into :data:`JOBLOG`. The CSV row was
    already created at submit time; this fills in the actuals columns
    (elapsed time, max RSS, exit code, …). Accounting failures are silent —
    we never want to break the reconcile pass over a missing accounting
    row.

    Returns a dict ``{jobid: new_state}`` for every row whose state we
    changed, which the caller can use to log/debug.

    ``db`` defaults to the module-level :data:`DB` singleton;
    ``job_log`` defaults to :data:`JOBLOG`. Tests pass isolated ones.
    """
    target_db  = db if db is not None else fasrc_jobs.DB
    target_log = job_log if job_log is not None else fasrc_jobs.JOBLOG
    changes: dict[str, str] = {}
    just_finalised: list[str] = []

    db_rows = list(target_db.list_recent(recent_limit))
    db_state_before = {s["jobid"]: (s.get("state") or "") for s in db_rows}
    for stored in db_rows:
        jobid = stored["jobid"]
        cur   = stored.get("state") or ""
        matching_rows = array_squeue_rows(jobid, squeue_rows)
        live = aggregate_squeue_state(matching_rows)
        alive = live in ("RUNNING", "PENDING")

        if cur in TERMINAL_STATES:
            # A speculatively-finalised job (DONE/UNKNOWN, assigned from a
            # prior "absent from squeue" pass) that is alive again in squeue
            # was finalised in error — squeue is the live truth, so fall
            # through and re-sync it. Authoritative terminal states stay put.
            if not (cur in SPECULATIVE_TERMINAL and alive):
                continue
            resurrecting = True
        else:
            resurrecting = False

        if matching_rows:
            assert live is not None
            if live == "RUNNING":
                target_db.update_state(
                    jobid, state="RUNNING",
                    started_at=time.time() - parse_slurm_time(
                        max((r.get("time", "") for r in matching_rows),
                            key=parse_slurm_time, default="")
                    ),
                    clear_ended=resurrecting,
                )
            else:
                target_db.update_state(jobid, state=live,
                                       clear_ended=resurrecting)
            if live != cur:
                changes[jobid] = live
                if live in TERMINAL_STATES:
                    just_finalised.append(jobid)
            continue

        # jobid is not in live squeue → finalise it.
        if stored.get("started_at"):
            target_db.update_state(jobid, state="DONE",
                                   ended_at=time.time())
            changes[jobid] = "DONE"
            just_finalised.append(jobid)
        else:
            # A job we never saw start may simply not be in squeue *yet*
            # (sbatch returns before the controller reliably lists it). Only
            # flag UNKNOWN once it's been missing well past submission, so a
            # fresh submission isn't killed in the UI the instant it lands.
            submitted = stored.get("submitted_at") or 0.0
            if (time.time() - submitted) < SUBMIT_GRACE_S:
                continue
            target_db.update_state(jobid, state="UNKNOWN",
                                   ended_at=time.time())
            changes[jobid] = "UNKNOWN"
            just_finalised.append(jobid)

    # Post-mortem accounting. We fetch sacct for jobs that JUST finalised
    # this pass AND (re)try any recent job that is terminal in the DB but
    # whose CSV log row still has no recorded state. sacct accounting lags
    # the job's actual end by minutes — especially for CANCELLED / TIMEOUT
    # — so a single fetch at finalisation often returns nothing and would
    # leave the per-step history panel stuck on "pending" forever. Since
    # reconcile runs on every dashboard poll, retrying here fills the row
    # in as soon as sacct catches up.
    needs_pm: list[str] = list(just_finalised)
    retry = [jid for jid, stt in db_state_before.items()
             if stt in TERMINAL_STATES and jid not in needs_pm]
    # One ledger read for all of them, not one per job.
    ledger_rows = target_log.get_many(retry) if retry else {}
    for jid in retry:
        row = ledger_rows.get(jid)
        if row is not None and not (row.get("state") or "").strip():
            needs_pm.append(jid)

    if ssh is not None and needs_pm:
        for jobid in needs_pm:
            try:
                if not target_log.accounting_attempt_due(jobid):
                    continue
                target_log.mark_accounting_attempt(jobid)
                stats = fetch_accounting_stats(ssh, jobid)
            except Exception:
                stats = None
            if not stats:
                continue
            # Merge the events stream's resource summary (GPU/CPU util)
            # into the sacct actuals before recording.
            pm_row = target_log.get(jobid)
            stats.update(fetch_resource_summary(
                ssh, pm_row.get("events_path") if pm_row else None))
            # record_post_mortem fills the CSV row's actuals AND its real
            # terminal ``state`` (e.g. CANCELLED / TIMEOUT) from sacct —
            # squeue can't report those, so without this the per-step
            # history panel would show the job stuck on "pending".
            with contextlib.suppress(Exception):
                target_log.record_post_mortem(jobid, stats)

    return changes
