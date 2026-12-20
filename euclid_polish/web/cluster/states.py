"""The states of a cluster job: which are final, and which one a page shows."""

from __future__ import annotations

from typing import Any

# Terminal states — once a row reaches any of these we stop reconciling
# it against squeue (except a speculative DONE/UNKNOWN that reappears
# alive, see ``SPECULATIVE_TERMINAL``). ``UNKNOWN`` is here too: it means
# "this job was tracked but disappeared from squeue without ever showing
# started_at", so we treat it as a failure mode.
TERMINAL_STATES = frozenset({
    "COMPLETED", "DONE", "FAILED", "CANCELLED", "TIMEOUT", "UNKNOWN",
})

#: Terminal states reconcile assigns *speculatively* from "absent from squeue"
#: (as opposed to the authoritative FAILED/CANCELLED/TIMEOUT/COMPLETED reported
#: by squeue/sacct). These are revocable: if such a job reappears in squeue
#: alive, squeue is the live source of truth and we un-finalise it. Without
#: this, a job that briefly vanished from one squeue snapshot (a controller
#: hiccup, a slow/empty squeue) stays terminal forever — the DB-driven
#: "current submission" view drops it while the squeue-driven sidebar still
#: shows it RUNNING.
SPECULATIVE_TERMINAL = frozenset({"DONE", "UNKNOWN"})

#: CSV ledger states that are not sacct's verdict yet: blank (no accounting
#: recorded) or one of the speculative states reconcile assigns from "absent
#: from squeue" (``SPECULATIVE_TERMINAL``).
_UNRESOLVED_LEDGER_STATES = frozenset({""}) | SPECULATIVE_TERMINAL

#: DB states that mean the job may still be running — never re-accounted.
_LIVE_DB_STATES = frozenset({"PENDING", "RUNNING", "REQUEUED", "RESIZING",
                             "SUSPENDED", "COMPLETING", "CONFIGURING"})


def normalize_state(state: Any) -> str:
    """``" cancelled by 1234 "`` → ``"CANCELLED"`` (upper case, sacct's
    ``by <uid>`` tail dropped); ``None`` → ``""``."""
    words = str(state or "").split()
    return words[0].upper() if words else ""


def ledger_is_final(ledger: Any) -> bool:
    """A ledger state that is sacct's final verdict: neither blank /
    speculative (``DONE``/``UNKNOWN``) nor a live snapshot (``RUNNING`` …
    recorded while the job still ran)."""
    s = normalize_state(ledger)
    return s not in _UNRESOLVED_LEDGER_STATES and s not in _LIVE_DB_STATES


def is_unresolved(ledger: Any, db_state: Any) -> bool:
    """The job's outcome is not settled and it is not live in the DB:

    * a blank / speculative ledger state (no sacct verdict yet), or
    * a stale live ledger state (``RUNNING``/``PENDING`` recorded while the
      job ran) that the DB has since finalised.
    """
    lg, db = normalize_state(ledger), normalize_state(db_state)
    if db in _LIVE_DB_STATES:
        return False
    if lg in _UNRESOLVED_LEDGER_STATES:
        return True
    return lg in _LIVE_DB_STATES and db != ""


def display_state(ledger: Any, db_state: Any) -> str:
    """The one state a history / logs row shows: sacct's final verdict when
    the ledger has one; else the DB state when it is live or finalised (a
    stale ``RUNNING`` ledger never outranks a DB ``CANCELLED``); else the
    speculative ledger / DB state; ``PENDING`` when nothing is known."""
    lg, db = normalize_state(ledger), normalize_state(db_state)
    if ledger_is_final(lg):
        return lg
    if db and (db in _LIVE_DB_STATES or db not in SPECULATIVE_TERMINAL
               or lg in _LIVE_DB_STATES):
        return db
    return lg or db or "PENDING"
