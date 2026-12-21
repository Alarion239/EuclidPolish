"""A local, fail-stop submission queue for FASRC jobs.

Only one cluster job runs at a time. When a job is submitted while
another is still active, the new one is *queued locally* (on the laptop,
never on the cluster) instead of being ``sbatch``'d immediately. When the
active job finishes:

  * **success** (sacct ``COMPLETED``) → the next queued job is submitted;
  * **failure** — anything else terminal, **including OOM**
    (``OUT_OF_MEMORY``), ``FAILED``, ``TIMEOUT``, ``CANCELLED``,
    ``NODE_FAIL`` … → the queue **halts** and nothing else is submitted.

The queue is persisted to ``~/.euclid_polish/fasrc_queue.json`` so it
survives a WebUI restart while a cluster job keeps running. Promotion is
driven by :meth:`JobQueue.tick`, run by the server-side :class:`QueueTicker`
thread right after it reconciles the JobDB against ``squeue`` — never by a
GET (a polled GET that could ``sbatch`` is triggerable cross-site).

This module owns *no* knowledge of how to build/submit a job: the caller
passes a ``submit_fn(spec) -> (slurm_id, payload)`` so the routing layer
keeps the sbatch-rendering logic.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

from euclid_polish.io.damaged import DamagedFileError
from euclid_polish_lab.io.settings_file import read_settings, write_settings
from euclid_polish_lab.web import fasrc_config

QUEUE_PATH = os.path.join(fasrc_config.CONFIG_DIR, "fasrc_queue.json")

# sacct/DB states that mean "still going" (not yet an outcome).
_ACTIVE_STATES = frozenset({
    "RUNNING", "PENDING", "REQUEUED", "RESIZING", "SUSPENDED",
    "COMPLETING", "CONFIGURING",
})
# How long we wait for sacct to report an outcome after a job leaves
# squeue (state ``DONE``) before treating the silence as a failure — we
# must NOT promote on an unknown outcome (could have been an OOM).
_SACCT_GRACE_S = 1800.0


def job_outcome(jobid: str, db: Any, joblog: Any) -> tuple[str, str]:
    """Classify a job as ``("success"|"failure"|"pending", state)``.

    Authoritative source is sacct (folded into the CSV ``joblog`` by the
    reconcile pass): ``COMPLETED`` → success; any other *terminal* state
    — ``FAILED`` / ``TIMEOUT`` / ``CANCELLED`` / ``OUT_OF_MEMORY`` /
    ``NODE_FAIL`` … → failure. Until sacct settles we fall back to the DB
    row; a job that left squeue (``DONE``) but has no sacct verdict yet is
    ``pending`` (we wait) until ``_SACCT_GRACE_S`` elapses, after which the
    silence is treated as a failure so we never submit past an
    unconfirmed result.
    """
    log = joblog.get(jobid) if joblog is not None else None
    s = ((log.get("state") if log else "") or "").strip().upper()
    if s == "COMPLETED":
        return ("success", s)
    if s and s not in _ACTIVE_STATES:
        return ("failure", s)          # FAILED / OUT_OF_MEMORY / TIMEOUT / …

    row = db.get(jobid) if db is not None else None
    ds = ((row.get("state") if row else "") or "").strip().upper()
    if ds in ("", "RUNNING", "PENDING") or ds in _ACTIVE_STATES:
        return ("pending", ds or "PENDING")
    if ds == "COMPLETED":
        return ("success", ds)
    if ds == "DONE":
        # Left squeue; wait for sacct, but don't wait forever.
        ended = (row or {}).get("ended_at") or 0
        if ended and (time.time() - float(ended)) > _SACCT_GRACE_S:
            return ("failure", "NO_SACCT")
        return ("pending", "DONE")
    # Anything else (FAILED/CANCELLED/TIMEOUT/UNKNOWN/OUT_OF_MEMORY/…).
    return ("failure", ds or "UNKNOWN")


class JobQueue:
    """Persistent, single-lane, fail-stop submission queue."""

    def __init__(self, path: str = QUEUE_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self.items: list[dict[str, Any]] = []
        self.active_jobid: str | None = None
        self.halted: bool = False
        self.halted_reason: str | None = None
        self._load()

    # ------------------------------- persistence --------------------------

    def _load(self) -> None:
        try:
            d = read_settings(self.path)
        except DamagedFileError:
            # Kept aside for the user, because the next change of the queue writes the file again.
            os.replace(self.path, self.path + ".damaged")
            self._halt(f"the saved queue could not be read and is now {self.path}.damaged. Submit the jobs "
                       "that were waiting in it again.")
            return
        self.items = d.get("items", []) or []
        self.active_jobid = d.get("active_jobid")
        self.halted = bool(d.get("halted", False))
        self.halted_reason = d.get("halted_reason")

    def _save(self) -> None:
        write_settings(self.path, {
            "items":         self.items,
            "active_jobid":  self.active_jobid,
            "halted":        self.halted,
            "halted_reason": self.halted_reason,
        })

    # ------------------------------- queries ------------------------------

    def active_is_running(self, db: Any) -> bool:
        """True if a job is currently active (so a new submit must queue).

        Adopts any externally-running job as the active one so the queue
        respects jobs launched outside it (or before a restart).
        """
        with self._lock:
            aid = self.active_jobid
            if aid:
                row = db.get(aid)
                st = ((row.get("state") if row else "") or "").upper()
                if row is not None and (st in ("PENDING", "RUNNING")
                                        or st in _ACTIVE_STATES or st == ""):
                    return True
            for r in db.list_recent(10):
                st = (r.get("state") or "").upper()
                if st in ("PENDING", "RUNNING") or st in _ACTIVE_STATES:
                    self.active_jobid = r["jobid"]
                    self._save()
                    return True
            return False

    def public(self) -> dict[str, Any]:
        """Jsonify-able snapshot for the UI (``names`` is the list of labels)."""
        with self._lock:
            return {
                "names":         [it.get("label", "(job)") for it in self.items],
                # Per-item detail for the queue panel (remove one, see what
                # runs next). The stored ``spec`` stays server-side: its form
                # can embed large calibration JSON.
                "items":         [{"id": it["id"], "label": it.get("label", ""),
                                   "step": (it.get("spec") or {}).get("step"),
                                   "queued_at": it.get("queued_at"),
                                   "position": i + 1}
                                  for i, it in enumerate(self.items)],
                "count":         len(self.items),
                "active_jobid":  self.active_jobid,
                "halted":        self.halted,
                "halted_reason": self.halted_reason,
            }

    # ------------------------------- mutations ----------------------------

    def enqueue(self, spec: dict[str, Any], label: str) -> dict[str, Any]:
        with self._lock:
            item = {"id": uuid.uuid4().hex[:8], "label": label,
                    "spec": spec, "queued_at": time.time()}
            self.items.append(item)
            self._save()
            return item

    def on_direct_submit(self, jobid: str) -> None:
        """Mark a just-submitted job as the active lane occupant."""
        with self._lock:
            self.active_jobid = jobid
            self._save()

    def resume(self) -> None:
        """Clear a halt (e.g. on an explicit fresh submit)."""
        with self._lock:
            self.halted = False
            self.halted_reason = None
            self._save()

    def resume_after_halt(self, db: Any, joblog: Any) -> dict[str, Any]:
        """Clear a halt so the queue continues past the job that stopped it.

        A halt after a *failed* active job leaves that job as ``active_jobid``;
        :meth:`tick` would re-classify it as a failure and halt again at once.
        Resuming therefore drops a failed active job from the lane (a still
        running or successful one stays, so the lane is never double-booked);
        the next :meth:`tick` promotes the head of the queue. A no-op when the
        queue is not halted.
        """
        with self._lock:
            if not self.halted:
                return self.public()
            aid = self.active_jobid
            if aid is not None:
                outcome, _state = job_outcome(aid, db, joblog)
                if outcome == "failure":
                    self.active_jobid = None
            self.halted = False
            self.halted_reason = None
            self._save()
            return self.public()

    def clear(self) -> dict[str, Any]:
        """Drop all queued items and clear any halt. Leaves active untouched."""
        with self._lock:
            self.items = []
            self.halted = False
            self.halted_reason = None
            self._save()
            return self.public()

    def remove(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            self.items = [it for it in self.items if it["id"] != item_id]
            self._save()
            return self.public()

    def _halt(self, reason: str) -> None:
        self.halted = True
        self.halted_reason = reason
        self._save()

    # ------------------------------- promotion ----------------------------

    def tick(self, db: Any, joblog: Any, ssh: Any,
             submit_fn: Callable[[dict[str, Any]],
                                 tuple[str | None, dict[str, Any]]]) -> None:
        """Advance the queue: promote on success, halt on failure.

        Idempotent and cheap — safe to call on every ticker pass. Does
        nothing while halted, while the active job is still pending, or
        when SSH is down (a promotion needs to ``sbatch``).
        """
        with self._lock:
            if self.halted:
                return
            if ssh is None or not getattr(ssh, "is_connected", lambda: False)():
                return
            aid = self.active_jobid
            if aid is not None:
                outcome, state = job_outcome(aid, db, joblog)
                if outcome == "pending":
                    return
                if outcome == "failure":
                    self._halt(f"job {aid} ended {state} — queue stopped; "
                               "nothing further will be submitted.")
                    return
                # success → fall through and promote the next item
            self._promote(submit_fn)

    def _promote(self,
                 submit_fn: Callable[[dict[str, Any]],
                                     tuple[str | None, dict[str, Any]]]) -> None:
        if not self.items:
            self.active_jobid = None
            self._save()
            return
        item = self.items[0]
        try:
            slurm_id, payload = submit_fn(item["spec"])
        except Exception as e:                       # never let a submit crash the ticker pass
            self._halt(f"submitting queued '{item.get('label')}' raised "
                       f"{type(e).__name__}: {e}")
            return
        if not slurm_id:
            self._halt(f"submitting queued '{item.get('label')}' failed: "
                       f"{payload.get('error', 'unknown error')}")
            return
        self.items.pop(0)
        self.active_jobid = slurm_id
        self._save()


#: Process-wide singleton; tests swap in their own via
#: ``monkeypatch.setattr(fasrc_queue, "QUEUE", JobQueue(path=str(tmp_path / "fasrc_queue.json")))``.
QUEUE = JobQueue()


class QueueTicker:
    """A daemon thread that runs the queue ``step`` every ``interval_s``.

    The step (built by ``routes/fasrc``: ``squeue`` reconcile, then
    :meth:`JobQueue.tick`) is the ONLY place a queued job is promoted.
    :meth:`poke` runs it right away (after an enqueue or a resume). A failing
    step is logged and retried at the next interval; the thread never dies
    of it.
    """

    def __init__(self, interval_s: float = 20.0) -> None:
        self.interval_s = float(interval_s)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self, step: Callable[[], None]) -> bool:
        """Start the thread (``False`` when it already runs)."""
        with self._lock:
            if self.running:
                return False
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, args=(step,), daemon=True,
                                            name="fasrc-queue-ticker")
            self._thread.start()
            return True

    def poke(self) -> None:
        """Run the step now (no-op when the thread is not running)."""
        self._wake.set()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _loop(self, step: Callable[[], None]) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.interval_s)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                step()
            except Exception:  # noqa: BLE001 - keep ticking; the next pass retries
                traceback.print_exc()


#: The server's ticker (started by ``app.main`` and by the queueing POSTs).
TICKER = QueueTicker()
