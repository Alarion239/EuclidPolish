"""The jobs submitted from the console: what was sent, and what became of it.

Two records are kept. :data:`DB` (:class:`JobDB`, sqlite under ``~/.euclid_polish``) holds the live
state of every job and outlives a restart of the server. :data:`JOBLOG` is a CSV file with one row
per job, its request and what it used, readable without any database tool.

The modules of :mod:`euclid_polish_lab.web.cluster` write both. A running job's progress comes from its
event stream (:mod:`euclid_polish_lab.web.job_status`) and is not stored here.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from datetime import UTC, datetime
from typing import Any

from euclid_polish_lab.observability.job_log import JobLog
from euclid_polish_lab.web import fasrc_config

DB_DIR  = fasrc_config.CONFIG_DIR
DB_PATH = os.path.join(DB_DIR, "fasrc_jobs.db")
#: Append-once-update-many submission log. Separate from sqlite so the
#: file can be ``cat``'d / loaded into pandas / diffed in git without
#: any database tooling.
JOB_LOG_PATH = os.path.join(DB_DIR, "fasrc_job_log.csv")

SCHEMA = """
CREATE TABLE IF NOT EXISTS fasrc_jobs (
    jobid           TEXT PRIMARY KEY,
    submitted_at    REAL,
    label           TEXT,
    params_json     TEXT,
    script_path     TEXT,
    log_path        TEXT,
    err_path        TEXT,
    events_path     TEXT,
    state           TEXT,
    started_at      REAL,
    ended_at        REAL,
    last_seen       REAL,
    runtime_seconds REAL,
    step_id         TEXT
);
"""


def _ensure_schema_columns(conn: sqlite3.Connection) -> None:
    """Add new columns to an existing DB without losing data.

    Runs every time :class:`JobDB` is constructed. Sqlite's ``ALTER
    TABLE ADD COLUMN`` is non-failing if we wrap it — pre-existing
    column raises ``OperationalError`` which we swallow.
    """
    for col_def in (
        "runtime_seconds REAL",
        "step_id TEXT",
        "events_path TEXT",
    ):
        try:
            conn.execute(f"ALTER TABLE fasrc_jobs ADD COLUMN {col_def}")
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise


# ---------------------------------------------------------------------------
# Sqlite-backed job history
# ---------------------------------------------------------------------------

class JobDB:
    def __init__(self, path: str = DB_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        with self._conn() as c:
            c.executescript(SCHEMA)
            _ensure_schema_columns(c)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    # ---------------- CRUD --------------------------------------------------

    def insert(
        self,
        jobid: str,
        *,
        label:       str,
        params:      dict[str, Any],
        script_path: str,
        log_path:    str,
        err_path:    str,
        events_path: str | None = None,
    ) -> None:
        with self._conn() as c:
            c.execute(
                """
                INSERT OR REPLACE INTO fasrc_jobs
                  (jobid, submitted_at, label, params_json, script_path,
                   log_path, err_path, events_path, state, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (jobid, time.time(), label, json.dumps(params),
                 script_path, log_path, err_path, events_path, time.time()),
            )

    def update_state(self, jobid: str, *, state: str,
                     started_at: float | None = None,
                     ended_at: float | None = None,
                     clear_ended: bool = False) -> None:
        sets, args = ["state = ?", "last_seen = ?"], [state, time.time()]
        if started_at is not None:
            sets.append("started_at = COALESCE(started_at, ?)")
            args.append(started_at)
        if clear_ended:
            # Resurrecting a wrongly-finalized job back to a live state — drop
            # the stale ended_at so the row reads as genuinely in-flight.
            sets.append("ended_at = NULL")
        elif ended_at is not None:
            sets.append("ended_at = ?")
            args.append(ended_at)
        args.append(jobid)
        with self._conn() as c:
            c.execute(f"UPDATE fasrc_jobs SET {', '.join(sets)} "
                      f"WHERE jobid = ?", args)

    def set_step_id(self, jobid: str, step_id: str) -> None:
        """Tag a job with its pipeline step id (for per-step history)."""
        with self._conn() as c:
            c.execute("UPDATE fasrc_jobs SET step_id = ?, last_seen = ? "
                      "WHERE jobid = ?",
                      (str(step_id), time.time(), jobid))

    def get(self, jobid: str) -> dict[str, Any] | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM fasrc_jobs WHERE jobid = ?",
                          (jobid,)).fetchone()
        return dict(r) if r else None

    def list_recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM fasrc_jobs ORDER BY submitted_at DESC "
                "LIMIT ?", (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_by_step(self, step_id: str) -> list[dict[str, Any]]:
        """Every recorded submission of one FASRC step, newest first."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM fasrc_jobs WHERE step_id = ? ORDER BY submitted_at DESC",
                (step_id,)).fetchall()
        return [dict(r) for r in rows]

    def list_live(self) -> list[dict[str, Any]]:
        """Every ``PENDING``/``RUNNING`` row, newest first — however old
        (no ``LIMIT``: a long-queued job must not fall out of view)."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM fasrc_jobs WHERE state IN ('PENDING', 'RUNNING') "
                "ORDER BY submitted_at DESC",
            ).fetchall()
        return [dict(r) for r in rows]


DB = JobDB()
#: Module-level singleton; tests can swap in their own log via
#: ``monkeypatch.setattr(fasrc_jobs, "JOBLOG", JobLog(tmp_csv))``.
JOBLOG = JobLog(JOB_LOG_PATH)


# ---------------------------------------------------------------------------
# How old the job log is, and what an import found on the cluster
# ---------------------------------------------------------------------------

#: The columns of the job log that date what it records. ``accounting_collected_at`` is not one: the console
#: may ask about an old job at any time.
_RECORDED_AT = ("submitted_at", "ended_at")


def _beside_log(suffix: str) -> str:
    """A file that belongs to :data:`JOBLOG`, next to it."""
    return JOBLOG.csv_path + suffix


def _moment(text: Any) -> datetime | None:
    """An ISO time of the log; one without a zone is local time."""
    try:
        return datetime.fromisoformat(str(text or "").strip().replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def mark_imported() -> None:
    """Note that an import has just read the accounting, so no run up to now is missing from the log.

    An answer of ``squeue`` says nothing of the kind: it lists only the jobs that are still live."""
    with contextlib.suppress(OSError), open(_beside_log(".imported"), "w", encoding="utf-8") as f:
        f.write(datetime.now(UTC).isoformat(timespec="seconds"))


def log_updated_at() -> str | None:
    """Up to when the job log is known to be complete: the newest submission or end it records, or the last
    completed import; None for an empty log that no import has read."""
    stamps = [_moment(row.get(column)) for row in JOBLOG.list_all() for column in _RECORDED_AT]
    with contextlib.suppress(OSError), open(_beside_log(".imported"), encoding="utf-8") as f:
        stamps.append(_moment(f.read()))
    newest = max((stamp for stamp in stamps if stamp is not None), default=None)
    return None if newest is None else newest.isoformat(timespec="seconds")


def cluster_members() -> dict[str, Any]:
    """``{name: facts}`` of the model folders the last import saw on the cluster; empty without one."""
    try:
        with open(_beside_log(".cluster-members.json"), encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def save_cluster_members(members: dict[str, Any]) -> None:
    with open(_beside_log(".cluster-members.json"), "w", encoding="utf-8") as f:
        json.dump(members, f, sort_keys=True)


# ---------------------------------------------------------------------------
# Compact params: history / tracking rows without the embedded payload blobs
# ---------------------------------------------------------------------------

#: A private (``_``-prefixed) param above this many serialized characters is
#: an embedded payload (population calibration, star prior, …) that the
#: server re-resolves at submit — never shown, never cloned back.
_PRIVATE_BLOB_CHARS = 1024
#: Any other value above this is dropped from a listing too (with its size).
_PUBLIC_VALUE_CHARS = 8192


def _serialized_len(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    try:
        return len(json.dumps(value, separators=(",", ":")))
    except (TypeError, ValueError):
        return len(str(value))


def compact_params(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """``(kept, omitted)``: ``params`` without its embedded payload blobs.

    A ``_``-prefixed key holding structured data or more than
    ``_PRIVATE_BLOB_CHARS`` characters, and any value above
    ``_PUBLIC_VALUE_CHARS``, moves to ``omitted`` as ``{key: size}``. The
    history and tracking listings use this so a row stays a few hundred
    bytes instead of ~200 KB of calibration JSON.
    """
    kept: dict[str, Any] = {}
    omitted: dict[str, int] = {}
    for key, value in params.items():
        size = _serialized_len(value)
        private_blob = str(key).startswith("_") and (
            isinstance(value, dict | list) or size > _PRIVATE_BLOB_CHARS)
        if private_blob or size > _PUBLIC_VALUE_CHARS:
            omitted[key] = size
        else:
            kept[key] = value
    return kept, omitted


#: Fields of a submitted form that say how the job runs or was sent, not what it computes.
_NOT_TASK_PARAMS = frozenset({
    "partition", "n_cpus", "n_gpus", "memory", "time_limit", "confirm", "label", "preset"})


def task_params_json(params: dict[str, Any]) -> str:
    """The task parameters of a submission as the log stores them.

    Earlier runs are found by comparing this text, so the keys are sorted."""
    return json.dumps({key: value for key, value in params.items() if key not in _NOT_TASK_PARAMS},
                      ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    """A job-log / DB row with ``params`` (parsed, compacted) and
    ``params_omitted`` (``{key: size}``) in place of the raw ``params_json``.
    The input row is not modified; malformed ``params_json`` reads as ``{}``."""
    out = dict(row)
    raw = row.get("params_json")
    try:
        parsed = json.loads(raw) if raw else {}
    except (TypeError, json.JSONDecodeError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    kept, omitted = compact_params(parsed)
    out["params"] = kept
    out["params_omitted"] = omitted
    # ``params`` carries the same data — the raw column is dropped so the
    # history payload does not ship every row's params twice.
    out.pop("params_json", None)
    return out
