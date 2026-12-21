"""End-to-end behaviour of the sacct → JobLog post-mortem path.

Covers:

  * ``reconcile_with_squeue`` triggers sacct + JobLog.record_post_mortem
    on freshly-terminated jobs, and only on those.
  * ``sync_pending_on_connect`` recovers post-mortems for jobs that
    finished while the server was offline.
"""

from __future__ import annotations

import pytest

from euclid_polish_lab.observability.job_log import JobLog, JobRecord
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster import accounting, reconcile

_SACCT_DONE = (
    "12345|COMPLETED|0:0|2026-05-26T14:33:21|2026-05-26T14:35:44|"
    "143|572|09:32||8000Mc|4|cpu=4,mem=8000M|4|cpu=4,gres/gpu=1,mem=8000M|2:00:00\n"
    "12345.batch|COMPLETED|0:0|2026-05-26T14:33:21|2026-05-26T14:35:44|"
    "143|572|09:32|2048M||||||cpu=4,gres/gpu=1,mem=8000M|"
)

# A cancelled/timeout job: squeue never reports it (already gone), so its
# real terminal state only shows up via sacct, often minutes later.
# TotalCPU 09:32 = 572 s = elapsed × 4 cores → 100% utilisation.
_SACCT_CANCELLED = (
    "12345|CANCELLED by 1000|0:15|2026-05-26T14:33:21|2026-05-26T14:35:44|"
    "143|572|09:32||8000Mc|4|cpu=4,mem=8000M|4|cpu=4,gres/gpu=1,mem=8000M|2:00:00\n"
    "12345.batch|CANCELLED|0:15|2026-05-26T14:33:21|2026-05-26T14:35:44|"
    "143|572|09:32|2048M||||||cpu=4,gres/gpu=1,mem=8000M|"
)

# sacct still reports the job alive (a live verdict must resolve nothing).
_SACCT_RUNNING = _SACCT_DONE.replace("COMPLETED", "RUNNING")


class _SSHStub:
    """SSH stand-in with scripted ``run`` responses keyed by command prefix."""

    def __init__(self, responses=None, *, connected=True):
        self.connected  = connected
        self.responses  = dict(responses or {})
        self.calls: list[str] = []

    def is_connected(self) -> bool:
        return self.connected

    def run(self, cmd: str, *, timeout: float = 10) -> tuple[int, str, str]:
        self.calls.append(cmd)
        for prefix, resp in self.responses.items():
            if cmd.startswith(prefix):
                return resp
        return 1, "", f"unhandled stub command: {cmd}"


@pytest.fixture
def db(tmp_path):
    """Fresh JobDB so the test never touches ~/.euclid_polish."""
    return fasrc_jobs.JobDB(path=str(tmp_path / "jobs.db"))


@pytest.fixture
def job_log(tmp_path):
    """Fresh JobLog in its own tmp_path."""
    return JobLog(str(tmp_path / "log.csv"))


# ---------------------------------------------------------------------------
# reconcile_with_squeue: sacct hook on terminal transition
# ---------------------------------------------------------------------------

class TestReconcileSacctHook:

    def test_jobstats_is_merged_with_sacct(self, monkeypatch):
        monkeypatch.setattr(
            accounting, "fetch_jobstats_stats",
            lambda _ssh, _jobid: {
                "state": "COMPLETED",
                "jobstats_cpu_util": 12.5,
                "jobstats_gpu_memory_util": 44.0,
                "jobstats_gpu_memory_used_mb": 18000.0,
                "jobstats_gpu_memory_total_mb": 40960.0,
                "jobstats_collected_at": "2026-05-26T14:40:00Z",
            },
        )
        monkeypatch.setattr(
            accounting, "fetch_sacct_stats",
            lambda _ssh, _jobid: {
                "exit_code": "0:0",
                "max_rss_mb": 2048.0,
            },
        )

        stats = accounting.fetch_accounting_stats(object(), "12345")

        assert stats["accounting_source"] == "jobstats+sacct"
        assert stats["exit_code"] == "0:0"
        assert stats["jobstats_cpu_util"] == 12.5
        assert stats["jobstats_gpu_memory_util"] == 44.0
        assert stats["accounting_collected_at"] == "2026-05-26T14:40:00Z"

    def test_sacct_is_fallback_when_jobstats_unavailable(self, monkeypatch):
        monkeypatch.setattr(accounting, "fetch_jobstats_stats", lambda *_a: None)
        monkeypatch.setattr(
            accounting, "fetch_sacct_stats",
            lambda _ssh, _jobid: {"state": "COMPLETED", "max_rss_mb": 512.0},
        )

        stats = accounting.fetch_accounting_stats(object(), "12345")

        assert stats["accounting_source"] == "sacct"
        assert stats["state"] == "COMPLETED"
        assert stats["max_rss_mb"] == 512.0

    def test_terminated_job_gets_sacct_post_mortem(self, db, job_log):
        """A DB row that was RUNNING but is now absent from squeue → DONE.
        With ssh provided, sacct is queried and the CSV row gets the
        full post-mortem fields."""
        db.insert("12345", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("12345", state="RUNNING",
                        started_at=1_700_000_000.0)
        job_log.record_submission(JobRecord(jobid="12345"))

        ssh = _SSHStub({"sacct ": (0, _SACCT_DONE, "")})
        changes = reconcile.reconcile_with_squeue(
            squeue_rows=[], db=db, job_log=job_log, ssh=ssh,
        )

        assert changes == {"12345": "DONE"}
        # sacct was invoked exactly once.
        assert sum(1 for c in ssh.calls if c.startswith("sacct ")) == 1
        # And the CSV row is now populated.
        r = job_log.get("12345")
        assert r["state"] == "COMPLETED"
        assert r["exit_code"] == "0:0"
        assert r["max_rss_mb"] == "2048.0"
        assert r["alloc_gpus"] == "1"

    def test_retries_post_mortem_for_unfilled_terminal_row(self, db, job_log):
        """sacct accounting lags a job's end (esp. CANCELLED/TIMEOUT), so the
        first fetch at finalisation can return nothing, leaving the CSV row
        on 'pending'. A later reconcile must retry for any DB-terminal job
        whose CSV state is still blank — otherwise the per-step history
        panel never reflects the cancellation."""
        # Already terminal in the DB (e.g. a prior pass marked it DONE), but
        # the CSV row was never filled (sacct was empty back then).
        db.insert("12345", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("12345", state="DONE", ended_at=1_700_000_100.0)
        job_log.record_submission(JobRecord(jobid="12345"))
        assert (job_log.get("12345").get("state") or "") == ""

        ssh = _SSHStub({"sacct ": (0, _SACCT_CANCELLED, "")})
        reconcile.reconcile_with_squeue(
            squeue_rows=[], db=db, job_log=job_log, ssh=ssh,
        )

        # The retry fetched sacct and filled the CSV with the real terminal
        # state + utilisation actuals.
        assert sum(1 for c in ssh.calls if c.startswith("sacct ")) == 1
        r = job_log.get("12345")
        assert r["state"] == "CANCELLED"
        assert r["max_rss_mb"] == "2048.0"
        assert float(r["cpu_efficiency"]) == pytest.approx(1.0)

    def test_filled_terminal_row_is_not_refetched(self, db, job_log):
        """Once the CSV row has a recorded state, reconcile must NOT keep
        hammering sacct for it every pass."""
        db.insert("12345", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("12345", state="DONE", ended_at=1_700_000_100.0)
        job_log.record_submission(JobRecord(jobid="12345"))
        job_log.record_post_mortem("12345", {"state": "CANCELLED"})

        ssh = _SSHStub({"sacct ": (0, _SACCT_CANCELLED, "")})
        reconcile.reconcile_with_squeue(
            squeue_rows=[], db=db, job_log=job_log, ssh=ssh,
        )
        assert sum(1 for c in ssh.calls if c.startswith("sacct ")) == 0

    def test_refresh_all_repulls_terminal_rows_only(self, db, job_log):
        """One-shot backfill: re-pull sacct for finalised rows (overwriting
        a stale stat like the old always-1.0 cpu_efficiency) and skip rows
        that haven't finished yet."""
        job_log.record_submission(JobRecord(jobid="12345"))
        job_log.record_post_mortem(
            "12345", {"state": "COMPLETED", "cpu_efficiency": 9.99})
        # Still-pending row (blank state) → must be skipped.
        job_log.record_submission(JobRecord(jobid="55555"))

        ssh = _SSHStub({"sacct ": (0, _SACCT_DONE, "")})
        result = accounting.refresh_all_post_mortems(ssh, job_log=job_log)

        assert result["ok"] is True
        assert result["total"] == 1 and result["updated"] == 1
        # Stale efficiency overwritten by the re-pulled correct value.
        assert float(job_log.get("12345")["cpu_efficiency"]) == pytest.approx(1.0)
        # The pending row was never queried.
        assert all("55555" not in c for c in ssh.calls)

    def test_refresh_all_not_connected(self, job_log):
        result = accounting.refresh_all_post_mortems(None, job_log=job_log)
        assert result["ok"] is False and result["updated"] == 0

    def test_no_ssh_means_no_sacct_call(self, db, job_log):
        """Reconcile without an ssh handle (e.g. server can't reach
        FASRC right now) must still update DB state but skip sacct."""
        db.insert("99", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("99", state="RUNNING",
                        started_at=1_700_000_000.0)
        job_log.record_submission(JobRecord(jobid="99"))

        changes = reconcile.reconcile_with_squeue(
            squeue_rows=[], db=db, job_log=job_log, ssh=None,
        )

        assert changes == {"99": "DONE"}
        # CSV row's post-mortem stays empty.
        assert job_log.get("99")["state"] == ""

    def test_already_terminal_jobs_are_skipped(self, db, job_log):
        """Don't re-query sacct for jobs that were already terminated in
        a previous reconcile pass."""
        db.insert("7", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("7", state="DONE",
                        ended_at=1_700_000_000.0,
                        started_at=1_700_000_000.0)
        ssh = _SSHStub()  # any sacct call would 1/unhandled and fail

        changes = reconcile.reconcile_with_squeue(
            squeue_rows=[], db=db, job_log=job_log, ssh=ssh,
        )
        assert changes == {}
        assert sum(1 for c in ssh.calls if c.startswith("sacct ")) == 0

    def test_jobs_still_in_squeue_dont_get_post_mortem(self, db, job_log):
        """Sacct is only fetched on the *transition* to terminal — a
        RUNNING-to-RUNNING tick must not query sacct."""
        db.insert("42", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("42", state="RUNNING",
                        started_at=1_700_000_000.0)
        ssh = _SSHStub()

        reconcile.reconcile_with_squeue(
            squeue_rows=[{"jobid": "42", "state": "RUNNING", "time": "10:00"}],
            db=db, job_log=job_log, ssh=ssh,
        )
        assert sum(1 for c in ssh.calls if c.startswith("sacct ")) == 0


# ---------------------------------------------------------------------------
# sync_pending_on_connect
# ---------------------------------------------------------------------------

class TestSyncPendingOnConnect:

    def test_recovers_jobs_that_finished_offline(self, db, job_log):
        """A job that submitted, then finished while the server was off:
        DB still says PENDING/RUNNING; squeue no longer lists it; sacct
        knows what happened. The sync must catch that up."""
        db.insert("12345", label="offline finisher", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state("12345", state="RUNNING",
                        started_at=1_700_000_000.0)
        job_log.record_submission(JobRecord(jobid="12345"))

        ssh = _SSHStub({
            # squeue returns no rows for this user → job is gone.
            "squeue ": (0, "", ""),
            "sacct ": (0, _SACCT_DONE, ""),
        })
        changes = reconcile.sync_pending_on_connect(
            ssh, db=db, job_log=job_log,
        )

        assert changes == {"12345": "DONE"}
        assert db.get("12345")["state"] == "DONE"
        assert job_log.get("12345")["state"] == "COMPLETED"
        assert job_log.get("12345")["max_rss_mb"] == "2048.0"

    def test_no_op_when_ssh_disconnected(self, db, job_log):
        db.insert("1", label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        ssh = _SSHStub({}, connected=False)
        assert reconcile.sync_pending_on_connect(
            ssh, db=db, job_log=job_log,
        ) == {}
        # Nothing in the DB changed.
        assert db.get("1")["state"] == "PENDING"

    def test_no_op_when_ssh_is_none(self, db, job_log):
        assert reconcile.sync_pending_on_connect(
            None, db=db, job_log=job_log,
        ) == {}

    def test_squeue_failure_returns_empty(self, db, job_log):
        """A squeue rc≠0 must not crash startup."""
        ssh = _SSHStub({"squeue ": (1, "", "slurmctld unreachable")})
        assert reconcile.sync_pending_on_connect(
            ssh, db=db, job_log=job_log,
        ) == {}


# ---------------------------------------------------------------------------
# Resource-utilisation post-mortem (GPU/CPU folded from the events stream)
# ---------------------------------------------------------------------------

_RES_EVENTS = (
    '{"ts":1,"kind":"resource","value":{"gpu":40.0,"gpu_mem":30.0,"cpu":80.0}}\n'
    '{"ts":2,"kind":"resource","value":{"gpu":60.0,"gpu_mem":50.0,"cpu":90.0}}\n'
)


class TestResourcePostMortem:

    def test_fetch_resource_summary_folds_events(self):
        ssh = _SSHStub({"cat /remote/job.events": (0, _RES_EVENTS, "")})
        out = accounting.fetch_resource_summary(ssh, "/remote/job.events")
        assert out["gpu_util_mean"] == "50.0"   # (40+60)/2
        assert out["gpu_util_peak"] == "60.0"
        assert out["gpu_mem_peak"] == "50.0"
        assert out["cpu_util_mean"] == "85.0"   # (80+90)/2
        assert out["cpu_util_peak"] == "90.0"

    def test_summary_empty_without_samples(self):
        ssh = _SSHStub({"cat ": (0, '{"ts":1,"kind":"stage","value":"x"}\n', "")})
        assert accounting.fetch_resource_summary(ssh, "/x.events") == {}

    def test_summary_empty_when_disconnected(self):
        ssh = _SSHStub({}, connected=False)
        assert accounting.fetch_resource_summary(ssh, "/x.events") == {}

    def test_refresh_all_records_gpu_util(self, job_log):
        """refresh_all_post_mortems merges the resource summary into the CSV
        row alongside the sacct actuals."""
        job_log.record_submission(JobRecord(
            jobid="555", state="COMPLETED",
            events_path="/remote/job.events"))
        ssh = _SSHStub({
            "sacct ": (0, _SACCT_DONE, ""),
            "cat /remote/job.events": (0, _RES_EVENTS, ""),
        })
        res = accounting.refresh_all_post_mortems(ssh, job_log=job_log)
        assert res["updated"] == 1
        r = job_log.get("555")
        assert r["gpu_util_mean"] == "50.0"
        assert r["gpu_util_peak"] == "60.0"
        assert r["cpu_util_peak"] == "90.0"


# ---------------------------------------------------------------------------
# refresh_all_post_mortems(scope="unresolved"): reconcile UNKNOWN states
# ---------------------------------------------------------------------------

class TestReconcileUnresolved:

    def _submit(self, db, job_log, jobid, *, db_state, csv_state=""):
        db.insert(jobid, label="x", params={},
                  script_path="/s", log_path="/o", err_path="/e")
        db.update_state(jobid, state=db_state)
        job_log.record_submission(JobRecord(jobid=jobid))
        if csv_state:
            job_log.record_post_mortem(jobid, {"state": csv_state})

    def test_unresolved_scope_fixes_unknown_and_done_rows(self, db, job_log):
        self._submit(db, job_log, "12345", db_state="UNKNOWN")
        # Already authoritative → not a candidate of the unresolved scope.
        self._submit(db, job_log, "222", db_state="COMPLETED", csv_state="COMPLETED")
        # Still live → never queried.
        self._submit(db, job_log, "333", db_state="RUNNING")
        ssh = _SSHStub({"sacct ": (0, _SACCT_CANCELLED, "")})
        seen = []
        res = accounting.refresh_all_post_mortems(
            ssh, job_log=job_log, db=db, scope="unresolved",
            progress=lambda i, n, jid: seen.append((i, n, jid)))
        assert res["ok"] is True
        assert res["total"] == 1 and res["updated"] == 1
        assert res["resolved"] == {"12345": "CANCELLED"}
        # The CSV ledger AND the live DB row now carry sacct's verdict.
        assert job_log.get("12345")["state"] == "CANCELLED"
        assert db.get("12345")["state"] == "CANCELLED"
        assert seen == [(1, 1, "12345")]
        assert all("333" not in c and "222" not in c for c in ssh.calls)

    def test_stale_live_ledger_rows_are_requeried_in_both_scopes(self, db, job_log):
        # Ledger RUNNING (a snapshot taken while it ran), DB CANCELLED.
        self._submit(db, job_log, "12345", db_state="CANCELLED", csv_state="RUNNING")
        # Genuinely live → never queried.
        self._submit(db, job_log, "333", db_state="RUNNING", csv_state="RUNNING")
        ssh = _SSHStub({"sacct ": (0, _SACCT_CANCELLED, "")})
        res = accounting.refresh_all_post_mortems(
            ssh, job_log=job_log, db=db, scope="unresolved")
        assert res["total"] == 1 and res["resolved"] == {"12345": "CANCELLED"}
        assert job_log.get("12345")["state"] == "CANCELLED"
        assert db.get("12345")["state"] == "CANCELLED"        # authoritative, kept
        assert all("333" not in c for c in ssh.calls)

        job_log.record_post_mortem("12345", {"state": "RUNNING"})
        res = accounting.refresh_all_post_mortems(
            ssh, job_log=job_log, db=db, scope="all")
        assert res["total"] == 1 and res["resolved"] == {"12345": "CANCELLED"}

    def test_a_live_sacct_verdict_resolves_nothing(self, db, job_log):
        self._submit(db, job_log, "12345", db_state="DONE", csv_state="RUNNING")
        ssh = _SSHStub({"sacct ": (0, _SACCT_RUNNING, "")})
        res = accounting.refresh_all_post_mortems(
            ssh, job_log=job_log, db=db, scope="unresolved")
        assert res["resolved"] == {}
        assert db.get("12345")["state"] == "DONE"

    def test_unresolved_scope_leaves_row_when_sacct_is_silent(self, db, job_log):
        self._submit(db, job_log, "444", db_state="DONE")
        ssh = _SSHStub({"sacct ": (0, "", "")})
        res = accounting.refresh_all_post_mortems(
            ssh, job_log=job_log, db=db, scope="unresolved")
        assert res["updated"] == 0 and res["resolved"] == {}
        assert db.get("444")["state"] == "DONE"

    def test_authoritative_db_state_is_never_overwritten(self, db, job_log):
        # DB says FAILED (authoritative, from squeue) while the CSV row is blank.
        self._submit(db, job_log, "12345", db_state="FAILED")
        ssh = _SSHStub({"sacct ": (0, _SACCT_DONE, "")})
        accounting.refresh_all_post_mortems(
            ssh, job_log=job_log, db=db, scope="unresolved")
        assert db.get("12345")["state"] == "FAILED"
        assert job_log.get("12345")["state"] == "COMPLETED"

    def test_unknown_scope_is_rejected(self, db, job_log):
        with pytest.raises(ValueError):
            accounting.refresh_all_post_mortems(
                _SSHStub(), job_log=job_log, db=db, scope="bogus")

    def test_cancel_hook_stops_between_jobs(self, db, job_log):
        self._submit(db, job_log, "1", db_state="UNKNOWN")
        self._submit(db, job_log, "2", db_state="UNKNOWN")

        class Stop(BaseException):
            pass

        def progress(i, n, jid):
            if i == 2:
                raise Stop()

        ssh = _SSHStub({"sacct ": (0, "", "")})
        with pytest.raises(Stop):
            accounting.refresh_all_post_mortems(
                ssh, job_log=job_log, db=db, scope="unresolved", progress=progress)
        assert sum(1 for c in ssh.calls if c.startswith("sacct ")) == 1
