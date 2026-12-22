"""What Runs › History says about a run (summary, failure sentence, age of the log), the error tails kept for
runs that failed, and the import of runs submitted outside the console. All cluster text here is invented."""
from __future__ import annotations

import json

import pytest

from euclid_polish_lab.observability.job_log import JobRecord
from euclid_polish_lab.web import fasrc_config, fasrc_jobs, remote
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.cluster import accounting, error_tails, history_import, reconcile
from euclid_polish_lab.web.helpers import run_summary
from euclid_polish_lab.web.helpers.training_jobs import Summaries, training_jobs
from euclid_polish_lab.web.steps import training
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS

KNEES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def _spec(**changes):
    """A member_spec entry of a EuclidPOLISH model at the recipe of the Train page, with ``changes``."""
    return json.dumps([{"learn_output_knee": True, "asinh_knees": KNEES, "num_res_blocks": 16, "loss": "l2",
                        "icnr": False, "loss_floor": 1.0, "isotropy_penalty": 0.5, **changes}])


def _train_params(name="member_258", **patch):
    return {"mode": "add", "count": 1, "member_names": name, "steps": "200000", "loss": "l1", "icnr": "0",
            "forward_onthefly": "1", "member_spec": _spec(), **patch}


def _record(jobid, params=None, *, step="ensemble_train", state="", submitted="2026-09-01T00:00:00Z",
            err_path="/r/logs/x.err", **post):
    fasrc_jobs.JOBLOG.record_submission(JobRecord(
        jobid=jobid, step_id=step, label="Train models", submitted_at=submitted, req_memory="32G",
        req_time_limit="7:00:00", params_json=json.dumps(params or {}), err_path=err_path))
    if state or post:
        fasrc_jobs.JOBLOG.record_post_mortem(jobid, {"state": state, **post})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(fasrc_config, "CONFIG_PATH", str(tmp_path / "fasrc.json"))
    monkeypatch.setattr(fasrc_config, "CONFIG_DIR", str(tmp_path))
    fasrc_config.save(fasrc_config.FasrcConfig(ssh_user="t", repo_path="/r", data_dir="/r/data",
                                               ckpt_dir="/r/ckpt/wdsr"))
    monkeypatch.setattr(remote.STATE, "ssh", None)
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


# ── summaries ───────────────────────────────────────────────────────────────


def test_a_summary_names_the_model_the_steps_and_only_what_differs():
    _record("1", _train_params(member_spec=_spec(galaxy_blur_prob=0.3, icnr=True)))
    _record("2", {"mode": "continue", "members": "member_258", "continue_basis": "target",
                  "target_steps": "950000", "loss": "l1", "icnr": "0", "member_spec": ""},
            submitted="2026-09-02T00:00:00Z")
    by_id = {job["jobid"]: job["summary"] for job in training_jobs()}
    assert by_id["1"] == "EuclidPOLISH 258 · 200k steps · ICNR on, blur 0.3"
    # the loss and ICNR of the form do not reach a continued model: it keeps its own
    assert by_id["2"] == "EuclidPOLISH 258 · continued to 950k steps · ICNR on, blur 0.3"


def test_a_summary_of_several_models_says_in_what_they_differ_and_guesses_nothing():
    entries = json.loads(_spec())
    two = json.dumps([entries[0], {**entries[0], "galaxy_blur_prob": 0.3}])
    summarize = Summaries([])
    assert summarize({"step_id": "ensemble_train", "params": _train_params(
        "member_199,member_200", count=2, member_spec=two)}) == (
        "EuclidPOLISH 199, 200 · 200k steps · models differ in blur")
    assert summarize({"step_id": "ensemble_train", "params": {"n_members": "7", "steps": "50000"}}) == (
        "7 new models · 50k steps")
    assert summarize({"step_id": "ensemble_train", "label": "Train models",
                      "params": {"mode": "continue", "members": "member_9", "extra_steps": "500"}}) == (
        "Model 9 · +500 steps")


def test_a_summary_names_retired_settings_and_another_batch_size():
    summarize = Summaries([])
    row = {"step_id": "ensemble_train",
           "params": _train_params(batch_size="16", member_spec=_spec(knee_tilt=-0.25))}
    assert summarize(row) == "EuclidPOLISH 258 · 200k steps · batch 16 · knee tilt -0.25 (retired)"
    entries = json.loads(_spec())
    two = json.dumps([{**entries[0], "brightness_consistency": 0.3}, entries[0]])
    assert summarize({"step_id": "ensemble_train", "params": _train_params(
        "member_253,member_254", count=2, member_spec=two, batch_size="4")}) == (
        "EuclidPOLISH 253, 254 · 200k steps · models differ in brightness consistency")


# ── failures ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("state", "row", "sentence"), [
    ("OUT_OF_MEMORY", {"max_rss_mb": "32700", "alloc_memory_mb": "32768", "elapsed_seconds": "44820"},
     "Out of memory: used 32 of 32 GB after 12 h 27 m"),
    ("OUT_OF_MEMORY", {"max_rss_mb": "6000", "req_memory": "8G", "elapsed_seconds": "240"},
     "Out of memory: asked for 8 GB (peak recorded 6 GB) after 4 m"),
    ("OUT_OF_MEMORY", {}, "Out of memory"),
    ("TIMEOUT", {"req_time_limit": "7:00:00"}, "Hit the 7 h limit"),
    ("FAILED", {"exit_code": "2:0", "step_id": "ensemble_train"},
     "Exit 2: the training script stopped before training: its arguments or the training records were not "
     "usable"),
    # other steps document no meaning for the status, and Python exits 2 for a script it cannot open
    ("FAILED", {"exit_code": "2:0", "step_id": "eval_catalog"}, None),
    ("OUT_OF_MEMORY", {"max_rss_mb": "3", "req_memory": "500M"}, "Out of memory: asked for 500 MB"),
    ("OUT_OF_MEMORY", {"max_rss_mb": "512", "req_memory": "512M"}, "Out of memory: used 512 of 512 MB"),
    ("OUT_OF_MEMORY", {"max_rss_mb": "0.2", "req_memory": "800M"}, "Out of memory: asked for 800 MB"),
    ("OUT_OF_MEMORY", {"max_rss_mb": "600", "req_memory": "2G"},
     "Out of memory: asked for 2 GB (peak recorded 600 MB)"),
    ("FAILED", {"exit_code": "1:0"}, None),
    ("FAILED", {}, None),
    ("NODE_FAIL", {}, "The compute node failed"),
    ("CANCELLED", {"elapsed_seconds": "90"}, "Cancelled after 2 m"),
    ("CANCELLED", {}, "Cancelled"),
    ("COMPLETED", {"exit_code": "0:0"}, None),
    ("UNKNOWN", {}, None),
])
def test_failure_sentences(state, row, sentence):
    assert run_summary.failure_sentence(row, state) == sentence


# ── the history payload ─────────────────────────────────────────────────────


def test_history_says_how_old_the_log_is_and_describes_each_row(client):
    assert client.get("/api/fasrc/history").get_json()["log_updated_at"] is None
    _record("1", _train_params(), state="TIMEOUT", submitted="2026-10-28T15:00:00Z",
            ended_at="2026-10-29T04:20:00Z", accounting_collected_at="2026-12-01T00:00:00Z")
    _record("2", {}, submitted="2026-10-01T00:00:00Z")
    body = client.get("/api/fasrc/history").get_json()
    # when a run ended, not when the console asked about it
    assert body["log_updated_at"] == "2026-10-29T04:20:00+00:00"
    assert body["unknown_end"] == 1
    first, second = body["rows"]
    assert first["summary"].startswith("EuclidPOLISH 258 · 200k steps")
    assert (first["failure"], first["source"], first["saved_logs"]) == ("Hit the 7 h limit", "console", [])
    assert second["failure"] is None
    fasrc_jobs.mark_imported()
    assert client.get("/api/fasrc/history").get_json()["log_updated_at"] > "2026-10-30"


def test_an_empty_squeue_answer_leaves_an_old_log_old(client):
    _record("1", _train_params(), state="COMPLETED", submitted="2026-10-28T15:00:00Z")
    old = client.get("/api/fasrc/history").get_json()["log_updated_at"]
    ssh = _Cluster([])
    reconcile.refresh_from_squeue(ssh)
    reconcile.sync_pending_on_connect(ssh)
    assert client.get("/api/fasrc/history").get_json()["log_updated_at"] == old


def test_a_clone_of_an_old_run_takes_the_fixed_gpu_count(client):
    _record("1", _train_params())
    fasrc_jobs.JOBLOG.record_post_mortem("1", {"req_gpus": 3})
    (job,) = training_jobs()
    assert (job["req_gpus"], job["clone_gpus"]) == (3, 1)
    match = client.post("/api/fasrc/steps/ensemble_train/history", data=_train_params()).get_json()["match"]
    assert match is None or match["req_gpus"] == "1"


# ── error tails ─────────────────────────────────────────────────────────────


class _Cluster:
    """Answers each command by the first needle it holds."""

    def __init__(self, answers):
        self.answers = answers
        self.commands: list[str] = []

    def is_connected(self):
        return True

    def run(self, command, timeout=None):
        self.commands.append(command)
        for needle, answer in self.answers:
            if needle in command:
                return (0, answer, "")
        return (0, "", "")


def test_the_accounting_of_a_failed_job_keeps_the_end_of_its_error_log(client, monkeypatch):
    path = "/r/logs/pipeline/ensemble-train-20260901-000000.err"
    _record("7", _train_params(), err_path=path)
    monkeypatch.setattr(accounting, "fetch_accounting_stats", lambda *_a: {"state": "FAILED"})
    ssh = _Cluster([("tail -n 60", "one\nusage: bad flag\n")])
    assert client.get(f"/api/fasrc/runs/log?path={path}").status_code == 503
    accounting.collect(ssh, fasrc_jobs.JOBLOG, "7", None)

    body = client.get(f"/api/fasrc/runs/log?path={path}").get_json()
    assert (body["ok"], body["saved"], body["content"]) == (True, True, "one\nusage: bad flag\n")
    paged = client.get(f"/api/fasrc/runs/log?path={path}&page=0").get_json()
    assert (paged["total_lines"], paged["has_older"]) == (2, False)
    found = client.get(f"/api/fasrc/runs/log?path={path}&grep=USAGE").get_json()
    assert found["matches"] == [{"line": 2, "text": "usage: bad flag"}]
    assert client.get("/api/fasrc/history").get_json()["rows"][0]["saved_logs"] == [path]
    assert client.get("/api/fasrc/runs/log?path=/elsewhere/ensemble-train-20260901-000000.err").status_code == 503


def test_a_completed_job_has_no_log_read_and_an_array_keeps_one_tail_per_task(monkeypatch):
    _record("8", {"array_count": 2}, err_path="/r/logs/t-%A_%a.err")
    ssh = _Cluster([("tail -n 60", "boom\n")])
    monkeypatch.setattr(accounting, "fetch_accounting_stats", lambda *_a: {"state": "COMPLETED"})
    accounting.collect(ssh, fasrc_jobs.JOBLOG, "8", None)
    assert ssh.commands == []
    monkeypatch.setattr(accounting, "fetch_accounting_stats", lambda *_a: {"state": "OUT_OF_MEMORY"})
    accounting.collect(ssh, fasrc_jobs.JOBLOG, "8", None)
    row = fasrc_jobs.JOBLOG.get("8")
    assert error_tails.saved_paths(row) == ["/r/logs/t-8_0.err", "/r/logs/t-8_1.err"]


# ── the import ──────────────────────────────────────────────────────────────


def _line(jobid, state, name, *, exit_code="0:0", start="2026-11-20T10:00:00", end="2026-11-20T12:00:00",
          rss="", req_mem="32G", submit="2026-11-20T09:00:00", partition="gpu", elapsed="7200"):
    values = dict.fromkeys(history_import._FIELDS, "")
    values |= {"JobID": jobid, "State": state, "ExitCode": exit_code, "Start": start, "End": end,
               "ElapsedRaw": elapsed, "MaxRSS": rss, "ReqMem": req_mem, "ReqCPUS": "16",
               "ReqTRES": "cpu=16,gres/gpu=1,mem=32G", "Timelimit": "07:00:00", "Submit": submit,
               "Partition": partition, "JobName": name}
    return "|".join(values[field] for field in history_import._FIELDS)


TRAIN_NAME = "ensemble-train-20261120-090000"
SACCT = "\n".join([
    _line("500", "COMPLETED", TRAIN_NAME),
    _line("500.batch", "COMPLETED", "batch", rss="20000M"),
    _line("501", "OUT_OF_MEMORY", "synthetic-data-20261120-090000", exit_code="0:125",
          start="2026-11-21T10:00:00", end="2026-11-21T11:00:00", submit="2026-11-21T09:00:00"),
    _line("502", "COMPLETED", "interactive"),
    "garbage that is not a row",
    "",
])
ORIGIN = {"op": "add", "created_at": "2026-11-20T15:05:00+00:00", "target_steps": 1000000,
          "learned_output_knee": {"init_e": 0.1}, "asinh_knees": KNEES, "num_res_blocks": 16, "loss_norm": "l2",
          "icnr": True, "galaxy_blur_prob": 0.5, "knee_loss": "balanced", "blank_pixels": "dr1_light2"}
MEMBERS = (f"@@ /r/ckpt/ensemble/member_280\n{json.dumps(ORIGIN)}\n"
           "@@ /r/ckpt/ensemble/member_281\n{broken\n@@ /r/ckpt/ensemble/notes\n\n")


def _cluster():
    return _Cluster([("sacct", SACCT), ("date +%z", "-0500\n"), ("member_*", MEMBERS),
                     ("find ", f"1.0\t5\t/r/logs/pipeline/{TRAIN_NAME}.err\n")])


def test_import_adds_the_missing_runs_and_is_idempotent(client):
    cfg = fasrc_config.load()
    ssh = _cluster()
    result = history_import.import_history(ssh, cfg)
    assert (result["added"], result["updated"], result["other_jobs"]) == (2, 0, 1)
    assert result["members_without_a_job"] == ["member_281"]
    # read only
    assert not any(word in command for command in ssh.commands
                   for word in ("sbatch", "scancel", "rm ", "mkdir", "tail ", " > "))

    rows = {row["jobid"]: row for row in client.get("/api/fasrc/history").get_json()["rows"]}
    train, gen = rows["500"], rows["501"]
    assert train["source"] == "cluster"
    assert train["submitted_at"] == "2026-11-20T14:00:00Z"
    assert train["summary"] == "EuclidPOLISH 280 · 1M steps · output knee 0.1, ICNR on, blank pixels dr1_light2"
    assert (train["max_rss_mb"], train["req_memory"], train["req_gpus"]) == ("20000.0", "32G", "1")
    assert train["log_path"].endswith(f"{TRAIN_NAME}.out")
    assert (gen["step_id"], gen["state_display"], gen["log_path"]) == ("synthetic_generate", "OUT_OF_MEMORY", "")
    assert gen["failure"].startswith("Out of memory")

    again = history_import.import_history(_cluster(), cfg)
    assert (again["added"], again["updated"]) == (0, 2)
    assert len(fasrc_jobs.JOBLOG.list_all()) == 2
    # the folders on the cluster are taken names
    assert {"member_280", "member_281"} <= training.submitted_member_names()


def test_import_never_rewrites_a_row_of_the_console(client):
    _record("500", _train_params("member_258"), state="FAILED", submitted="2026-11-20T14:00:00Z")
    before = fasrc_jobs.JOBLOG.get("500")
    history_import.import_history(_cluster(), fasrc_config.load())
    assert fasrc_jobs.JOBLOG.get("500") == before


def test_a_model_made_while_two_training_jobs_ran_belongs_to_neither():
    runs, _others = history_import.parse_runs("\n".join(
        [_line("600", "COMPLETED", TRAIN_NAME), _line("601", "COMPLETED", TRAIN_NAME)]))
    assert history_import.assign_members(runs, {"member_280": ORIGIN}, history_import._zone("-0500")) == {}


def _unknown_import(client, *lines):
    """Import runs that no model folder explains."""
    ssh = _Cluster([("sacct", "\n".join(lines)), ("date +%z", "+0000\n")])
    return history_import.import_history(ssh, fasrc_config.load())


def test_an_import_of_unknown_settings_leaves_the_last_settings_and_the_advice(client):
    params = _train_params(batch_size="4", steps="200000")
    _record("1", params, state="COMPLETED", submitted="2026-10-01T00:00:00Z", elapsed_seconds="6000")
    step = STEPS.get("ensemble_train")

    def seen():
        history = fasrc_jobs.JOBLOG.history_for_step("ensemble_train")
        advice = client.get("/api/fasrc/resources/ensemble_train").get_json()["recommendation"]
        return step.last_task_params(history), advice

    before = seen()
    _unknown_import(client, _line("500", "COMPLETED", TRAIN_NAME, elapsed="90000"))
    assert seen() == before
    job = training_jobs()[0]
    assert (job["jobid"], job["mode"], job["member_names"]) == ("500", None, [])
    assert job["summary"] == "Training run, settings not recorded"
    rows = client.get("/api/fasrc/history").get_json()["rows"]
    assert [(r["jobid"], r["settings_recorded"]) for r in rows] == [("500", False), ("1", True)]
    assert rows[0]["summary"] == "Training run, settings not recorded"
    runs = client.get("/api/fasrc/resources/ensemble_train").get_json()["runs"]
    assert runs[0]["key_label"] == "settings not recorded"


def test_an_imported_run_never_fills_the_form(client):
    history_import.import_history(_cluster(), fasrc_config.load())
    history = fasrc_jobs.JOBLOG.history_for_step("ensemble_train")
    assert STEPS.get("ensemble_train").last_task_params(history) is None


def test_a_job_that_is_still_live_is_left_out_of_the_import(client):
    result = _unknown_import(client, _line("700", "RUNNING", TRAIN_NAME, end="Unknown"),
                             _line("701_0", "COMPLETED", TRAIN_NAME), _line("701_1", "PENDING", TRAIN_NAME))
    assert (result["added"], result["live"]) == (0, 2)
    reconcile.refresh_from_squeue(_Cluster([]))
    assert client.get("/api/fasrc/history").get_json()["rows"] == []


def test_the_import_route_needs_the_cluster_and_a_confirmation(client, monkeypatch):
    assert client.post("/api/fasrc/history/import", data={"confirm": "1"}).status_code == 503
    monkeypatch.setattr(remote.STATE, "ssh", _cluster())
    refused = client.post("/api/fasrc/history/import")
    assert refused.status_code == 400 and refused.get_json()["code"] == "confirm_required"
