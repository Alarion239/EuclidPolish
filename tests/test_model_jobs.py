"""The console's jobs on trained models: the training jobs of the job log, the preview of a
training command, archive and restore. Local files only; no TensorFlow."""
from __future__ import annotations

import json
import os
import zipfile

import pytest

from euclid_polish.config import Config
from euclid_polish_lab import ensemble_registry as er
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.observability.job_log import JobLog, JobRecord
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.helpers import model_archive, model_table, training_jobs
from tests._model_fixtures import write_member


class _Cap:
    def tick(self, *_a, **_k):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(fasrc_jobs, "JOBLOG", JobLog(str(tmp_path / "joblog.csv")))
    return tmp_path


def _record_job(jobid, names, *, state="COMPLETED", mode="add", **params):
    fasrc_jobs.JOBLOG.record_submission(JobRecord(
        jobid=jobid, step_id="ensemble_train", label="Train", submitted_at=f"2026-09-2{jobid[-1]}T00:00:00Z",
        state=state, params_json=json.dumps({"mode": mode, "member_names": ",".join(names), **params})))


def test_training_jobs_map_members_to_their_newest_job(env):
    _record_job("41", ["member_01", "member_02"], steps="2000")
    _record_job("42", ["member_02"], state="RUNNING", mode="continue")
    jobs = training_jobs.training_jobs()
    assert [j["jobid"] for j in jobs] == ["42", "41"]
    by = model_table.jobs_by_member(jobs)
    assert by["member_01"]["jobid"] == "41" and by["member_02"]["jobid"] == "42"


def test_a_job_names_the_settings_that_are_gone(env):
    def entry(**settings):
        return json.dumps([settings])

    _record_job("41", ["member_01"], noise_aug="0", bootstrap="0", starless="0", knee_loss="plain", loss="l1")
    _record_job("42", ["member_02"], starless="1", member_spec=entry(loss="l3", bootstrap=0.7))
    _record_job("43", ["member_03"], member_spec=entry(asinh_knees=[0.1, 10], output_knee=10, knee_loss="plain"))
    _record_job("44", ["member_04"],
                member_spec=entry(asinh_knees=[0.1, 10], learn_output_knee=True, knee_loss="balanced"))
    _record_job("45", ["member_05"], member_spec="[{broken")
    assert {job["jobid"]: job["retired"] for job in training_jobs.training_jobs()} == {
        "41": [], "42": ["loss=l3", "bootstrap=0.7", "starless=1"],
        "43": ["learn_output_knee=0", "knee_loss=plain"], "44": [], "45": []}


def test_restore_member_from_its_tracking_zip(env):
    base = locations.ensemble_dir()
    write_member(base, 1)
    src = write_member(base, 2)
    er.load_registry(base)
    models = env / "tracking" / "current" / "models"
    models.mkdir(parents=True)
    (env / "tracking" / "current" / "metadata.json").write_text("{}")
    with zipfile.ZipFile(models / "ensemble-member-02.zip", "w") as zf:
        for fn in os.listdir(src):
            zf.write(os.path.join(src, fn), fn)
    er.archive_member_entry(base, "member_02", zip_path="models/ensemble-member-02.zip", commit=None)
    for fn in os.listdir(src):
        os.remove(os.path.join(src, fn))
    os.rmdir(src)

    out = model_archive.job_restore_member(_Cap(), name="02")
    assert out["member"] == "member_02" and out["regime"] == "starfull"
    assert er.load_registry(base)["active"] == ["member_01", "member_02"]
    assert os.path.isfile(os.path.join(base, "member_02", "checkpoint"))
    with pytest.raises(RuntimeError, match="not archived"):
        model_archive.job_restore_member(_Cap(), name="member_02")


def test_restore_refuses_a_zip_slip(env):
    base = locations.ensemble_dir()
    write_member(base, 1)
    write_member(base, 2)
    er.load_registry(base)
    models = env / "tracking" / "current" / "models"
    models.mkdir(parents=True)
    with zipfile.ZipFile(models / "evil.zip", "w") as zf:
        zf.writestr("../../escape.txt", "x")
        zf.writestr("checkpoint", "x")
    er.archive_member_entry(base, "member_02", zip_path="models/evil.zip", commit=None)
    for fn in os.listdir(os.path.join(base, "member_02")):
        os.remove(os.path.join(base, "member_02", fn))
    os.rmdir(os.path.join(base, "member_02"))
    with pytest.raises(RuntimeError, match="unsafe"):
        model_archive.job_restore_member(_Cap(), name="member_02")
    assert not (env / "escape.txt").exists()
    assert "member_02" not in er.load_registry(base)["active"]


def test_train_preview_names_and_command(env):
    base = locations.ensemble_dir()
    write_member(base, 5)
    er.load_registry(base)
    er.archive_member_entry(base, "member_05", zip_path="models/z.zip", commit=None)
    out = training_jobs.train_command_preview({
        "mode": "add", "count": "2", "steps": "70000",
        "member_spec": json.dumps([{"loss": "l2", "asinh_knees": [0.1, 10], "learn_output_knee": True},
                                   {"loss": "l1"}])})
    assert out["member_names"] == ["member_06", "member_07"]     # tombstone 05 never reused
    assert out["array"] == {"tasks": 2, "max_parallel": 2}
    assert out["command"][:3] == ["python", "scripts/train_ensemble.py", "--mode"]
    assert "--member-names" in out["command"] and "member_06,member_07" in out["command"]
    assert "--base-seed" not in out["command"] and out["base_seed"] is None


def test_train_preview_refuses_what_the_submit_refuses(env):
    with pytest.raises(ValueError):
        training_jobs.train_command_preview({"mode": "continue", "members": ""})
    with pytest.raises(ValueError):
        training_jobs.train_command_preview({"mode": "add", "count": "1", "member_spec": "{not json"})
