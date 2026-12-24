"""The registered models read from disk (``eval/stored_models``): the table rows, one model in
full, the training curves and the fingerprint of the test records. Local files only."""
from __future__ import annotations

import os

import pytest

from euclid_polish.config import Config
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.training.validation import FULL_LOSS_COLUMNS
from euclid_polish_lab import ensemble_registry as er
from euclid_polish_lab.eval.stored_models import locations, score_store, training_curves
from euclid_polish_lab.web.helpers import model_table
from tests._model_fixtures import write_member


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(training_curves, "infer_checkpoint_num_res_blocks", lambda d: 32)
    monkeypatch.setattr(model_table, "infer_checkpoint_num_res_blocks", lambda d: 32)
    return locations.ensemble_dir()


def test_training_curves_keep_the_loss_series_and_add_bands_gnorm_step_time(base):
    write_member(base, 1, origin={"asinh_knees": [0.1, 10.0], "output_knee": 10.0})
    (m,) = training_curves.local_training_curves()
    assert m["loss_norm"] == "l2"
    assert m["loss_series"] == [[1000, 0.1], [2000, 0.1]]
    assert m["psnr"] == [[1000, 41.0], [2000, 42.0]]
    assert set(m["band_psnr"]) == {"VIS", "Y_E", "J_E", "H_E"}
    assert m["band_psnr"]["Y_E"][0] == [1000, 41.0]
    assert m["gnorm"][0] == [1000, 3.0] and m["gnorm_max"][0] == [1000, 9.0]
    # duration 110 s for the first 1000 steps, 120 s for the next 1000
    assert m["step_time"] == [[1000, 110.0], [2000, 120.0]]
    assert m["asinh_knees"] == [0.1, 10.0] and m["output_knee"] == 10.0
    assert m["target_steps"] == 2000 and m["label"] == "01·psnr"


def test_training_curves_hold_the_full_loss_and_its_parts_if_the_run_selects_by_it(base):
    write_member(base, 1)
    folder = write_member(base, 2)
    log = os.path.join(folder, "training_log.csv")
    with open(log, encoding="utf-8") as handle:
        header, *rows = handle.read().splitlines()
    with open(log, "w", encoding="utf-8") as handle:
        handle.write("\n".join([",".join([header, *FULL_LOSS_COLUMNS]), *(row + ",0.5,0.3,,0.2," for row in rows)]))
    old, new = training_curves.local_training_curves()
    assert old["full_loss"] == [] and not any(old["full_loss_parts"].values())
    assert new["full_loss"] == [[1000, 0.5], [2000, 0.5]]
    assert new["full_loss_parts"] == {"accuracy": [[1000, 0.3], [2000, 0.3]], "nonneg": [],
                                      "isotropy": [[1000, 0.2], [2000, 0.2]], "equivariance": [],
                                      "real_grid": []}


def test_training_curves_skip_archived_members(base):
    write_member(base, 1)
    write_member(base, 2)
    er.load_registry(base)
    er.archive_member_entry(base, "member_02", zip_path="models/z.zip", commit=None)
    assert [m["name"] for m in training_curves.local_training_curves()] == ["member_01"]


@pytest.mark.parametrize("step, job, status", [
    (2000, None, "complete"),
    (1500, None, "timeout"),
    (1500, {"state": "RUNNING", "mode": "add"}, "running"),
    (None, None, "unknown"),
    (2500, {"state": "COMPLETED", "mode": "continue", "continue_basis": "target",
            "target_steps": 3000}, "timeout"),
])
def test_training_progress(step, job, status):
    p = model_table.training_progress(step, {"target_steps": 2000}, job)
    assert p["status"] == status
    assert p["timeout"] is (status == "timeout")


def test_training_curves_default_to_the_l1_loss(base):
    """A member written before ``loss_norm`` was recorded was trained with L1."""
    folder = write_member(base, 1)
    os.remove(os.path.join(folder, "origin.json"))
    (curves,) = training_curves.local_training_curves()
    assert curves["loss_norm"] == "l1" and curves["target_steps"] is None


def _job(jobid, names, **values):
    return {"jobid": jobid, "member_names": names, "state": "COMPLETED", "submitted_at": None,
            "ended_at": None, "elapsed_seconds": None, "req_time_limit": None, "gpu_util_mean": None,
            "mode": "add", **values}


def test_the_rows_join_the_files_with_the_newest_job(base):
    write_member(base, 1)
    write_member(base, 2, steps=(1000,))
    write_member(base, 3, origin={"starless": True})
    jobs = [_job("42", ["member_02"], state="RUNNING", mode="continue"),
            _job("41", ["member_01", "member_02"])]
    payload = model_table.members_payload(jobs)
    assert set(payload) == {"regime", "members", "other_regime_members", "universal", "archived"}
    assert [r["name"] for r in payload["members"]] == ["member_01", "member_02"]
    assert payload["other_regime_members"] == 1
    one, two = payload["members"]
    assert one["status"] == "complete" and one["job"]["jobid"] == "41"
    assert two["status"] == "running" and two["job"]["jobid"] == "42"
    assert one["seed"] == 1001 and one["loss"] == "l2" and one["step"] == 2000
    short = model_table.members_payload()["members"][1]
    assert short["job"] is None and short["status"] == "timeout" and short["timeout"]


def test_a_member_without_a_log_or_an_origin_has_no_step(base):
    folder = write_member(base, 1)
    for name in ("training_log.csv", "origin.json"):
        os.remove(os.path.join(folder, name))
    (row,) = model_table.members_payload()["members"]
    assert row["step"] is None and row["origin"] is None and row["status"] == "unknown"


def test_member_detail_active_archived_unknown(base):
    write_member(base, 1, origin={"op": "fork", "forked_from": "member_09·psnr"})
    write_member(base, 2)
    er.load_registry(base)
    er.archive_member_entry(base, "member_02", zip_path="models/z.zip", commit="abc")
    active = model_table.member_detail("1")
    assert active["active"] and active["row"]["name"] == "member_01"
    assert active["row"]["forked_from"] == "member_09·psnr"
    assert active["curves"]["psnr"][-1] == [2000, 42.0] and active["knee"] is None
    archived = model_table.member_detail("member_02")
    assert archived["active"] is False and archived["archived"]["commit"] == "abc"
    assert archived["row"] is None
    assert model_table.member_detail("member_77") is None


def test_the_records_fingerprint_follows_the_files(tmp_path):
    records = str(tmp_path)
    assert score_store.test_records_fingerprint(records) is None
    for kind in ("dirty", "hr"):
        with open(tfrecord_path(records, f"{kind}_test"), "wb") as f:
            f.write(b"x" * 10)
    before = score_store.test_records_fingerprint(records)
    assert before and score_store.test_records_fingerprint(records) == before
    with open(tfrecord_path(records, "hr_test"), "wb") as f:
        f.write(b"y" * 20)
    assert score_store.test_records_fingerprint(records) != before


def _checkpoint(folder, name, weights):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "checkpoint"), "w") as f:
        f.write(f'model_checkpoint_path: "{name}"\n')
    for suffix, payload in ((".index", b"idx"), (".data-00000-of-00001", weights)):
        with open(os.path.join(folder, name + suffix), "wb") as f:
            f.write(payload)


def test_the_fingerprint_names_the_served_checkpoint(tmp_path):
    folder = str(tmp_path / "member_00")
    assert er.member_fingerprint(folder) is None
    _checkpoint(folder, "ckpt-5", b"v1")
    first = er.member_fingerprint(folder)
    assert first is not None and first.startswith("ckpt-5:")
    _checkpoint(folder, "ckpt-5", b"v2-longer")                      # other weights, same name
    assert er.member_fingerprint(folder) != first
    _checkpoint(folder, "ckpt-9", b"v1")                             # trained further
    assert str(er.member_fingerprint(folder)).startswith("ckpt-9:")
