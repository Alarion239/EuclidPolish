"""train_members: spec-driven sequential training."""
from __future__ import annotations

import json
import os
import sys

import pytest
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.training.origin import write_origin
from euclid_polish.training.settings import NetworkSettings
from euclid_polish_lab import ensemble as ens_mod
from euclid_polish_lab.ensemble import MemberTrainSpec, TrainingDiverged, train_members
from euclid_polish_lab.training.members import continued_from
from scripts import train_ensemble


class _FakeModel:
    calls: list = []

    def __init__(self, checkpoint_dir, *, scale=2, num_res_blocks=32,
                 seed=None, init_weights_from=None, icnr=False):
        self.checkpoint_dir = checkpoint_dir
        self.network_settings = NetworkSettings(num_res_blocks=num_res_blocks, icnr=icnr)
        self.kwargs = {"seed": seed, "init_weights_from": init_weights_from,
                       "icnr": icnr}

    def train(self, lr, hr, steps=0, batch_size=16, resume_track="latest", origin=None,
              **kw):
        if origin is not None:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            write_origin(self.checkpoint_dir, origin)
        call = {"dir": self.checkpoint_dir, "steps": steps,
                "resume_track": resume_track, **self.kwargs}
        _FakeModel.calls.append(call)


@pytest.fixture(autouse=True)
def _patch_model(monkeypatch):
    _FakeModel.calls = []
    monkeypatch.setattr(ens_mod, "Model", _FakeModel)


def test_train_members_runs_specs_in_order(tmp_path):
    base = str(tmp_path / "ensemble")
    specs = [
        MemberTrainSpec(name="member_09", seed=7, target_steps=1000,
                        op="add", run_steps=1000),
        MemberTrainSpec(name="member_03", seed=3, target_steps=1500,
                        op="continue", run_steps=500),
        MemberTrainSpec(name="member_10", seed=8, target_steps=1000,
                        op="fork", run_steps=1000,
                        init_from=os.path.join(base, "member_03"),
                        forked_from="member_03·psnr"),
    ]
    train_members(base, "lr.tfrecord", "hr.tfrecord", specs)
    assert [os.path.basename(c["dir"]) for c in _FakeModel.calls] == \
        ["member_09", "member_03", "member_10"]
    assert _FakeModel.calls[0] == {
        "dir": os.path.join(base, "member_09"), "steps": 1000,
        "seed": 7, "init_weights_from": None, "resume_track": "latest",
        "icnr": False}
    assert _FakeModel.calls[2]["init_weights_from"] == \
        os.path.join(base, "member_03")
    # member_03 has no last/, so it goes on from its best checkpoint; add/fork
    # go on from the newest one after a crash.
    assert [c["resume_track"] for c in _FakeModel.calls] == \
        ["latest", "psnr", "latest"]


@pytest.mark.parametrize("best, last, track, step", [
    (3, 7, "latest", 7),       # goes on from the last validation
    (3, None, "psnr", 3),      # a folder of an older version
    (7, 3, "latest", 3),       # killed between the two saves: the guards are in last/
])
def test_a_continued_member_goes_on_from_its_last_validation(tmp_path, best, last, track, step):
    folder = tmp_path / "member_03"
    for place, at in ((folder, best), (folder / "last", last)):
        if at is not None:
            tf.train.CheckpointManager(tf.train.Checkpoint(step=tf.Variable(at)), str(place), 1).save()
    spec = MemberTrainSpec(name="member_03", seed=3, target_steps=20, op="continue", run_steps=10)
    train_members(str(tmp_path), "lr", "hr", [spec])
    assert _FakeModel.calls[0]["resume_track"] == track
    assert continued_from(str(folder)) == step


def test_train_members_spec_depth_overrides_run_default(tmp_path):
    base = str(tmp_path / "ensemble")
    calls = []

    class _DepthModel(_FakeModel):
        def __init__(self, checkpoint_dir, *, num_res_blocks=32, **kw):
            super().__init__(checkpoint_dir, num_res_blocks=num_res_blocks, **kw)
            calls.append(num_res_blocks)

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(ens_mod, "Model", _DepthModel)
    try:
        specs = [
            MemberTrainSpec(name="member_11", seed=1, target_steps=10,
                            op="add", run_steps=10, num_res_blocks=64),
            MemberTrainSpec(name="member_12", seed=2, target_steps=10,
                            op="add", run_steps=10),           # run default
        ]
        train_members(base, "lr", "hr", specs, num_res_blocks=32)
    finally:
        mp.undo()
    assert calls == [64, 32]


def test_train_members_writes_origin_for_created_members(tmp_path):
    base = str(tmp_path / "ensemble")
    specs = [MemberTrainSpec(name="member_09", seed=7, target_steps=100,
                             op="fork", run_steps=100, init_from="x",
                             forked_from="member_03·loss",
                             crops_per_field=1, hr_crop_size=510,
                             forward_onthefly=True)]
    train_members(
        base, "lr", "hr", specs, batch_size=2)
    with open(os.path.join(base, "member_09", "origin.json")) as f:
        o = json.load(f)
    assert o["op"] == "fork" and o["forked_from"] == "member_03·loss"
    assert o["seed"] == 7 and o["target_steps"] == 100
    assert o["batch_size"] == 2
    assert o["crops_per_field"] == 1 and o["hr_crop_size"] == 510
    assert o["noise_model"] == Config.NOISE_MODEL
    assert "created_at" in o
    assert "num_res_blocks" in o
    # continue never writes/overwrites origin
    specs2 = [MemberTrainSpec(name="member_09", seed=7, target_steps=200,
                              op="continue", run_steps=100)]
    train_members(base, "lr", "hr", specs2)
    with open(os.path.join(base, "member_09", "origin.json")) as f:
        assert json.load(f)["op"] == "fork"        # untouched


def test_noise_model_provenance_is_scoped_to_onthefly_members(tmp_path):
    base = str(tmp_path / "ensemble")
    specs = [
        MemberTrainSpec(
            name="member_09", seed=9, target_steps=10,
            op="add", run_steps=10, forward_onthefly=False,
        ),
        MemberTrainSpec(
            name="member_10", seed=10, target_steps=10,
            op="add", run_steps=10, forward_onthefly=True,
        ),
    ]

    train_members(base, "lr", "hr", specs)

    with open(os.path.join(base, "member_09", "origin.json")) as handle:
        record_origin = json.load(handle)
    with open(os.path.join(base, "member_10", "origin.json")) as handle:
        live_origin = json.load(handle)
    assert "noise_model" not in record_origin
    assert live_origin["noise_model"] == Config.NOISE_MODEL

def test_train_members_empty_specs_raises(tmp_path):
    with pytest.raises(ValueError, match="no member specs"):
        train_members(str(tmp_path / "e"), "lr", "hr", [])


# -- members that diverge -- #

class _DivergingModel(_FakeModel):
    """Stops at step 40 in the folders named in ``bad``, as the trainer does when it gives up."""

    bad: tuple[str, ...] = ()
    empty: tuple[str, ...] = ()

    def train(self, lr, hr, steps=0, **kw):
        super().train(lr, hr, steps=steps, **kw)
        name = os.path.basename(self.checkpoint_dir)
        if name in self.bad:
            return 40
        return steps if name in self.empty else None


def test_the_other_members_train_when_one_diverges(tmp_path, monkeypatch):
    monkeypatch.setattr(ens_mod, "Model", _DivergingModel)
    monkeypatch.setattr(_DivergingModel, "bad", ("member_02",))
    specs = [MemberTrainSpec(name=f"member_0{i}", seed=i, target_steps=100) for i in (1, 2, 3)]
    finished, gave_up = [], []
    with pytest.raises(TrainingDiverged, match="member_02 stopped at step 40 of 100") as error:
        train_members(str(tmp_path), "lr", "hr", specs, on_member=lambda i, n, m: finished.append((i, n)),
                          on_diverged=lambda i, n, step: gave_up.append((i, n, step)))
    assert error.value.stopped == {"member_02": (40, 100)}
    assert [call["steps"] for call in _FakeModel.calls] == [100, 100, 100]
    assert finished == [(1, 3), (3, 3)]
    assert gave_up == [(2, 3, 40)]


def test_a_member_without_a_best_checkpoint_did_not_finish(tmp_path, monkeypatch):
    """Every validation may have been skipped because of a spike, up to the last step."""
    monkeypatch.setattr(ens_mod, "Model", _DivergingModel)
    monkeypatch.setattr(_DivergingModel, "empty", ("member_01",))
    with pytest.raises(TrainingDiverged, match="member_01 stopped at step 100 of 100"):
        train_members(
            str(tmp_path), "lr", "hr", [MemberTrainSpec(name="member_01", seed=1, target_steps=100)])


def test_the_script_does_not_claim_success_for_a_diverged_member(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ens_mod, "Model", _DivergingModel)
    monkeypatch.setattr(_DivergingModel, "bad", ("member_00",))
    monkeypatch.setattr("euclid_polish_lab.training.members._record_noise_model", lambda path: "same")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    records = tmp_path / "records"
    records.mkdir()
    for name in ("dirty_train", "clean_train", "hr_train", "dirty_validate", "clean_validate", "hr_validate"):
        (records / f"{name}.tfrecord").touch()
    monkeypatch.setattr(sys, "argv", ["train_ensemble.py", "--count", "2", "--steps", "100",
                                      "--base-dir", str(tmp_path / "ens"), "--records-dir", str(records)])
    assert train_ensemble.main() == 1
    out = capsys.readouterr().out
    assert "=== member_00 DIVERGED at step 40 of 100 (1/2) ===" in out
    assert "=== member_01 done (2/2) ===" in out
    assert "✓ Ensemble training complete" not in out
    assert out.rstrip().splitlines()[-1].startswith("✗ 1 of 2 member(s) did not finish")


def test_unfitting_records_stop_the_script_before_they_are_copied(tmp_path, monkeypatch, capsys):
    records = tmp_path / "records"
    records.mkdir()
    for name in ("dirty_train", "clean_train", "hr_train", "dirty_validate", "clean_validate", "hr_validate"):
        (records / f"{name}.tfrecord").touch()
    monkeypatch.setattr("euclid_polish_lab.training.members._record_noise_model", os.path.basename)
    monkeypatch.setattr(train_ensemble, "stage_records", lambda *args, **kw: pytest.fail("copied the records"))
    monkeypatch.setattr(sys, "argv", ["train_ensemble.py", "--count", "1", "--steps", "100",
                                      "--base-dir", str(tmp_path / "ens"), "--records-dir", str(records)])
    assert train_ensemble.main() == 2
    assert "different noise models" in capsys.readouterr().out
