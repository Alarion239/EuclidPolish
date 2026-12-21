"""The record of the model behind an evaluated object, and when its SR has to be made again."""
from __future__ import annotations

import json

import pytest

from euclid_polish_lab.eval.catalog_runner import can_reuse_eval_object
from euclid_polish_lab.eval.model_identity import (
    object_model_state,
    read_model_identity,
    remove_model_outputs,
    write_model_identity,
)

CURRENT = {"member_labels": ["238·psnr"], "combiner_kind": "universal", "combiner_fingerprint": "b"}
GATE = {"member_labels": ["1·psnr", "2·psnr"], "combiner_kind": "spatial_gate", "combiner_fingerprint": "a",
        "run_labels": ["1·psnr"], "disagreement_members": ["1·psnr"]}


def test_the_record_round_trips_and_can_be_removed(tmp_path):
    folder = str(tmp_path)
    assert read_model_identity(folder) is None
    write_model_identity(folder, CURRENT)
    assert read_model_identity(folder) == json.loads((tmp_path / "members.json").read_text()) == CURRENT
    remove_model_outputs(folder)
    remove_model_outputs(folder)
    assert read_model_identity(folder) is None


def test_the_planes_of_an_earlier_ensemble_go_with_its_sr(tmp_path):
    kept = ("original_stack.fits", "SR.fits", "HR.fits")
    for name in (*kept, "mean.fits", "std.fits", "pca0.fits", "pca1.fits", "disagreement.json", "members.json"):
        (tmp_path / name).write_text("x")
    remove_model_outputs(str(tmp_path))
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(kept)


@pytest.mark.parametrize(("recorded", "reason"), [
    (GATE, "production changed (the spatial_gate combiner of 2 networks → universal model 238)"),
    ({"member_labels": ["1·psnr", "2·psnr"]},
     "production changed (the mean of 2 networks → universal model 238)"),
    ({**CURRENT, "member_labels": ["211·psnr"]},
     "production changed (universal model 211 → universal model 238)"),
    ({**CURRENT, "combiner_fingerprint": "c"}, "the production model was retrained"),
])
def test_the_sr_of_another_model_is_stale(tmp_path, recorded, reason):
    (tmp_path / "members.json").write_text(json.dumps(recorded))
    state = object_model_state(str(tmp_path), CURRENT)
    assert (state["state"], state["reason"]) == ("stale", reason)
    assert state["n_members"] == len(recorded["member_labels"])
    assert state["combiner_kind"] == recorded.get("combiner_kind")


def test_the_sr_of_the_production_model_is_current(tmp_path):
    # Records of single networks on disk also name the networks that ran.
    (tmp_path / "members.json").write_text(json.dumps({**CURRENT, "run_labels": ["238·psnr"]}))
    assert object_model_state(str(tmp_path), CURRENT) == {
        "state": "current", "reason": None, "n_members": 1, "combiner_kind": "universal"}


def test_an_object_without_a_record_or_without_a_production_model_is_unknown(tmp_path):
    assert object_model_state(str(tmp_path), CURRENT)["state"] == "unknown"
    write_model_identity(str(tmp_path), CURRENT)
    state = object_model_state(str(tmp_path), None)
    assert (state["state"], state["reason"]) == ("unknown", "the registry names no production model")


def test_only_the_sr_of_the_same_model_is_used_again(tmp_path):
    folder = str(tmp_path)
    assert not can_reuse_eval_object(folder)
    for name in ("original_stack.fits", "SR.fits"):
        (tmp_path / name).write_bytes(b"x")
    assert can_reuse_eval_object(folder)
    assert not can_reuse_eval_object(folder, CURRENT)
    write_model_identity(folder, CURRENT)
    assert can_reuse_eval_object(folder, CURRENT)
    assert not can_reuse_eval_object(folder, {**CURRENT, "combiner_fingerprint": "c"})
