"""Measuring a long run's milestones (eval/stored_models/milestones.py): specs, the
pulled steps, a milestone materialized as an ensemble dir of its own (its
checkpoint, the member's metadata, the training log cut at its step), the
milestone score store, the JWST runner and the processor's notion of done."""
from __future__ import annotations

import csv
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish_lab.eval import jwst_tiles
from euclid_polish_lab.eval.stored_models import (
    checkpoints,
    milestone_scores,
    milestones,
    model_list,
    model_specs,
    networks,
    score_store,
    scoring,
)
from euclid_polish_lab.io import fasrc_cache
from euclid_polish_lab.web.helpers import milestones as console_milestones
from scripts import process_milestones as pm


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(milestones, "local_root", lambda: tmp_path / "milestones")
    monkeypatch.setattr(milestone_scores, "scores_dir", lambda: tmp_path / "scores" / "milestones")
    return tmp_path / "milestones"


def _milestone(root, member, step, value):
    folder = root / member / "milestones" / milestones.step_dirname(step)
    ckpt = tf.train.Checkpoint(v=tf.Variable(float(value)))
    tf.train.CheckpointManager(ckpt, directory=str(folder), max_to_keep=1).save(checkpoint_number=step)


def test_specs_round_trip_and_reject_anything_else():
    assert model_specs.milestone_spec("member_257", 200000) == "milestone:member_257@200000"
    assert model_specs.parse_milestone_spec("milestone:member_257@200000") == ("member_257", 200000)
    for bad in ("universal:member_257", "milestone:member_x@1", "milestone:member_257", "milestone:../x@1"):
        with pytest.raises(ValueError):
            model_specs.parse_milestone_spec(bad)


def test_a_milestone_materializes_as_an_ensemble_dir_of_its_own(root):
    member = "member_257"
    for step, value in ((200000, 2.0), (500000, 5.0)):
        _milestone(root, member, step, value)
    (root / member / "milestones" / "step_000000999").mkdir()      # an incomplete pull: no checkpoint
    assert milestones.local_steps(member) == [200000, 500000]
    (root / member / "origin.json").write_text(json.dumps({"asinh_knees": [0.1, 1.0]}))
    with open(root / member / "training_log.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "duration_s"])
        writer.writeheader()
        writer.writerows([{"step": s, "duration_s": 80} for s in (100000, 200000, 300000, 500000)])
    ensemble = milestones.materialize(member, 200000)
    d = f"{ensemble}/{member}"
    assert tf.train.latest_checkpoint(d).endswith("ckpt-200000")
    reader = tf.train.load_checkpoint(tf.train.latest_checkpoint(d))
    assert reader.get_tensor("v/.ATTRIBUTES/VARIABLE_VALUE") == pytest.approx(2.0)
    assert json.loads(open(f"{d}/origin.json").read()) == {"asinh_knees": [0.1, 1.0]}
    assert [r["step"] for r in csv.DictReader(open(f"{d}/training_log.csv"))] == ["100000", "200000"]
    assert milestones.materialize(member, 200000) == ensemble                       # idempotent
    with pytest.raises(FileNotFoundError, match="pull it first"):
        milestones.materialize(member, 999)


def test_loading_a_milestone_again_writes_nothing(root):
    """A materialized milestone is only read: no file is replaced while what it was made from stands."""
    _milestone(root, "member_257", 200000, 2.0)
    (root / "member_257" / "origin.json").write_text("{}")
    log = root / "member_257" / "training_log.csv"
    log.write_text("step,duration_s\n100000,80\n300000,80\n")
    folder = os.path.join(milestones.materialize("member_257", 200000), "member_257")

    def state():
        return {entry.name: (entry.stat().st_mtime_ns, entry.stat().st_ino) for entry in os.scandir(folder)}

    before = state()
    assert {"checkpoint", "origin.json", "training_log.csv"} < set(before)
    milestones.materialize("member_257", 200000)
    assert state() == before

    log.write_text("step,duration_s\n100000,80\n200000,90\n")          # a longer log was pulled
    milestones.materialize("member_257", 200000)
    changed = {name for name, value in state().items() if value != before[name]}
    assert changed == {"training_log.csv"}
    with open(os.path.join(folder, "training_log.csv")) as handle:
        assert [row["step"] for row in csv.DictReader(handle)] == ["100000", "200000"]


def test_two_processes_can_materialize_a_milestone_at_once(root, monkeypatch):
    """The other process links a file between the look and the link of this one."""
    _milestone(root, "member_257", 200000, 2.0)
    link = os.link

    def link_after_the_other(source, target):
        link(source, target)
        link(source, target)

    monkeypatch.setattr(milestones.os, "link", link_after_the_other)
    folder = os.path.join(milestones.materialize("member_257", 200000), "member_257")
    reader = tf.train.load_checkpoint(tf.train.latest_checkpoint(folder))
    assert reader.get_tensor("v/.ATTRIBUTES/VARIABLE_VALUE") == pytest.approx(2.0)


def test_a_score_goes_to_the_milestone_store_not_the_universal_one(root, monkeypatch, tmp_path):
    member = "member_257"
    _milestone(root, member, 200000, 2.0)
    identity = {"indices": [1, 2], "records_fp": "fp", "target_psf_fwhm_arcsec": 0.066}
    monkeypatch.setattr(fasrc_cache, "records_local_dir", lambda: str(tmp_path))
    monkeypatch.setattr(score_store, "score_identity", lambda: identity)
    seen = {}

    def fake_score(cap, label, ident, records_dir, *, done, total):
        seen.update(label=label)
        return scoring.ModelScore({"mean": 60.1, "integrated": [55.0, 64.0, 61.0, 60.4]},
                                  np.zeros((2, 21, 4)), [1, 2], {"available": True})

    monkeypatch.setattr(scoring, "score_model", fake_score)
    entry = milestone_scores.score_milestone(None, member, 200000)
    assert entry["step"] == 200000 and entry["mean"] == 60.1
    assert seen == {"label": "257@200000"}
    store = tmp_path / "scores" / "milestones"
    assert milestone_scores.read_scores(member)["steps"]["200000"]["mean"] == 60.1
    assert (store / f"{member}@200000.npz").is_file() and (store / f"{member}@200000.spectra.json").is_file()
    # another identity starts the store afresh
    monkeypatch.setattr(score_store, "score_identity", lambda: {**identity, "records_fp": "new"})
    _milestone(root, member, 500000, 5.0)
    milestone_scores.score_milestone(None, member, 500000)
    assert list(milestone_scores.read_scores(member)["steps"]) == ["500000"]


def test_the_jwst_runner_runs_a_milestone(root, monkeypatch):
    _milestone(root, "member_257", 200000, 2.0)

    class Fake:
        def super_resolve(self, lr):
            return np.stack([lr[..., c].repeat(2, 0).repeat(2, 1) + c for c in range(4)], -1)

    loaded = []
    monkeypatch.setattr(networks, "load_network", lambda label: loaded.append(label) or Fake())
    run = jwst_tiles.band_runner("milestone:member_257@200000", "J_E")
    lr = np.ones((4, 4, 4), np.float32)
    assert run(lr).shape == (8, 8) and float(run(lr)[0, 0]) == 3.0
    assert loaded == ["257@200000"]


def test_the_processor_counts_a_milestone_done_once_scored_and_measured_in_every_band(root, tmp_path, monkeypatch):
    member = "member_257"
    res = tmp_path / "res"
    res.mkdir()
    monkeypatch.setattr(pm.milestones, "read_scores", lambda m: {"steps": {"200000": {}, "500000": {}}})
    for band in pm.BANDS:
        models = {"lr": {}, "milestone:member_257@200000": {}, "milestone:member_999@500000": {}}
        if band != "VIS":
            models["milestone:member_257@500000"] = {}
        (res / f"resolution_{band}.json").write_text(json.dumps({"models": models}))
    assert pm.done_steps(member, str(res)) == {200000}


def test_a_milestone_is_a_catalogue_spec_of_its_own(root):
    assert model_specs.canonical_spec("milestone:257@2000000") == "milestone:member_257@2000000"
    assert model_specs.canonical_spec(" milestone:member_257@0200000 ") == "milestone:member_257@200000"
    for bad in ("milestone:member_257", "milestone:x@1", "milestone:257@"):
        with pytest.raises(ValueError, match="milestone"):
            model_specs.canonical_spec(bad)
    spec = "milestone:member_257@200000"
    assert model_specs.spec_kind(spec) == "milestone" and model_specs.spec_slug(spec) == "milestone-member_257-200000"
    assert model_specs.spec_member_label(spec) == "257@200000" and model_specs.is_milestone_label("257@200000")
    assert not model_specs.is_milestone_label("257·psnr")
    assert model_specs.spec_label(spec) == "Milestone 257 @ 0.2M"
    assert model_specs.spec_label("milestone:member_257@15000000") == "Milestone 257 @ 15M"

    assert model_list._milestone_specs() == []
    for step in (2000000, 200000):
        _milestone(root, "member_257", step, step / 1e6)
    (root / "member_257" / "origin.json").write_text(json.dumps({"target_steps": 15000000, "num_res_blocks": 16}))
    specs = model_list._milestone_specs()
    assert [s.spec for s in specs] == ["milestone:member_257@200000", "milestone:member_257@2000000"]
    first = specs[0]
    assert first.kind == "milestone" and first.available and first.reads == ("257@200000",)
    assert first.fingerprint and first.fingerprint != specs[1].fingerprint
    assert first.details == {"milestone": True, "member": "member_257", "step": 200000,
                             "target_steps": 15000000, "num_res_blocks": 16}
    assert first.to_dict()["member_names"] == ["member_257@200000"]
    assert checkpoints.member_fingerprints(["257@200000"])["257@200000"].startswith("ckpt-200000:")


def test_the_processor_compares_every_measured_milestone_on_the_poster(monkeypatch):
    monkeypatch.setattr(pm, "done_steps", lambda member, res_dir: {2000000, 200000})
    monkeypatch.setattr(pm.listing, "list_entries",
                        lambda source: [SimpleNamespace(source=source, id="target_181255")])
    seen = {}

    def fake_run(tiles, specs, *, label, log):
        seen.update(tiles=tiles, specs=specs, label=label)
        return {"id": "x", "status": "done", "counts": {"outputs_computed": 1, "outputs_reused": 2}}

    monkeypatch.setattr(pm.tile_experiments, "run_experiment", fake_run)
    pm.poster_comparison("member_257", ["universal:member_249"], "res")
    assert seen["tiles"] == [("poster", "target_181255")]
    assert seen["specs"] == ["universal:member_249", "milestone:member_257@200000", "milestone:member_257@2000000"]
    assert "2,000,000" in seen["label"]


def test_the_console_payload_joins_scores_and_jwst_scans(tmp_path, monkeypatch):
    scores, res = tmp_path / "scores", tmp_path / "res"
    scores.mkdir()
    res.mkdir()
    monkeypatch.setattr(milestone_scores, "scores_dir", lambda: scores)
    monkeypatch.setattr(milestone_scores, "resolution_dir", lambda: res)
    (scores / "member_257.json").write_text(json.dumps({"identity": {}, "steps": {
        "8000000": {"mean": 62.5, "integrated": [56.7, 66.6, 63.7, 62.9], "scored_hours": 37.3,
                    "learned_knees": [0.06, 0.01, 0.02, 0.02], "scored_at": "2026-10-27T10:00:00+00:00"},
        "200000": {"mean": 59.2, "integrated": [53.2, 63.2, 60.6, 59.7], "scored_hours": 0.9}}}))
    scan = [{"multiple": 1.0, "sb": 25.7, "resolution_coherence": {"px": 22.1, "arcsec": 1.105}},
            {"multiple": 3.0, "sb": 24.5, "resolution_coherence": None}]
    (res / "resolution_H_E.json").write_text(json.dumps({"meta": {"jwst_filter": "F200W", "euclid_noise_sb": 25.7},
        "models": {"milestone:member_257@8000000": {"knee_scan": scan}, "milestone:member_999@1": {"knee_scan": scan},
                   "production": {"knee_scan": scan}, "universal:member_218": {"knee_scan": scan},
                   "universal:member_258": {"knee_scan": scan}}}))
    (scores / "member_249.json").write_text(json.dumps({"identity": {}, "steps": {"200000": {"mean": 60.0}}}))
    out = console_milestones.report_payload()
    (m,) = out["members"]
    assert m["member"] == "member_257" and [r["step"] for r in m["steps"]] == [200000, 8000000]
    assert m["steps"][1]["spec"] == "milestone:member_257@8000000" and m["steps"][1]["hours"] == 37.3
    assert set(m["resolution"]) == {"H_E"}
    models = m["resolution"]["H_E"]["models"]
    # another run's milestones and a reference before the panel's first model left out
    assert set(models) == {"milestone:member_257@8000000", "production", "universal:member_258"}
    assert models["production"] == [{"multiple": 1.0, "sb": 25.7, "arcsec": 1.105}]
    assert m["resolution"]["H_E"]["jwst_filter"] == "F200W"


_SCAN = [{"multiple": 1.0, "sb": 25.7, "resolution_coherence": {"arcsec": 1.105}}]


def _production_report(folder, entry_extra=None, log=None):
    """A score store and an H_E report that holds a ``production`` reference."""
    scores, res = folder / "scores", folder / "res"
    scores.mkdir()
    res.mkdir()
    (scores / "member_257.json").write_text(json.dumps({"identity": {}, "steps": {"200000": {"mean": 59.2}}}))
    entry = {"knee_scan": _SCAN, "asinh_euclid": {"resolution_coherence": {"arcsec": 1.1128}},
             "asinh_jwst": {"resolution_coherence": {"arcsec": 1.0948}}, **(entry_extra or {})}
    (res / "resolution_H_E.json").write_text(json.dumps(
        {"meta": {}, "models": {"milestone:member_257@200000": {"knee_scan": _SCAN}, "production": entry}}))
    written = time.mktime((2026, 10, 29, 0, 31, 0, 0, 0, -1))
    os.utime(res / "resolution_H_E.json", (written, written))
    if log is not None:
        (res / "resolution_H_E.log").write_text(log)
    return scores, res


def _reference(folder, monkeypatch, **report):
    scores, res = _production_report(folder, **report)
    monkeypatch.setattr(milestone_scores, "scores_dir", lambda: scores)
    monkeypatch.setattr(milestone_scores, "resolution_dir", lambda: res)
    return console_milestones.report_payload()["members"][0]["resolution"]["H_E"]["reference"]


def _run_log(member, euclid="1.1128", jwst="1.0948"):
    return (f"Model restored from checkpoint at ./ckpt/ensemble/{member}/ckpt-81 (nchan_in=32).\n"
            f"production: 3212 windows; ½-coherence linear None″, asinh_euclid {euclid}″, "
            f"asinh_jwst {jwst}″ — 155 s\n")


def test_the_production_of_a_report_is_named_from_the_log_beside_it(tmp_path, monkeypatch):
    log = ("Model restored from checkpoint at ./ckpt/ensemble/member_227/ckpt-122 (nchan_in=32).\n"
           "universal:member_227: 3212 windows; ½-coherence linear None″, asinh_euclid 1.1171″, "
           "asinh_jwst 1.0988″ — 156 s\n" + _run_log("member_238"))
    assert _reference(tmp_path, monkeypatch, log=log) == {"model_id": "member_238", "measured_on": "2026-10-29"}


@pytest.mark.parametrize("log", [
    None,                                            # no log
    _run_log("member_238", euclid="1.2000"),         # the log of another measurement
    "production: 3212 windows; ½-coherence linear None″, asinh_euclid 1.1128″, asinh_jwst 1.0948″ — 1 s\n",
    ("Model restored from checkpoint at ./ckpt/ensemble/member_237/ckpt-1 (x).\n" + _run_log("member_238")),
])
def test_a_production_that_no_stored_file_names_is_only_dated(tmp_path, monkeypatch, log):
    assert _reference(tmp_path, monkeypatch, log=log) == {"model_id": None, "measured_on": "2026-10-29"}


def test_a_report_that_records_its_production_needs_no_log(tmp_path, monkeypatch):
    got = _reference(tmp_path, monkeypatch, entry_extra={"made_by": "member_257", "measured_at": "2026-11-02T10:00:00"},
                     log=_run_log("member_238"))
    assert got == {"model_id": "member_257", "measured_on": "2026-11-02"}
