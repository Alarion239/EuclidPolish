"""Which network an experiment record's specs stood for (eval/experiment_models.py), from the
record and its output sidecars only, and what ``GET /api/experiments`` adds."""

from __future__ import annotations

import json

import pytest

from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval import experiment_models as em
from euclid_polish_lab.eval import tile_experiments as experiments
from tests import _real_fixtures as fx

NOW = em.Production("member_279", "fp-279")


def _record(models, **keys):
    return {"models": models, "tiles": [], **keys}


def test_the_stored_label_names_the_production_of_its_day():
    record = _record(["production"], fingerprints={"production": "fp-257"},
                     model_labels={"production": "Production · Universal 257"})
    assert em.resolved(record, NOW) == {"production": {"model_id": "member_257", "current_production": False}}


def test_the_current_checkpoint_is_known_by_its_fingerprint():
    record = _record(["production"], fingerprints={"production": "fp-279"})
    assert em.resolved(record, NOW)["production"] == {"model_id": "member_279", "current_production": True}


def test_the_current_model_with_an_earlier_checkpoint_is_not_the_current_production():
    record = _record(["production"], fingerprints={"production": "older"},
                     model_labels={"production": "Production · Universal 279"})
    assert em.resolved(record, NOW)["production"] == {"model_id": "member_279", "current_production": False}


def test_what_the_record_does_not_say_is_null(tmp_path, monkeypatch):
    fx.point_store(tmp_path, monkeypatch)
    bare = _record(["production"], created="2026-11-09T00:00:00+00:00")
    assert em.resolved(bare, NOW)["production"] == {"model_id": None, "current_production": None}
    gate = _record(["production", "mean"], fingerprints={"production": "g"},
                   model_labels={"production": "Production · spatial gate (convolutional, convex)"})
    assert em.resolved(gate, NOW) == {
        "production": {"model_id": None, "current_production": False},
        "mean": {"model_id": None, "current_production": False}}


def test_the_milestone_at_the_served_step_is_the_current_production():
    spec, earlier = "milestone:member_279@900000", "milestone:member_279@200000"
    record = _record([spec, earlier])
    served = em.Production("member_279", "fp-279", served_step=900_000)
    out = em.resolved(record, served)
    assert out[spec] == {"model_id": "member_279", "current_production": True}
    assert out[earlier] == {"model_id": "member_279", "current_production": False}
    # without the served step of production nothing says whether it is that checkpoint
    assert em.resolved(record, NOW)[spec]["current_production"] is None


def test_specs_that_name_their_network():
    record = _record(["universal:member_279", "universal:member_257", "milestone:member_279@200000",
                      "universal:member_280"], fingerprints={"universal:member_279": "fp-279"})
    out = em.resolved(record, NOW)
    assert out["universal:member_279"] == {"model_id": "member_279", "current_production": True}
    assert out["universal:member_257"] == {"model_id": "member_257", "current_production": False}
    assert out["milestone:member_279@200000"] == {"model_id": "member_279", "current_production": None}
    assert out["universal:member_280"] == {"model_id": "member_280", "current_production": False}


@pytest.fixture
def world(tmp_path, monkeypatch):
    fx.point_store(tmp_path, monkeypatch)
    models = fx.stub_models(tmp_path, monkeypatch, universal=("60·psnr",))
    fx.make_nexus_field(n_tiles=1)
    return models


def test_a_new_run_records_the_network_and_keeps_it_when_production_changes(world):
    record = experiments.run_experiment([("nexus", "f200w-0000")], ["production"], runner=fx.StubRunner())
    assert record["resolved_models"] == {"production": "member_50"}
    (listed,) = experiments.list_experiments()
    assert listed["resolved"]["production"] == {"model_id": "member_50", "current_production": True}
    ensemble_registry.set_production(str(world["ensemble"]), "60")
    assert experiments.get_experiment(record["id"])["resolved"]["production"] == {
        "model_id": "member_50", "current_production": False}


def test_a_sidecar_of_the_same_checkpoint_names_a_record_without_a_label(world):
    record = experiments.run_experiment([("nexus", "f200w-0000")], ["production"], runner=fx.StubRunner())
    path = experiments.records_root() / f"{record['id']}.json"
    stored = json.loads(path.read_text())
    del stored["resolved_models"], stored["model_labels"]
    path.write_text(json.dumps(stored))
    assert experiments.get_experiment(record["id"])["resolved"]["production"]["model_id"] == "member_50"
