"""The state of the registry today: no active member, a few universal networks, one of them
production. Every list of "the models of this machine" has to show them."""
from __future__ import annotations

import json
import os

import pytest

from euclid_polish.config import Config
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations, training_curves
from euclid_polish_lab.io.fasrc_cache import records_local_dir
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.helpers import provenance_index
from tests._model_fixtures import write_member

MODEL_IDS = {"member_257": "2570aaaa", "member_279": "2790bbbb"}


@pytest.fixture
def base(tmp_path, monkeypatch):
    """Universal networks 257, 258 and 279 with 279 production; 258 has no provenance stamp."""
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(Config, "FASRC_CACHE_DIR", str(tmp_path / "fasrc"))
    monkeypatch.setattr(training_curves, "infer_checkpoint_num_res_blocks", lambda _folder: 16)
    folder = locations.ensemble_dir()
    for number in (257, 258, 279):
        ensemble_registry.add_universal_entry(folder, str(number))
        member = write_member(folder, number)
        pid = MODEL_IDS.get(f"member_{number}")
        if pid:
            with open(os.path.join(member, "provenance.json"), "w") as handle:
                json.dump({"id": pid, "produced_by": None, "parents": []}, handle)
    ensemble_registry.set_production(folder, "279")
    assert ensemble_registry.load_registry(folder)["active"] == []
    return folder


def test_the_current_models_of_the_lineage_are_the_registered_networks(base):
    current = provenance_index.current_model_ids()
    assert [(m["member"], m["id"]) for m in current] == sorted(MODEL_IDS.items())
    assert {m["regime"] for m in current} == {"starfull"}


def test_the_training_curves_show_the_registered_networks(base):
    curves = training_curves.local_training_curves()
    assert [c["name"] for c in curves] == ["member_257", "member_258", "member_279"]
    assert curves[0]["loss_series"] == [[1000, 0.1], [2000, 0.1]]


def test_the_status_lists_the_checkpoint_files_of_the_registered_networks(base):
    files = create_app().test_client().get("/api/status").get_json()["checkpoints"]["files"]
    assert {f["member"] for f in files} == {"member_257", "member_258", "member_279"}
    assert {f["name"] for f in files if f["member"] == "member_279"} >= {"checkpoint", "ckpt-5.index"}


def test_records_can_be_super_resolved_when_only_universal_networks_are_registered(base):
    records = records_local_dir()
    os.makedirs(records, exist_ok=True)
    with open(tfrecord_path(records, "dirty_test"), "wb"):
        pass
    status = create_app().test_client().get("/api/sky/sr-status").get_json()
    assert status["checkpoint"] is True and status["can_generate"] is True
