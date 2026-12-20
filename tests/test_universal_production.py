"""Production is one universal model: the registry's production pointer,
the model list's ``production`` spec, the evaluators' model and its
identity, the checks that name it and the Universal tab's reference."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from euclid_polish import ensemble_registry as er
from euclid_polish.config import Config
from euclid_polish.ensemble_registry import member_fingerprint
from euclid_polish.eval import record_sr
from euclid_polish.eval.stored_models import (
    locations,
    model_list,
    model_specs,
    prediction,
    score_store,
)
from euclid_polish.io import fasrc_cache
from euclid_polish.tracking import default_store
from euclid_polish.web.app import create_app
from euclid_polish.web.helpers import model_archive, system_alerts
from euclid_polish.web.helpers import universal_models as um
from euclid_polish.web.routes import system

UNIVERSAL = {"asinh_knees": [0.1, 1.0, 10.0], "knee_loss": "balanced",
             "learned_output_knee": {"init_e": 10.0, "min_e": 0.1, "max_e": 1e4},
             "num_res_blocks": 16, "isotropy_penalty": 0.5}
SINGLE = {"asinh_knee": 10.0, "num_res_blocks": 32}


class _Cap:
    def tick(self, *_a, **_k):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(fasrc_cache, "records_local_dir", lambda: str(tmp_path / "no-records"))
    monkeypatch.setattr(model_specs, "PANEL_FIRST_MODEL", 0)        # 211 / 238 predate the panel's 257
    default_store().create_campaign("production test")
    base = locations.ensemble_dir()
    _member(base, 1, SINGLE)
    er.add_universal_entry(base, "238")
    _member(base, 238, UNIVERSAL)
    return base


def _member(base, n, origin, ckpt="ckpt-5"):
    d = os.path.join(base, f"member_{n:02d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "checkpoint"), "w") as f:
        f.write(f'model_checkpoint_path: "{ckpt}"\n')
    with open(os.path.join(d, f"{ckpt}.index"), "wb") as f:
        f.write(b"idx")
    with open(os.path.join(d, "origin.json"), "w") as f:
        json.dump(origin, f)
    return d


# ---- the registry pointer ---------------------------------------------------- #

def test_the_pointer_survives_bootstrap_writes_and_guards_the_model(env):
    base = env
    assert er.production_name(base) is None
    assert er.set_production(base, "238") == "member_238"
    _member(base, 2, SINGLE)                          # a new dir → a bootstrap write
    reg = er.load_registry(base)
    assert "member_02" in reg["active"] and reg["production"]["name"] == "member_238"
    with open(er.registry_path(base)) as f:
        assert json.load(f)["production"]["name"] == "member_238"
    with pytest.raises(ValueError, match="production model"):
        er.archive_member_entry(base, "member_238", zip_path="models/x.zip", commit=None)
    with pytest.raises(ValueError, match="production model"):
        er.remove_universal_entry(base, "238")
    with pytest.raises(ValueError, match="not a registered universal model"):
        er.set_production(base, "1")
    assert er.set_production(base, None) is None and er.production_name(base) is None


# ---- the catalogue ------------------------------------------------------------ #

class _Members:
    def get(self, label):
        assert label == "238·psnr"
        return np.full((4, 4, 4), 7.0, np.float32)


def test_production_runs_the_universal_model_the_registry_names(env):
    er.set_production(env, "238")
    spec = model_list.resolve_spec("production")
    assert spec.available and spec.reads == ("238·psnr",)
    assert spec.label == "Production · Universal 238"
    assert spec.fingerprint == model_list.resolve_spec("universal:member_238").fingerprint
    assert spec.details["universal"] is True
    assert spec.details["model_spec"] == "universal:member_238"
    payload = model_list.catalog_payload()
    assert payload["production_kind"] == "universal"
    assert payload["production"] == {"kind": "universal", "spec": "universal:member_238",
                                     "name": "member_238", "label": "Universal 238",
                                     "available": True, "reason": None}
    out = prediction.predict(spec, _Members())
    assert np.all(out == 7.0)
    shutil.rmtree(os.path.join(env, "member_238"))
    gone = model_list.resolve_spec("production")
    assert not gone.available and gone.reason.startswith("production model member_238:")


def test_without_a_pointer_there_is_no_production(env):
    assert model_list.production_summary() == {
        "kind": None, "spec": "production", "name": None, "label": "Production", "available": False,
        "reason": "no model is production — choose one in Models › Universal"}
    spec = model_list.resolve_spec("production")
    assert not spec.available and spec.reads == () and spec.fingerprint is None
    assert model_list.catalog_payload()["production_kind"] is None
    assert system.check_production()["title"] == "No universal model is production"


# ---- the evaluators' model ------------------------------------------------------ #

def test_an_sr_made_by_the_gate_reads_production_changed(monkeypatch):
    recorded = {"member_labels": ["1·psnr", "2·psnr"], "combiner_kind": "spatial_gate",
                "combiner_fingerprint": "a"}
    current = {"member_labels": ["238·psnr"], "combiner_kind": "universal",
               "combiner_fingerprint": "b"}
    monkeypatch.setattr(record_sr, "sr_count", lambda subset: 3)
    monkeypatch.setattr(record_sr, "read_sr_manifest", lambda subset: {"identity": recorded})
    state = record_sr.sr_state("test", current, None)
    assert state["state"] == "stale"
    assert state["reasons"] == [
        "production changed (the spatial_gate combiner of 2 networks → universal model 238)"]


# ---- checks and payloads ------------------------------------------------------------ #

def test_the_checks_name_the_universal_production(env):
    er.set_production(env, "238")
    check = system.check_production()
    assert check["state"] == "ok" and check["title"] == "Production is Universal 238"
    assert check["to"] == "/models/universal"
    assert check["facts"] == {"model": "universal:member_238", "label": "Universal 238"}
    stage = system_alerts.production_stage({"checks": [{**check, "id": "production"}]})
    assert stage["state"] == "current" and stage["reason"] == "Universal 238"


def test_the_universal_tab_compares_with_the_production_models_score(env):
    er.set_production(env, "238")
    er.add_universal_entry(env, "211")              # registered before its dir lands
    _member(env, 211, UNIVERSAL)
    store = score_store.scores_dir()
    os.makedirs(store, exist_ok=True)
    scores = {"schema": score_store.SCHEMA, "identity": score_store.score_identity(),
              "models": {name: {"fingerprint": member_fingerprint(os.path.join(env, name)),
                                "integrated": [mean] * 4, "mean": mean}
                         for name, mean in (("member_238", 62.0), ("member_211", 61.0))}}
    with open(os.path.join(store, score_store.INDEX_NAME), "w") as f:
        json.dump(scores, f)
    payload = um.universal_payload()
    assert payload["production_model"] == "member_238" and payload["production_comparable"] is True
    assert payload["production"] == {"integrated": [62.0] * 4, "mean": 62.0, "stale": False,
                                     "model": "member_238"}
    rows = {m["name"]: m for m in payload["models"]}
    assert rows["member_211"]["vs_production_db"] == pytest.approx(-1.0)
    assert rows["member_238"]["vs_production_db"] == pytest.approx(0.0)


# ---- archive ------------------------------------------------------------------------------ #

def test_the_production_model_cannot_be_archived(env):
    er.set_production(env, "238")
    with pytest.raises(RuntimeError, match="production model"):
        model_archive.job_archive_member(_Cap(), name="member_238")


# ---- routes ------------------------------------------------------------------------------ #

def test_routes_set_production_to_universal_models_only(env):
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        r = client.post("/ensemble/production", data={"model": "universal:member_238"})
        assert r.get_json() == {"ok": True, "production": "member_238",
                                "spec": "universal:member_238"}
        assert client.get("/api/models").get_json()["production"]["name"] == "member_238"
        r = client.post("/ensemble/archive-member", data={"member": "238"})
        assert r.status_code == 400 and "production model" in r.get_json()["error"]
        assert client.post("/ensemble/production", data={"model": "1"}).status_code == 400
        assert client.post("/ensemble/production", data={}).status_code == 400
        assert er.production_name(env) == "member_238"
