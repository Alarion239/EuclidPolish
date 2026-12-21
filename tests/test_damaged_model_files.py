"""The Models pages with a damaged ``origin.json`` or registry: one model does not hide the others, and the
reason is shown."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from euclid_polish.config import Config
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import model_details, model_list
from euclid_polish_lab.web.app import create_app

ORIGIN = {"asinh_knees": [0.1, 1, 10], "learned_output_knee": True, "num_res_blocks": 16, "target_steps": 1000}
REASON = "member_301/origin.json is not valid JSON"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt" / "wdsr"))
    for name in ("DATA_DIR", "VIS_DIR", "EUCLID_INFERENCE_DIR"):
        monkeypatch.setattr(Config, name, str(tmp_path / name.lower()))
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def _network(folder: Path, origin: str) -> None:
    folder.mkdir(parents=True)
    (folder / "checkpoint").write_text('model_checkpoint_path: "ckpt-1"\n')
    (folder / "ckpt-1.index").write_bytes(b"index")
    (folder / "ckpt-1.data-00000-of-00001").write_bytes(b"weights")
    (folder / "origin.json").write_text(origin)


@pytest.fixture
def base(tmp_path, client) -> Path:
    """Two universal models and a POLISH network; the records of the second and the third are cut off."""
    base = tmp_path / "ckpt" / "ensemble"
    for number in (300, 301):
        ensemble_registry.add_universal_entry(str(base), str(number))
    _network(base / "member_300", json.dumps(ORIGIN))
    _network(base / "member_301", json.dumps(ORIGIN)[:-5])
    _network(base / "member_302", '{"asinh_knee": 30')
    return base


def test_the_list_of_universal_models_keeps_both_and_gives_the_reason(client, base):
    payload = client.get("/ensemble/universal.json").get_json()
    blocks = {model["name"]: model["num_res_blocks"] for model in payload["models"]}
    assert blocks == {"member_300": 16, "member_301": None}
    assert [note for note in payload["notes"] if REASON in note]


def test_the_list_of_specs_says_why_the_damaged_models_cannot_run(client, base):
    specs = {spec["spec"]: spec for spec in client.get("/api/models").get_json()["models"]}
    assert specs["universal:member_300"]["available"]
    damaged = specs["universal:member_301"]
    assert not damaged["available"] and REASON in damaged["reason"]


def test_a_polish_network_with_a_damaged_record_is_listed_as_unavailable(client, base):
    spec = model_list.resolve_spec("member:member_302")
    assert not spec.available and "member_302/origin.json is not valid JSON" in str(spec.reason)


def test_production_with_a_damaged_record_says_so(client, base):
    ensemble_registry.set_production(str(base), "member_301")
    production = client.get("/api/models").get_json()["production"]
    assert production["name"] == "member_301" and not production["available"] and REASON in production["reason"]


@pytest.mark.parametrize("address, key", [
    ("/ensemble/members.json", "members"), ("/ensemble/training-curves.json", "members"),
    ("/ensemble/universal/spectra.json", "models")])
def test_the_other_lists_answer(client, base, address, key):
    answer = client.get(address)
    assert answer.status_code == 200 and isinstance(answer.get_json()[key], list)


def test_the_spectra_give_the_reason(client, base):
    notes = client.get("/ensemble/universal/spectra.json").get_json()["notes"]
    assert [note for note in notes if REASON in note]


def test_the_page_of_the_damaged_model_gives_the_reason(client, base):
    answer = client.get("/ensemble/member/member_301.json")
    assert answer.status_code == 500 and REASON in answer.get_json()["error"]
    assert client.get("/ensemble/member/member_300.json").status_code == 200


@pytest.mark.parametrize("address", [
    "/api/models", "/ensemble/universal.json", "/ensemble/members.json", "/ensemble/training-curves.json",
    "/ensemble/universal/spectra.json", "/ensemble/member/member_300.json"])
def test_a_damaged_registry_is_the_reason_of_every_page(client, base, address):
    Path(ensemble_registry.registry_path(str(base))).write_text('{"universal": [')
    answer = client.get(address)
    assert answer.status_code == 500 and "ensemble_registry.json is not valid JSON" in answer.get_json()["error"]


def test_one_reader_of_origin_json(base):
    assert model_details.read_origin(str(base / "member_300")) == ORIGIN
    assert model_details.read_origin(str(base / "member_999")) == {}
    with pytest.raises(DamagedFileError, match=REASON):
        model_details.read_origin(str(base / "member_301"))


def test_the_knees_list_keeps_the_others_and_gives_the_reason(client, base):
    answer = client.get("/api/knee-attribution/models")
    assert answer.status_code == 200
    models = {model["spec"]: model for model in answer.get_json()["models"]}
    assert models["universal:member_300"]["knees"]
    damaged = models["universal:member_301"]
    assert not damaged["available"] and REASON in damaged["reason"]
