"""Stored models (``eval/stored_models``): the specs that can run with their labels, fingerprints
and availability, prediction through stub checkpoints, and the per-(tile, spec) output store."""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.eval.stored_models import (
    checkpoints,
    locations,
    model_list,
    model_specs,
    output_store,
    prediction,
    training_time,
)

LABELS = ["1·psnr", "2·psnr", "3·psnr"]


@pytest.fixture
def models(tmp_path, monkeypatch):
    """Three active members and no production model."""
    fingerprints = {label: f"ckpt-{i}:10:100" for i, label in enumerate(LABELS)}
    universal: list[str] = []
    monkeypatch.setattr(locations, "ensemble_dir", lambda: str(tmp_path / "ensemble"))
    monkeypatch.setattr(checkpoints, "active_member_labels", lambda: list(LABELS))
    monkeypatch.setattr(checkpoints, "universal_labels", lambda: list(universal))
    monkeypatch.setattr(checkpoints, "member_fingerprints",
                        lambda labels: {label: fingerprints.get(label) for label in labels})
    return {"fingerprints": fingerprints, "universal": universal,
            "ensemble": tmp_path / "ensemble"}


def test_canonical_specs_accept_aliases():
    assert model_specs.canonical_spec("production") == "production"
    assert model_specs.canonical_spec(" Mean ") == "mean"
    for alias in ("member:170", "member:member_170", "member:170·psnr"):
        assert model_specs.canonical_spec(alias) == "member:member_170"
    assert model_specs.canonical_spec("gate:spatial_gate_26m") == "gate:26m"
    assert model_specs.canonical_spec("gate:26m") == "gate:26m"
    assert model_specs.canonical_spec("rbf") == "rbf"
    for bad in ("", "foo", "member:", "gate:", "gate:../x", "member:abc"):
        with pytest.raises(ValueError):
            model_specs.canonical_spec(bad)


def test_spec_slugs_are_path_safe_and_unique():
    specs = ["production", "mean", "rbf", "member:member_170", "gate:26m", "gate:v2_lr"]
    slugs = [model_specs.spec_slug(spec) for spec in specs]
    assert len(set(slugs)) == len(slugs)
    assert all("/" not in slug and ":" not in slug for slug in slugs)


def test_list_specs_reports_availability_and_reasons(models):
    specs = {spec.spec: spec for spec in model_list.list_specs()}
    assert list(specs) == ["production", "member:member_1", "member:member_2", "member:member_3"]
    production = specs["production"]
    assert not production.available and production.reads == ()
    assert "no model is production" in production.reason
    for i, label in enumerate(LABELS):
        member = specs[f"member:member_{i + 1}"]
        assert member.available and member.reads == (label,)
    payload = specs["member:member_1"].to_dict()
    json.dumps(payload)
    assert payload["members"] == ["1·psnr"] and payload["n_members"] == 1
    assert {"spec", "kind", "label", "members", "available", "reason",
            "fingerprint"} <= set(payload)


def test_a_fingerprint_follows_its_own_checkpoint_only(models):
    before = model_list.current_fingerprints()
    models["fingerprints"]["2·psnr"] = "ckpt-9:11:200"      # member 2 retrained
    after = model_list.current_fingerprints()
    assert after["member:member_1"] == before["member:member_1"]
    assert after["member:member_2"] != before["member:member_2"]


def test_resolve_unknown_spec_raises(models):
    with pytest.raises(KeyError):
        model_list.resolve_spec("member:member_77")
    with pytest.raises(KeyError):
        model_list.resolve_spec("gate:nope")
    for name in ("mean", "rbf"):            # names of saved results: known, but nothing runs them
        with pytest.raises(KeyError):
            model_list.resolve_spec(name)


class _Members:
    """Stub checkpoints: model k predicts k·base."""

    def __init__(self, shape=(8, 8, 4)):
        self.base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1.0
        self.calls: list[str] = []

    def get(self, label: str) -> np.ndarray:
        self.calls.append(label)
        return self.base * float(label.split("·")[0])


def test_predict_runs_the_one_checkpoint_of_a_spec(models):
    members = _Members()
    np.testing.assert_allclose(prediction.predict(model_list.resolve_spec("member:member_3"), members), members.base * 3.0)
    assert members.calls == ["3·psnr"]
    with pytest.raises(ValueError, match="unavailable"):
        prediction.predict(model_list.resolve_spec("production"), members)


def test_needed_members_names_each_checkpoint_once(models):
    specs = [model_list.resolve_spec(s) for s in ("member:3", "member:1", "member:3")]
    assert model_list.needed_members(specs) == ["3·psnr", "1·psnr"]


def test_output_store_round_trip(tmp_path, monkeypatch, models):
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(tmp_path / "inference"))
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = 268.4, 65.2
    header["CRPIX1"], header["CRPIX2"] = 2.5, 2.5
    header["CD1_1"], header["CD1_2"] = -0.1 / 3600, 0.0
    header["CD2_1"], header["CD2_2"] = 0.0, 0.1 / 3600
    spec = model_list.resolve_spec("member:member_1")
    sr = np.full((8, 8, 4), 3.0, np.float32)
    meta = output_store.save_output("nexus", "f200w-0001", spec, sr, lr_header=header,
                          lr_sha="abc", extra={"experiment_id": "e1"})
    assert meta["fingerprint"] == spec.fingerprint and meta["lr_sha"] == "abc"
    outputs = output_store.list_outputs("nexus", "f200w-0001")
    assert list(outputs) == ["member:member_1"]
    assert outputs["member:member_1"]["experiment_id"] == "e1"
    cube, out_header, loaded = output_store.load_output("nexus", "f200w-0001", "member:member_1")
    np.testing.assert_allclose(cube, sr)
    assert loaded["spec"] == "member:member_1"
    # SR grid = LR WCS magnified x2: CRPIX -> 2*CRPIX - 0.5, CD / 2
    sr_wcs = WCS(out_header).celestial
    assert sr_wcs.wcs.crpix[0] == pytest.approx(4.5)
    assert sr_wcs.pixel_scale_matrix[1, 1] == pytest.approx(0.05 / 3600)
    assert out_header["BUNIT"] == "electron"
    assert output_store.output_state(outputs["member:member_1"], {"member:member_1": spec.fingerprint}) == "current"
    assert output_store.output_state(outputs["member:member_1"], {"member:member_1": "other"}) == "stale"
    removed = output_store.delete_outputs("nexus", "f200w-0001")
    assert removed and output_store.list_outputs("nexus", "f200w-0001") == {}
    with pytest.raises(FileNotFoundError):
        output_store.load_output("nexus", "f200w-0001", "member:member_1")


def test_delete_outputs_matches_spec_slugs_exactly(tmp_path, monkeypatch):
    """Deleting the saved ``gate:v1`` must not take ``gate:v1.2`` with it (names may hold dots)."""
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(tmp_path / "inference"))
    sr = np.zeros((4, 4, 4), np.float32)
    for spec in ("gate:v1", "gate:v1.2", "mean"):
        output_store.save_output("nexus", "f200w-0001",
                       model_list.ModelSpec(spec, "gate", spec, (), True, fingerprint="fp"), sr,
                       lr_header=None, lr_sha=None)
    removed = output_store.delete_outputs("nexus", "f200w-0001", specs=["gate:v1"])
    assert sorted(p.rsplit("/", 1)[1] for p in removed) == ["gate-v1.fits", "gate-v1.json"]
    assert set(output_store.list_outputs("nexus", "f200w-0001")) == {"gate:v1.2", "mean"}
    removed = output_store.delete_outputs("nexus", "f200w-0001", specs=["gate:v1.2"])
    assert sorted(p.rsplit("/", 1)[1] for p in removed) == ["gate-v1.2.fits", "gate-v1.2.json"]
    assert set(output_store.list_outputs("nexus", "f200w-0001")) == {"mean"}


class _LabelEnsemble:
    """Fake ``EnsembleModel``: restores exactly ``labels=`` (every active
    member without it); member ``k·psnr`` predicts ``k·lr``."""

    active: list[str] = []
    built: list[dict] = []

    def __init__(self, base_dir, **kwargs):
        type(self).built.append(kwargs)
        self.member_labels = list(kwargs.get("labels") or type(self).active)

    def member_arrays(self, lr, indices):
        return np.stack([lr * float(self.member_labels[i].split("·")[0]) for i in indices])


def test_member_runner_restores_only_the_members_it_needs(monkeypatch):
    """The runner restores exactly the requested members (``labels=``), not a
    registry prefix: a job that asks for members 2 and 4 loads 2 checkpoints."""
    active = ["1·psnr", "2·psnr", "3·psnr", "4·psnr"]
    monkeypatch.setattr(checkpoints, "active_member_labels", lambda: list(active))
    monkeypatch.setattr(checkpoints, "universal_labels", lambda: [])
    monkeypatch.setattr(_LabelEnsemble, "active", active)
    monkeypatch.setattr(_LabelEnsemble, "built", [])
    runner = prediction.CheckpointRunner("/nowhere", factory=_LabelEnsemble,
                                     labels=["4·psnr", "2·psnr", "9·psnr"])
    out = runner.predict(np.ones((2, 2, 4), np.float32), "4·psnr")
    np.testing.assert_allclose(out, 4.0)
    # the unknown 9·psnr is left out of the restore, and reported at predict
    assert _LabelEnsemble.built == [{"starless": False, "labels": ["4·psnr", "2·psnr"]}]
    with pytest.raises(KeyError):
        runner.predict(np.ones((2, 2, 4), np.float32), "9·psnr")      # not active at all
    assert len(_LabelEnsemble.built) == 1                             # no rebuild for it
    everything = prediction.CheckpointRunner("/nowhere", factory=_LabelEnsemble)
    everything.predict(np.ones((2, 2, 4), np.float32), "4·psnr")
    assert _LabelEnsemble.built[-1] == {"starless": False}


# ---------------------------------------------------------------------------
# universal models (design 2026-10-13 §4)
# ---------------------------------------------------------------------------

UNIVERSAL = "211·psnr"
LOG_HEADER = "step,wall_time,loss,psnr_stretched,duration_s,combined_loss,is_baseline\n"


def _write_member(directory, *, origin, log_rows=()):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "origin.json").write_text(json.dumps(origin), encoding="utf-8")
    if log_rows:
        (directory / "training_log.csv").write_text(
            LOG_HEADER + "".join(f"{row}\n" for row in log_rows), encoding="utf-8")


LEARNED = {"num_res_blocks": 16, "target_steps": 1_000_000, "batch_size": 4,
           "crops_per_field": 8, "asinh_knees": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
           "learned_output_knee": {"init_e": 10.0, "min_e": 0.1, "max_e": 1000.0},
           "jit_compile": True, "mixed_precision": True, "starless": False}
FIXED = {"num_res_blocks": 32, "target_steps": 70000, "batch_size": 4, "crops_per_field": 8,
         "asinh_knees": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], "output_knee": 10.0}
# 1000/2000 trained (3600 s + 1800 s), a resume baseline at 2000 (no duration),
# a rolled-back window re-trained 2000→3000 (1800 s): every non-baseline row counts.
LOG = ["1000,1.0,0.5,40.0,3600.0,0.3,", "2000,2.0,0.4,41.0,1800.0,0.2,",
       "2000,3.0,,41.0,,0.2,1", "3000,4.0,0.3,42.0,1800.0,0.1,"]


@pytest.fixture
def universe(models):
    """``models`` + a pulled universal model 211 (learned knee), a registered
    universal 212 still being pulled (no checkpoint), and active member 3 that
    is itself a universal model (fixed knee)."""
    ensemble = models["ensemble"]
    _write_member(ensemble / "member_211", origin=LEARNED, log_rows=LOG)
    _write_member(ensemble / "member_3", origin=FIXED, log_rows=LOG[:2])
    _write_member(ensemble / "member_1", origin={"num_res_blocks": 32, "asinh_knee": 10.0})
    models["fingerprints"][UNIVERSAL] = "ckpt-211:10:100"
    models["universal"][:] = [UNIVERSAL, "212·psnr"]
    return models


def test_canonical_universal_specs():
    for alias in ("universal:211", "universal:member_211", "universal:211·psnr",
                  " Universal:member_211 "):
        assert model_specs.canonical_spec(alias) == "universal:member_211"
    assert model_specs.spec_slug("universal:211") == "universal-member_211"
    assert model_specs.spec_slug("universal:211") != model_specs.spec_slug("member:211")
    for bad in ("universal:", "universal:abc", "universal:../x", "universal:2111111"):
        with pytest.raises(ValueError, match="universal"):
            model_specs.canonical_spec(bad)
    with pytest.raises(ValueError, match=r"unknown model spec 'foo'.*universal:<name>"):
        model_specs.canonical_spec("foo")
    assert model_specs.spec_kind("universal:member_211") == "universal"
    assert model_specs.spec_kind("member:member_211") == "member"
    assert model_specs.spec_kind("gate:two") == "gate" and model_specs.spec_kind("mean") == "mean"
    assert model_specs.spec_member_label("universal:211") == UNIVERSAL
    assert model_specs.spec_member_label("member:member_3") == "3·psnr"
    assert model_specs.spec_member_label("production") is None


def test_universal_models_list_last_and_are_no_members(universe):
    specs = model_list.list_specs()
    kinds = [item.kind for item in specs]
    assert kinds == ["production"] + ["member"] * 3 + ["universal"] * 2
    by_spec = {item.spec: item for item in specs}
    model = by_spec["universal:member_211"]
    assert model.kind == "universal" and model.label == "Universal 211"
    assert model.reads == (UNIVERSAL,)
    assert model.available and model.reason is None
    assert model.member_fingerprints == ("ckpt-211:10:100",)
    assert model.fingerprint == checkpoints._hash("universal", UNIVERSAL, "ckpt-211:10:100")
    assert model.fingerprint == checkpoints.spec_fingerprint("universal", UNIVERSAL, "ckpt-211:10:100")
    assert model.fingerprint != checkpoints.spec_fingerprint("member", UNIVERSAL, "ckpt-211:10:100")
    # a universal model is never in the members list
    assert "member:member_211" not in by_spec
    json.dumps(model_list.catalog_payload())


def test_the_panel_lists_production_and_universal_models_from_the_first_model_on(
        universe, monkeypatch):
    """``GET /api/models`` lists production and the universal models /
    milestones numbered PANEL_FIRST_MODEL (257) or later; every spec still
    resolves (``list_specs`` / ``resolve_spec`` are unchanged)."""
    assert model_specs.PANEL_FIRST_MODEL == 257
    payload = model_list.catalog_payload()
    assert "members" not in payload and payload["first_model"] == 257
    assert [row["spec"] for row in payload["models"]] == ["production"]   # 211, 212 predate it
    assert model_list.resolve_spec("universal:211").kind == "universal"
    monkeypatch.setattr(model_specs, "PANEL_FIRST_MODEL", 0)                   # read at call time
    payload = model_list.catalog_payload()
    assert payload["first_model"] == 0
    assert [row["spec"] for row in payload["models"]] == [
        "production", "universal:member_211", "universal:member_212"]    # no members
    json.dumps(payload)
    row = next(item for item in payload["models"] if item["spec"] == "universal:member_211")
    assert row["slug"] == "universal-member_211" and row["n_members"] == 1
    assert [item.spec for item in model_list.panel_specs()] == [row["spec"] for row in payload["models"]]


@pytest.mark.parametrize(("name", "listed"), [
    ("member_257", True), ("257·psnr", True), ("257", True), ("universal:member_300", True),
    ("milestone:member_257@2000000", True), ("member_256", False), ("universal:member_238", False),
    ("milestone:member_227@15000000", False), ("production", False), ("mean", False),
    ("gate:two", False),
])
def test_in_panel_reads_the_model_number(name, listed):
    assert model_specs.in_panel(name) is listed


@pytest.mark.parametrize(("spec", "listed"), [
    ("production", True), ("universal:member_257", True), ("milestone:member_257@200000", True),
    ("universal:member_238", False), ("milestone:member_227@15000000", False),
    ("member:member_257", False), ("gate:spatial_gate_v1", False), ("mean", False), ("rbf", False),
])
def test_is_panel_spec_is_production_or_a_listed_universal_model(spec, listed):
    assert model_specs.is_panel_spec(spec) is listed


def test_a_universal_model_without_a_checkpoint_is_listed_unavailable(universe):
    pulling = model_list.resolve_spec("universal:212")
    assert pulling.kind == "universal" and not pulling.available
    assert "no checkpoint" in pulling.reason and pulling.fingerprint is None
    assert model_list.current_fingerprints()["universal:member_212"] is None


def test_a_universal_model_without_its_recipe_is_unavailable(universe):
    """A checkpoint without ``origin.json`` (a pull mid-way) would load as a
    single-knee model: unavailable until the recipe arrives."""
    (universe["ensemble"] / "member_211" / "origin.json").unlink()
    model = model_list.resolve_spec("universal:211")
    assert not model.available and "origin.json" in model.reason
    assert model.fingerprint is None


def test_universal_details_are_cheap_recipe_and_log_reads(universe):
    details = dict(model_list.resolve_spec("universal:211").details)
    assert details == {
        "universal": True, "class": "universal", "num_res_blocks": 16, "steps": 3000,
        "target_steps": 1_000_000, "batch_size": 4, "crops_per_field": 8,
        "knee": "learned", "output_knee": None, "jit_compile": True,
        "mixed_precision": True, "train_hours": pytest.approx(7200.0 / 3600.0)}
    # an active member that is a universal model: the same details, class member
    member = model_list.resolve_spec("member:member_3")
    assert member.kind == "member"
    assert dict(member.details) == {
        "universal": True, "class": "member", "num_res_blocks": 32, "steps": 2000,
        "target_steps": 70000, "batch_size": 4, "crops_per_field": 8, "knee": "fixed",
        "output_knee": 10.0, "jit_compile": False, "mixed_precision": False,
        "train_hours": pytest.approx(1.5)}
    assert dict(model_list.resolve_spec("member:member_1").details) == {}     # single-knee member
    assert dict(model_list.resolve_spec("member:member_2").details) == {}     # no recipe on disk
    # still being pulled: the full key set, nothing known yet
    pulling = dict(model_list.resolve_spec("universal:212").details)
    assert pulling["universal"] is True and pulling["class"] == "universal"
    assert pulling["steps"] is None and pulling["train_hours"] is None


def test_universal_details_are_cached_until_their_files_change(universe, monkeypatch):
    model_list.list_specs()
    parsed = []
    parse = training_time._train_time_from_rows
    monkeypatch.setattr(training_time, "_train_time_from_rows",
                        lambda rows: parsed.append(1) or parse(rows))
    model_list.list_specs()
    assert not parsed                                                # no re-parse
    log = universe["ensemble"] / "member_211" / "training_log.csv"
    log.write_text(LOG_HEADER + "".join(f"{row}\n" for row in LOG)
                   + "4000,5.0,0.2,43.0,3600.0,0.1,\n", encoding="utf-8")
    details = model_list.resolve_spec("universal:211").details
    assert details["steps"] == 4000 and details["train_hours"] == pytest.approx(3.0)


def test_universal_fingerprint_follows_its_checkpoint(universe):
    before = model_list.resolve_spec("universal:211").fingerprint
    universe["fingerprints"][UNIVERSAL] = "ckpt-212:11:200"
    after = model_list.resolve_spec("universal:211")
    assert after.available and after.fingerprint != before


def test_predict_a_universal_model(universe):
    members = _Members()
    out = prediction.predict(model_list.resolve_spec("universal:211"), members)
    np.testing.assert_allclose(out, members.base * 211.0)
    assert members.calls == [UNIVERSAL]
    with pytest.raises(KeyError, match="unknown model spec"):
        model_list.resolve_spec("universal:999")
    with pytest.raises(ValueError, match="unavailable"):
        prediction.predict(model_list.resolve_spec("universal:212"), members)


def test_member_runner_restores_universal_models_with_explicit_labels(universe, monkeypatch):
    """A universal model loads through ``EnsembleModel(include_universal=True,
    labels=…)``, active members without that flag, and one being pulled is
    never restored."""
    monkeypatch.setattr(_LabelEnsemble, "active", list(LABELS))
    monkeypatch.setattr(_LabelEnsemble, "built", [])
    lr = np.ones((2, 2, 4), np.float32)
    runner = prediction.CheckpointRunner("/nowhere", factory=_LabelEnsemble,
                                     labels=["2·psnr", UNIVERSAL, "212·psnr"])
    np.testing.assert_allclose(runner.predict(lr, UNIVERSAL), 211.0)
    assert _LabelEnsemble.built == [{"starless": False, "labels": ["2·psnr", UNIVERSAL],
                                     "include_universal": True}]
    with pytest.raises(KeyError, match="universal model"):
        runner.predict(lr, "212·psnr")                                 # no checkpoint
    assert len(_LabelEnsemble.built) == 1
    # an active-only runner widens to a universal model on demand
    widened = prediction.CheckpointRunner("/nowhere", factory=_LabelEnsemble, labels=["1·psnr"])
    widened.predict(lr, "1·psnr")
    assert _LabelEnsemble.built[-1] == {"starless": False, "labels": ["1·psnr"]}
    np.testing.assert_allclose(widened.predict(lr, UNIVERSAL), 211.0)
    assert _LabelEnsemble.built[-1] == {"starless": False, "labels": ["1·psnr", UNIVERSAL],
                                        "include_universal": True}


def test_member_runner_never_plans_a_label_twice(universe, monkeypatch):
    """A planned universal model that is not runnable at the first build (its
    checkpoint mid-pull) is left out; once it can run, the rebuild restores it
    ONCE — never ``member_212 is listed twice`` for every later predict."""
    monkeypatch.setattr(_LabelEnsemble, "active", list(LABELS))
    monkeypatch.setattr(_LabelEnsemble, "built", [])
    lr = np.ones((2, 2, 4), np.float32)
    runner = prediction.CheckpointRunner("/nowhere", factory=_LabelEnsemble,
                                     labels=["2·psnr", "212·psnr"])
    np.testing.assert_allclose(runner.predict(lr, "2·psnr"), 2.0)
    assert _LabelEnsemble.built == [{"starless": False, "labels": ["2·psnr"]}]
    with pytest.raises(KeyError):
        runner.predict(lr, "212·psnr")                                 # still being pulled
    # the pull lands: a checkpoint and a STARFULL recipe
    _write_member(universe["ensemble"] / "member_212", origin=LEARNED)
    universe["fingerprints"]["212·psnr"] = "ckpt-212:10:100"
    np.testing.assert_allclose(runner.predict(lr, "212·psnr"), 212.0)
    np.testing.assert_allclose(runner.predict(lr, "2·psnr"), 2.0)
    assert _LabelEnsemble.built[1:] == [{"starless": False, "labels": ["2·psnr", "212·psnr"],
                                         "include_universal": True}]
    assert runner._labels == ["2·psnr", "212·psnr"]


def test_member_runner_restores_each_label_once(monkeypatch):
    """Backstop: duplicates never reach ``EnsembleModel`` whatever the plan holds."""
    monkeypatch.setattr(checkpoints, "active_member_labels", lambda: list(LABELS))
    monkeypatch.setattr(checkpoints, "universal_labels", lambda: [])
    assert prediction.CheckpointRunner._runnable(["1·psnr", "2·psnr", "1·psnr"]) == (
        ["1·psnr", "2·psnr"], set())
