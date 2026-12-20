"""W-SkyResults backend (spec §7.2–7.4 + the phase-3 carry-overs):

* ``POST /api/jwst-euclid/nexus/infer`` takes a tile subset and one model spec;
* catalogue-evaluation objects keep a correct WCS through the canonical crop
  (``enforce_object_sizes`` shifts ``CRPIX`` and nests the 2× grids);
* an object is reused only if the production model made its SR;
* the ``evaluation`` viewer collection centres the movie on ``mean.fits``;
* ``/api/evaluation/*`` reports per-object staleness and answers JSON errors.
"""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.eval import catalog_runner, grouped_runner
from euclid_polish.eval.model_identity import read_model_identity, write_model_identity
from euclid_polish.web import app as web_app
from euclid_polish.web.helpers import viewer_data
from euclid_polish.web.jobs import REGISTRY
from euclid_polish.web.routes import evaluation as evaluation_routes
from euclid_polish.web.routes import jwst_euclid as jwst_routes
from tests import _real_fixtures as fx
from tests._production_fixtures import FakeProductionModel


def _wait(job_id: str, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = REGISTRY.get(job_id)
        if job is not None and job.status != "running":
            return job.to_dict()
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


# ---------------------------------------------------------------------------
# POST /api/jwst-euclid/nexus/infer — tile subset + model spec
# ---------------------------------------------------------------------------

@pytest.fixture
def nexus(tmp_path, monkeypatch):
    fx.point_store(tmp_path, monkeypatch)
    fx.stub_regime(tmp_path, monkeypatch)
    field = fx.make_nexus_field(n_tiles=2)
    calls: list[tuple[str, dict]] = []

    def fake_run(identifier, **kwargs):
        calls.append((identifier, kwargs))
        return {"ok": True}

    monkeypatch.setattr(jwst_routes, "run_starfull_nexus_field_inference", fake_run)
    app = web_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield {"client": client, "field": field, "calls": calls}


def test_nexus_infer_passes_tile_subset_and_spec(nexus):
    response = nexus["client"].post("/api/jwst-euclid/nexus/infer", data={
        "field_id": nexus["field"], "tiles": "f200w-0001, 0", "spec": "member:2"})
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["ok"] is True and body["spec"] == "member:member_2"
    assert body["tiles"] == ["f200w-0001", "0"]
    job = _wait(body["job_id"])
    assert job["kind"] == "nexus-inference"
    identifier, kwargs = nexus["calls"][0]
    assert identifier == nexus["field"]
    assert kwargs["tiles"] == ["f200w-0001", "0"]
    assert kwargs["spec"] == "member:member_2"


def test_nexus_infer_defaults_to_production_on_every_tile(nexus):
    response = nexus["client"].post("/api/jwst-euclid/nexus/infer",
                                    data={"field_id": nexus["field"]})
    assert response.status_code == 200, response.get_json()
    _wait(response.get_json()["job_id"])
    _identifier, kwargs = nexus["calls"][0]
    assert kwargs["tiles"] is None
    assert kwargs["spec"] == "production"


@pytest.mark.parametrize(("form", "needle"), [
    ({"spec": "gate:../evil"}, "gate spec"),
    ({"spec": "wizard"}, "unknown model spec"),
    ({"spec": "mean,production"}, "one model spec"),
    ({"spec": "gate:nosuch"}, "gate:nosuch"),
    ({"tiles": "f200w-9999"}, "unknown NEXUS tile"),
])
def test_nexus_infer_rejects_bad_tiles_or_spec(nexus, form, needle):
    response = nexus["client"].post("/api/jwst-euclid/nexus/infer",
                                    data={"field_id": nexus["field"], **form})
    assert response.status_code == 400
    body = response.get_json()
    assert body["ok"] is False and needle in body["error"]
    assert nexus["calls"] == []


def test_nexus_infer_unknown_field_is_404(nexus):
    response = nexus["client"].post("/api/jwst-euclid/nexus/infer",
                                    data={"field_id": "nope"})
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# enforce_object_sizes — WCS-correct, nested crops
# ---------------------------------------------------------------------------

def _write(path, cube, header=None):
    fits.PrimaryHDU(np.asarray(cube, np.float32), header=header).writeto(path, overwrite=True)


def _sky(path, x, y):
    """RA/Dec of 0-based pixel (x, y) of a FITS file's celestial WCS."""
    with fits.open(path) as hdul:
        wcs = WCS(hdul[0].header).celestial
    ra, dec = wcs.all_pix2world([[x, y]], 0)[0]
    return float(ra), float(dec)


@pytest.mark.parametrize("lr_side", [55, 54, 57])
def test_enforce_object_sizes_keeps_the_sky_under_every_pixel(tmp_path, lr_side):
    lr_header = fx.wcs_header(150.0, 2.0, 0.1, (lr_side, lr_side), bunit="electron")
    sr_header = fx.wcs_header(150.0, 2.0, 0.05, (2 * lr_side, 2 * lr_side), bunit="electron")
    _write(tmp_path / "original_stack.fits", np.zeros((4, lr_side, lr_side)), lr_header)
    _write(tmp_path / "SR.fits", np.zeros((4, 2 * lr_side, 2 * lr_side)), sr_header)
    lr_before = _sky(tmp_path / "original_stack.fits", 5.0, 7.0)
    sr_before = _sky(tmp_path / "SR.fits", 12.0, 16.0)

    assert catalog_runner.enforce_object_sizes(str(tmp_path)) is True

    off = (lr_side - catalog_runner.EVAL_LR_SIZE) // 2
    lr_after = _sky(tmp_path / "original_stack.fits", 5.0 - off, 7.0 - off)
    sr_after = _sky(tmp_path / "SR.fits", 12.0 - 2 * off, 16.0 - 2 * off)
    assert lr_after == pytest.approx(lr_before, abs=1e-10)
    assert sr_after == pytest.approx(sr_before, abs=1e-10)
    for name, side in (("original_stack.fits", catalog_runner.EVAL_LR_SIZE),
                       ("SR.fits", catalog_runner.EVAL_HR_SIZE)):
        with fits.open(tmp_path / name) as hdul:
            assert hdul[0].data.shape[-2:] == (side, side), name


def test_enforce_object_sizes_nests_the_sr_crop_in_the_lr_crop(tmp_path):
    """An even LR side (54 → 53: offset 0) must not shift the 2× grid by one SR
    pixel (108 → 106 centre-crops at 1): the SR stamp stays exactly 2× the LR
    stamp, so SR pixel (2i, 2j)'s corner is LR pixel (i, j)'s corner."""
    lr = np.arange(54 * 54, dtype=np.float32).reshape(1, 54, 54)
    sr = np.kron(lr, np.ones((1, 2, 2), np.float32))
    _write(tmp_path / "original_stack.fits", lr)
    _write(tmp_path / "SR.fits", sr)
    assert catalog_runner.enforce_object_sizes(str(tmp_path)) is True
    with fits.open(tmp_path / "original_stack.fits") as hdul:
        lr_c = np.asarray(hdul[0].data)
    with fits.open(tmp_path / "SR.fits") as hdul:
        sr_c = np.asarray(hdul[0].data)
    np.testing.assert_array_equal(sr_c[0, ::2, ::2], lr_c[0, :, :])


# ---------------------------------------------------------------------------
# Reuse of objects by the model behind their SR
# ---------------------------------------------------------------------------

def test_eval_catalog_object_records_the_model_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog_runner, "reconstruct_cutout_at", lambda _model, _ra, _dec, _size, out_dir, **_kw: (
        os.makedirs(out_dir), {"metrics": {"lr_total_e": 1.0, "sr_total_e": 1.0, "flux_ratio_sr_over_lr": 1.0}})[1])
    model = FakeProductionModel()
    rec = catalog_runner.eval_catalog_object(
        model, {"id": "a0", "ra": 1.0, "dec": 2.0, "grade": "A"}, str(tmp_path), cutout_size=55,
        asinh_scale=None, checkpoint="")
    assert rec["ok"] is True
    assert read_model_identity(str(tmp_path / "a0")) == model.identity


def test_the_grouped_run_repeats_only_the_objects_of_another_model(tmp_path, monkeypatch):
    catalog = tmp_path / "lenses.csv"
    catalog.write_text("id,ra,dec,grade\na0,1.0,2.0,A\nb0,3.0,4.0,B\n")
    out = tmp_path / "run"
    current = FakeProductionModel()
    for oid, model in (("a0", current), ("b0", FakeProductionModel(fingerprint="ckpt-4:1:1"))):
        (out / oid).mkdir(parents=True)
        _write(out / oid / "original_stack.fits", np.ones((4, 53, 53)))
        _write(out / oid / "SR.fits", np.ones((4, 106, 106)))
        write_model_identity(str(out / oid), model.identity)
    ran = []

    def fake_eval(_model, obj, _out_dir, **_kw):
        ran.append(obj["id"])
        return {"ok": False, "error": "stub"}

    monkeypatch.setattr(catalog_runner, "eval_catalog_object", fake_eval)
    monkeypatch.setattr(grouped_runner, "current_eval_identity", lambda _base: current.identity)
    monkeypatch.setattr(grouped_runner, "load_production_model", lambda *a, **k: current)
    grouped_runner.run_grouped_analysis(
        str(out), n=1, catalog_path=str(catalog), include_synthetic=False,
        include_galaxies=False, log=lambda m: None)
    assert ran == ["b0"]


# ---------------------------------------------------------------------------
# mean.fits + the evaluation viewer collection
# ---------------------------------------------------------------------------

def _eval_store(root, *, with_mean: bool):
    for sub in ("o_mean", "o_old"):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        header = fx.wcs_header(150.0, 2.0, 0.1, (8, 8), bunit="electron")
        _write(d / "original_stack.fits", np.ones((4, 8, 8)), header)
        _write(d / "SR.fits", np.full((4, 16, 16), 2.0))
        _write(d / "pca0.fits", np.zeros((4, 16, 16)))
        (d / "disagreement.json").write_text(json.dumps({"pca_n": 1, "pca_amps": [1.0]}))
    if with_mean:
        _write(root / "o_mean" / "mean.fits", np.full((4, 16, 16), 3.0))
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "ra", "dec", "grade", "ok", "out_subdir"])
        writer.writeheader()
        writer.writerow({"id": "o_mean", "ra": 150.0, "dec": 2.0, "grade": "A", "ok": "True",
                         "out_subdir": "o_mean"})
        writer.writerow({"id": "o_old", "ra": 150.0, "dec": 2.0, "grade": "B", "ok": "True",
                         "out_subdir": "o_old"})


def test_evaluation_collection_centres_the_movie_on_the_member_mean(tmp_path, monkeypatch):
    root = tmp_path / "eval_results"
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(root))
    _eval_store(root, with_mean=True)
    meta = viewer_data.get_meta("evaluation", {})
    assert meta["morph_base_tier"] == "mean"
    assert "mean" in [t["key"] for t in meta["tiers"]]
    by_id = {o["id"]: o for o in meta["objects"]}
    assert "mean" in by_id["o_mean"]["tiers"] and "mean" not in by_id["o_old"]["tiers"]
    cube, info = viewer_data.get_cube("evaluation", 0, "mean", {})
    assert float(cube.mean()) == pytest.approx(3.0)
    assert info["wcs"]["CD1_1"] == pytest.approx(-0.05 / 3600)
    # An object written before the mean was persisted centres on its SR.
    cube, info = viewer_data.get_cube("evaluation", 1, "mean", {})
    assert float(cube.mean()) == pytest.approx(2.0)
    assert "SR" in info["label"]


def test_evaluation_collection_without_any_mean_keeps_sr_centre(tmp_path, monkeypatch):
    root = tmp_path / "eval_results"
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(root))
    _eval_store(root, with_mean=False)
    meta = viewer_data.get_meta("evaluation", {})
    assert "morph_base_tier" not in meta
    assert "mean" not in [t["key"] for t in meta["tiers"]]


# ---------------------------------------------------------------------------
# /api/evaluation — staleness per object, the object card, JSON errors
# ---------------------------------------------------------------------------

@pytest.fixture
def evalapi(tmp_path, monkeypatch):
    root = tmp_path / "eval_results"
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(root))
    _eval_store(root, with_mean=True)
    ident = FakeProductionModel().identity
    write_model_identity(str(root / "o_mean"), ident)
    (root / "o_old" / "members.json").write_text(json.dumps({"member_labels": ["105·psnr"]}))
    monkeypatch.setattr(evaluation_routes, "current_eval_identity", lambda: ident)
    app = web_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield {"client": client, "root": root, "identity": ident}


def test_runs_rows_carry_model_state_field_and_viewer_id(evalapi):
    body = evalapi["client"].get("/api/evaluation/runs").get_json()
    rows = {r["id"]: r for r in body["rows"]}
    assert rows["o_mean"]["state"] == "current"
    assert rows["o_old"]["state"] == "stale"
    assert "production changed" in rows["o_old"]["state_reason"]
    assert rows["o_mean"]["viewer_id"] == "o_mean"
    assert rows["o_mean"]["field"] in ("EDF-N", "EDF-S", "EDF-F", "LDN1641", None)
    assert body["counts"] == {"current": 1, "stale": 1, "unknown": 0}
    assert body["current"]["combiner_kind"] == "universal"
    assert body["current"]["n_members"] == 1
    assert body["groups"] == {"A": 1, "B": 1}


def test_viewer_id_is_the_evaluation_viewer_object_id(evalapi):
    """A manifest id sanitised into its out_subdir: the row's viewer_id and the
    evaluation collection's object id are both the subdir (the table row and
    the viewer key on the same field)."""
    root = evalapi["root"]
    with (root / "manifest.csv").open("a", newline="") as handle:
        csv.writer(handle).writerow(["lens A/1", 150.0, 2.0, "A", "True", "o_old"])
    rows = evalapi["client"].get("/api/evaluation/runs").get_json()["rows"]
    row = next(r for r in rows if r["id"] == "lens A/1")
    meta = viewer_data.get_meta("evaluation", {})
    ids = [o["id"] for o in meta["objects"]]
    assert row["viewer_id"] == "o_old"
    assert row["viewer_id"] in ids and "lens A/1" not in ids


def test_object_card_shows_provenance(evalapi):
    body = evalapi["client"].get("/api/evaluation/objects/o_mean").get_json()
    assert body["id"] == "o_mean" and body["state"] == "current"
    names = {f["name"] for f in body["files"]}
    assert {"original_stack.fits", "SR.fits", "mean.fits", "members.json"} <= names
    assert body["members"]["combiner_kind"] == "universal"
    assert body["disagreement"]["pca_n"] == 1
    assert body["realtile"] == "eval/o_mean"
    assert body["downloads"]["SR"] == "/eval-files/o_mean/SR.fits"


def test_evaluation_errors_are_json(evalapi):
    missing = evalapi["client"].get("/api/evaluation/objects/nope")
    assert missing.status_code == 404 and "nope" in missing.get_json()["error"]
    bad = evalapi["client"].get("/api/evaluation/runs", query_string={"run": "../x"})
    assert bad.status_code == 400 and bad.get_json()["error"]
    escape = evalapi["client"].get("/api/evaluation/objects/..%2F..%2Fetc")
    assert escape.status_code in (400, 404) and escape.get_json()["error"]
