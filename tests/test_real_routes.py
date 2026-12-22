"""HTTP surface of contract C9 (plan WP-B2 T2/T3/T5/T6/T8): ``/api/real/*``,
``/api/models``, ``/api/experiments`` and the ``real`` viewer collection —
JSON errors, local jobs, 2-D ``image.fits`` slices and per-tier WCS."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish_lab.catalog import q1_cutouts
from euclid_polish_lab.eval import tile_experiments
from euclid_polish_lab.eval.jwst_fields import inference, nexus_mosaics
from euclid_polish_lab.eval.real_tiles import cached_tiles, listing, nexus
from euclid_polish_lab.eval.stored_models import model_list, output_store, prediction
from euclid_polish_lab.io import disk
from euclid_polish_lab.web import app as web_app
from euclid_polish_lab.web import remote
from euclid_polish_lab.web.helpers import panel, tile_download
from euclid_polish_lab.web.viewer import model_names, real_tiles
from tests import _real_fixtures as fx
from tests._stand_ins import wait_for_job

TOL_DEG = 1e-9


@pytest.fixture
def world(tmp_path, monkeypatch):
    store = fx.point_store(tmp_path, monkeypatch)
    fx.stub_models(tmp_path, monkeypatch)
    fx.make_nexus_field(n_tiles=2)
    runner = fx.StubRunner()
    monkeypatch.setattr(prediction, "CheckpointRunner", lambda *a, **k: runner)
    return {**store, "runner": runner}


@pytest.fixture
def client(world):
    app = web_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _run_experiment(client, tiles="nexus/f200w-0000", models="production,member:member_01"):
    response = client.post("/api/experiments", data={"tiles": tiles, "models": models})
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    job = wait_for_job(payload["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["kind"] == "real-experiment"
    return payload, job


def test_sources_list_and_card(client):
    sources = client.get("/api/real/sources").get_json()["sources"]
    nexus = next(item for item in sources if item["id"] == "nexus")
    assert nexus["count"] == 2 and nexus["has_jwst"] and nexus["ready"]
    listed = client.get("/api/real/nexus").get_json()
    assert listed["count"] == 2
    row = listed["tiles"][0]
    assert row["ref"] == "nexus/f200w-0000" and row["production_state"] == "missing"
    assert row["models"] == {} and row["tiers"] == ["lr", "jwst"]
    card = client.get("/api/real/nexus/f200w-0000").get_json()
    assert card["q1_tile"]["tile"] == "102158584"
    assert card["viewer"] == {"collection": "real", "params": {"source": "nexus"},
                              "id": "f200w-0000"}
    assert "production" in card["runnable_models"]
    assert set(card["image_urls"]) == {"lr", "jwst"}
    # "Open in Files": the tile's LR FITS as a path Files (/api/inspect) accepts
    lr = card["files"]["lr"]
    assert lr.endswith(".fits")
    assert client.get("/api/inspect", query_string={"fits": lr}).status_code == 200


def test_catalogue_object_card_opens_its_lr_and_sr_in_files(client):
    """A catalogue object's SR is the evaluation's own SR.fits (no model
    identity, so not a tier): the card still lists it for "Open in Files"."""
    sub = fx.make_eval_store()
    root = Path(Config.EVAL_RESULTS_DIR) / sub
    fits.PrimaryHDU(np.zeros((4, 20, 20), np.float32)).writeto(root / "SR.fits")
    card = client.get(f"/api/real/eval/{sub}").get_json()
    assert set(card["files"]) == {"lr", "sr"}
    assert card["files"]["sr"].endswith("SR.fits")
    for path in card["files"].values():
        assert client.get("/api/inspect", query_string={"fits": path}).status_code == 200


@pytest.mark.parametrize("path,status", [
    ("/api/real/mars", 404),
    ("/api/real/nexus/f200w-9999", 404),
    ("/api/real/nexus/f200w-0000/nothing-here", 404),
    ("/api/experiments/20260926-000000-abcdef", 404),
])
def test_errors_are_json(client, path, status):
    response = client.get(path)
    assert response.status_code == status
    assert response.is_json and response.get_json()["error"]


def test_models_payload(client):
    """The panel lists production and the universal models from
    PANEL_FIRST_MODEL on; members still resolve."""
    payload = client.get("/api/models").get_json()
    assert payload["regime"] == "starfull" and "members" not in payload
    assert payload["first_model"] == panel.PANEL_FIRST_MODEL
    specs = {item["spec"]: item for item in payload["models"]}
    assert list(specs) == ["production"]
    assert specs["production"]["available"] and specs["production"]["members"] == [fx.PRODUCTION]
    assert model_list.resolve_spec("member:member_01").available


def test_experiment_job_record_and_card(client, world):
    payload, job = _run_experiment(client, models="production,member:2")
    assert payload["models"] == ["production", "member:member_02"]
    assert job["result"]["experiment_id"] == payload["experiment_id"]
    record = client.get(f"/api/experiments/{payload['experiment_id']}").get_json()
    assert record["status"] == "done" and record["job_id"] == payload["job_id"]
    vis = record["results"]["nexus/f200w-0000"]["member:member_02"]["metrics"]["per_band"]["VIS"]
    assert vis["flux_ratio"] == pytest.approx(2.0, rel=1e-5)
    listed = client.get("/api/experiments").get_json()["experiments"]
    assert listed[0]["id"] == payload["experiment_id"]
    card = client.get("/api/real/nexus/f200w-0000").get_json()
    assert card["models"]["production"]["state"] == "current"
    assert card["models"]["production"]["metrics"]["summary"]["n_peaks"] >= 1
    # the card lists only the models the panel lists (a member's output stays on disk)
    assert list(card["models"]) == ["production"] and "m:member:member_02" not in card["files"]
    assert card["runnable_models"] == ["production"]
    assert card["experiments"] == [payload["experiment_id"]]
    row = client.get("/api/real/nexus").get_json()["tiles"][0]
    assert list(row["models"]) == ["production"]
    assert row["models"]["production"]["state"] == "current"
    # the listing carries each scored output's per-band SR/LR flux ratio
    # (Sky › Targets sorts and plots it without opening every card)
    assert row["models"]["production"]["flux_ratio"]["VIS"] == pytest.approx(50.0, rel=1e-5)
    assert set(row["models"]["production"]["flux_ratio"]) == {"VIS", "Y_E", "J_E", "H_E"}
    output = card["files"]["m:production"]
    assert output.endswith(".fits")
    assert client.get("/api/inspect", query_string={"fits": output}).status_code == 200


@pytest.mark.parametrize("data,status", [
    ({"tiles": "", "models": "production"}, 400),
    ({"tiles": "nexus/f200w-0000", "models": "bogus"}, 400),
    ({"tiles": "nexus/f200w-0000", "models": "rbf"}, 400),                # no network
    ({"tiles": "nexus/f200w-0000", "models": "mean"}, 400),
    ({"tiles": "nexus/f200w-0099", "models": "production"}, 404),
    ({"tiles": "mars/1", "models": "production"}, 404),
])
def test_experiment_request_validation(client, data, status):
    response = client.post("/api/experiments", data=data)
    assert response.status_code == status
    assert response.get_json()["ok"] is False


def test_image_fits_slices_carry_their_wcs(client, world):
    _run_experiment(client, models="member:1")
    lr = client.get("/api/real/nexus/f200w-0000/image.fits?tier=lr&band=J_E")
    assert lr.status_code == 200 and lr.mimetype == "application/fits"
    with fits.open(io.BytesIO(lr.data)) as hdul:
        lr_data, lr_header = hdul[0].data, hdul[0].header
    assert lr_data.shape == (40, 40) and lr_header["BUNIT"] == "electron"
    tile = listing.get_tile("nexus", "f200w-0000")
    np.testing.assert_allclose(lr_data, tile.lr_e[..., 2])
    source = WCS(tile.wcs_header).pixel_to_world_values(0, 0)
    served = WCS(lr_header).pixel_to_world_values(0, 0)
    assert abs(float(served[0]) - float(source[0])) < TOL_DEG
    sr = client.get("/api/real/nexus/f200w-0000/image.fits?tier=m:member:1&band=VIS")
    with fits.open(io.BytesIO(sr.data)) as hdul:
        sr_data, sr_header = hdul[0].data, hdul[0].header
    assert sr_data.shape == (80, 80)
    # SR pixel (0, 0) centre = LR pixel (-0.25, -0.25)
    expected = WCS(tile.wcs_header).pixel_to_world_values(-0.25, -0.25)
    got = WCS(sr_header).pixel_to_world_values(0, 0)
    assert abs(float(got[0]) - float(expected[0])) < TOL_DEG
    assert abs(float(got[1]) - float(expected[1])) < TOL_DEG
    jwst = client.get("/api/real/nexus/f200w-0000/image.fits?tier=jwst")
    with fits.open(io.BytesIO(jwst.data)) as hdul:
        assert hdul[0].header["BUNIT"] == "MJy/sr" and hdul[0].data.shape == (133, 133)
    assert client.get("/api/real/nexus/f200w-0000/image.fits?tier=lr&band=K").status_code == 400
    assert client.get("/api/real/nexus/f200w-0000/image.fits?tier=zz").status_code == 400
    missing = client.get("/api/real/nexus/f200w-0000/image.fits?tier=m:production")
    assert missing.status_code == 404 and "has not been run" in missing.get_json()["error"]


def test_real_viewer_collection(client, world):
    _run_experiment(client, models="production,member:2")
    meta = client.get("/viewer/meta/real?source=nexus").get_json()
    assert meta["collection"] == "real" and meta["count"] == 2
    # default tiers: only the specs the panel lists (members stay on ?models=)
    assert [tier["key"] for tier in meta["tiers"]] == ["lr", "jwst", "m:production"]
    assert meta["tiers"][1]["label"] == "JWST · the filter matched to the shown band (native)"
    first, second = meta["objects"]
    assert first["id"] == "f200w-0000" and "m:production" in first["tiers"]
    assert first["model_states"] == {"production": "current"}
    assert "m:production" not in second["tiers"]
    lr = client.get("/viewer/cube/real/0?source=nexus&tier=lr")
    assert lr.status_code == 200 and lr.headers["X-Cube-Unit"] == "e-"
    lr_wcs = fx.served_wcs(lr.headers["X-Cube-WCS"])
    member = client.get("/viewer/meta/real?source=nexus&models=member:2").get_json()
    assert [t["key"] for t in member["tiers"]][2:] == ["m:member:member_02"]
    sr = client.get("/viewer/cube/real?source=nexus&tier=m:production&id=f200w-0000")
    assert sr.status_code == 200 and sr.headers["X-Cube-Index"] == "0"
    sr_wcs = fx.served_wcs(sr.headers["X-Cube-WCS"])
    expected = lr_wcs.pixel_to_world_values(-0.25, -0.25)
    got = sr_wcs.pixel_to_world_values(0, 0)
    assert abs(float(got[0]) - float(expected[0])) < TOL_DEG
    jwst = client.get("/viewer/cube/real/0?source=nexus&tier=jwst")
    assert jwst.headers["X-Cube-Unit"] == "MJy/sr"
    explicit = client.get("/viewer/meta/real?source=nexus&models=production,member:1").get_json()
    assert [t["key"] for t in explicit["tiers"]][2:] == ["m:production", "m:member:member_01"]
    assert client.get("/viewer/cube/real/1?source=nexus&tier=m:production").status_code == 404
    assert client.get("/viewer/meta/real?source=mars").status_code == 404
    assert client.get("/viewer/meta/real?source=nexus&models=bogus").status_code == 400
    assert client.get("/viewer/cube/real/9?source=nexus&tier=lr").status_code == 404


def test_cache_tile_endpoint(client, world, monkeypatch):
    assert client.post("/api/real/tiles", data={"ra": "x", "dec": "1"}).status_code == 400
    assert client.post("/api/real/tiles", data={"ra": "400", "dec": "1"}).status_code == 400
    outside = client.post("/api/real/tiles", data={"ra": "150.1", "dec": "2.2"})
    assert outside.status_code == 400 and outside.get_json()["code"] == "outside_q1"
    assert client.post("/api/real/tiles", data={"ra": "268.4", "dec": "65.2",
                                                "run": "bogus"}).status_code == 400
    # inside Q1 but only in a tile measured as unobserved (102018211, EDF-S)
    empty = client.post("/api/real/tiles", data={"ra": "57.9990518", "dec": "-51.4999861"})
    assert empty.status_code == 400 and empty.get_json()["code"] == "unobserved_q1"
    assert empty.get_json()["tile"] == "102018211"
    monkeypatch.setattr(q1_cutouts, "fetch_q1_cutout", fx.fake_cutout_writer())
    response = client.post("/api/real/tiles", data={"ra": str(fx.NEXUS_RA),
                                                    "dec": str(fx.NEXUS_DEC), "run": "production"})
    payload = response.get_json()
    assert response.status_code == 200 and payload["ref"].startswith("tile/")
    job = wait_for_job(payload["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["kind"] == "real-tile"
    assert job["result"]["tile"] == payload["id"]
    assert job["result"]["experiment"]["experiment_id"] == payload["experiment_id"]
    tiles = client.get("/api/real/tile").get_json()["tiles"]
    assert [row["id"] for row in tiles] == [payload["id"]]
    assert tiles[0]["models"]["production"]["state"] == "current"
    deleted = client.post(f"/api/real/tile/{payload['id']}/delete-outputs").get_json()
    assert deleted["ok"] and deleted["removed_count"] > 0
    assert client.get("/api/real/tile").get_json()["tiles"][0]["models"] == {}


def test_every_new_endpoint_works_offline(client, monkeypatch):
    monkeypatch.setattr(remote.STATE, "ssh", None)
    for path in ("/api/real/sources", "/api/real/nexus", "/api/real/nexus/f200w-0000",
                 "/api/models", "/api/experiments", "/api/sky/layers",
                 "/api/sky/at?ra=268.4625&dec=65.19917"):
        response = client.get(path)
        assert response.status_code == 200, (path, response.get_json())
        json.dumps(response.get_json())


def _sr_matches_lr_grid(lr_header: fits.Header, sr_header: fits.Header) -> None:
    """LR pixel centre (x, y) == SR pixel (2x + 0.5, 2y + 0.5) on the sky."""
    wl, ws = WCS(lr_header).celestial, WCS(sr_header).celestial
    for x, y in [(0.0, 0.0), (10.0, 3.0), (39.0, 39.0)]:
        a = wl.pixel_to_world_values(x, y)
        b = ws.pixel_to_world_values(2 * x + 0.5, 2 * y + 0.5)
        assert abs(float(a[0]) - float(b[0])) < TOL_DEG
        assert abs(float(a[1]) - float(b[1])) < TOL_DEG


def test_an_sr_without_stored_metrics_takes_them_from_the_comparison_that_scored_it(client, world):
    """A NEXUS field SR carries no metrics of its own. Once a comparison has
    scored that output, the card and the listing show its numbers, also after
    the comparison's stored copy is gone; a record of another checkpoint does not count."""
    field = nexus_mosaics.nexus_field_id("F200W")
    inference.run_starfull_nexus_field_inference(field, tiles=["f200w-0000"], runner=world["runner"])
    listing.invalidate()
    assert client.get("/api/real/nexus/f200w-0000").get_json()["models"]["production"]["metrics"] == {}
    payload, _job = _run_experiment(client, models="production")
    output_store.delete_outputs("nexus", "f200w-0000", ["production"])
    production = client.get("/api/real/nexus/f200w-0000").get_json()["models"]["production"]
    assert production["legacy"] is True
    assert production["metrics"]["summary"]["n_peaks"] >= 1
    row = client.get("/api/real/nexus").get_json()["tiles"][0]["models"]["production"]
    assert row["summary"] == production["metrics"]["summary"]
    assert row["flux_ratio"]["VIS"] == pytest.approx(production["metrics"]["per_band"]["VIS"]["flux_ratio"])

    path = tile_experiments.records_root() / f"{payload['experiment_id']}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["results"]["nexus/f200w-0000"]["production"]["fingerprint"] = "0" * 16
    path.write_text(json.dumps(record), encoding="utf-8")
    assert client.get("/api/real/nexus/f200w-0000").get_json()["models"]["production"]["metrics"] == {}
    assert client.get("/api/real/nexus").get_json()["tiles"][0]["models"]["production"]["summary"] is None


def test_nexus_field_production_inference_is_served_by_the_real_api(client, world):
    """The whole-field NEXUS path writes the legacy per-tile SR only; the C9
    API must still list it, serve it as ``m:production`` and call it current."""
    field = nexus_mosaics.nexus_field_id("F200W")
    inference.run_starfull_nexus_field_inference(field, tiles=["f200w-0000"],
                                                   runner=world["runner"])
    listing.invalidate()
    card = client.get("/api/real/nexus/f200w-0000").get_json()
    assert card["production_state"] == "current"
    production = card["models"]["production"]
    assert production["state"] == "current" and production["legacy"] is True
    assert production["origin"] == "nexus-field"
    assert "m:production" in card["image_urls"]
    lr = client.get("/api/real/nexus/f200w-0000/image.fits?tier=lr&band=VIS")
    sr = client.get("/api/real/nexus/f200w-0000/image.fits?tier=m:production&band=H_E")
    assert sr.status_code == 200, sr.get_json()
    with fits.open(io.BytesIO(sr.data)) as hdul:
        assert hdul[0].data.shape == (80, 80)
        sr_header = hdul[0].header
    _sr_matches_lr_grid(fits.getheader(io.BytesIO(lr.data)), sr_header)
    listed = client.get("/api/real/nexus").get_json()["tiles"]
    assert [row["production_state"] for row in listed] == ["current", "missing"]
    meta = client.get("/viewer/meta/real?source=nexus").get_json()
    assert "m:production" in [tier["key"] for tier in meta["tiers"]]
    first = meta["objects"][0]
    assert "m:production" in first["tiers"] and first["model_states"]["production"] == "current"
    assert first["legacy_models"] == ["production"]
    cube = client.get("/viewer/cube/real/0?source=nexus&tier=m:production")
    assert cube.status_code == 200 and cube.headers["X-Cube-Unit"] == "e-"
    _sr_matches_lr_grid(fits.getheader(io.BytesIO(lr.data)),
                        fits.Header(json.loads(cube.headers["X-Cube-WCS"])))
    layer = client.get("/api/sky/layer/nexus-tiles").get_json()
    assert {f["id"]: f["props"]["state"] for f in layer["features"]} == {
        "f200w-0000": "current", "f200w-0001": "missing"}
    # an experiment reuses the current legacy SR (no member run) and scores it
    world["runner"].calls.clear()
    payload, _job = _run_experiment(client, models="production")
    assert world["runner"].calls == []
    record = client.get(f"/api/experiments/{payload['experiment_id']}").get_json()
    assert record["results"]["nexus/f200w-0000"]["production"]["state"] == "reused"


def test_legacy_sr_wcs_comes_from_the_lr_grid_not_the_old_file(client, world):
    """Pre-fix NEXUS SR files carry CRPIX = 2c − 1; the served WCS is always
    the LR WCS ×2 (CRPIX = 2c − 0.5)."""
    field = nexus_mosaics.nexus_field_id("F200W")
    directory = nexus.nexus_field_root() / field
    manifest = json.loads((directory / "manifest.json").read_text())
    tile = manifest["tiles"][1]
    lr_header = fits.getheader(directory / tile["lr_file"])
    bad = fits.Header()
    for key in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2"):
        bad[key] = lr_header[key]
    bad["CRPIX1"], bad["CRPIX2"] = 2 * lr_header["CRPIX1"] - 1, 2 * lr_header["CRPIX2"] - 1
    bad["CD1_1"], bad["CD2_2"] = lr_header["CD1_1"] / 2, lr_header["CD2_2"] / 2
    bad["CD1_2"] = bad["CD2_1"] = 0.0
    fits.PrimaryHDU(np.ones((4, 80, 80), np.float32), header=bad).writeto(
        directory / "tiles" / "starfull_combiner_0001.fits")
    tile["inference"] = {"combiner_kind": "raw_incremental_minmeanmax_rbf",
                         "combiner_fingerprint": "old", "member_labels": fx.LABELS,
                         "member_fingerprints": ["a", "b", "c"],
                         "files": {"lr": tile["lr_file"],
                                   "starfull": "tiles/starfull_combiner_0001.fits"}}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    listing.invalidate()
    card = client.get("/api/real/nexus/f200w-0001").get_json()
    assert card["production_state"] == "stale"            # an older production SR
    assert "rbf" not in card["models"]                     # not a model the panel lists
    sr = client.get("/api/real/nexus/f200w-0001/image.fits?tier=m:rbf&band=VIS")
    assert sr.status_code == 200, sr.get_json()
    _sr_matches_lr_grid(lr_header, fits.getheader(io.BytesIO(sr.data)))


def test_pair_inference_outputs_are_served_and_tracked(client, world):
    pair = fx.make_pair()
    listing.invalidate()
    before = client.get(f"/api/real/pair/{pair}").get_json()
    assert before["production_state"] == "missing" and before["model_ready"]
    inference.run_starfull_pair_inference(pair, runner=world["runner"])
    inference.run_starfull_pair_inference(pair, spec="member:2", runner=world["runner"])
    listing.invalidate()
    card = client.get(f"/api/real/pair/{pair}").get_json()
    assert card["production_state"] == "current"
    assert card["legacy"]["spec"] == "production" and card["legacy"]["identity"]
    # a member's output stays served by its tier, but the card lists the panel's models
    assert {spec: m["state"] for spec, m in card["models"].items()} == {"production": "current"}
    image = client.get(f"/api/real/pair/{pair}/image.fits?tier=m:member:2&band=VIS")
    assert image.status_code == 200
    with fits.open(io.BytesIO(image.data)) as hdul:
        assert hdul[0].data.shape == (60, 60)


def test_saved_combinations_of_networks_still_open(client):
    """An output of a mean, an RBF or a gate, which nothing can run any more, opens by its name."""
    for number, spec in enumerate(("mean", "rbf", "gate:two"), start=1):
        saved = fx.save_combination("nexus", "f200w-0000", spec, float(number))
        image = client.get(f"/api/real/nexus/f200w-0000/image.fits?tier=m:{spec}&band=VIS")
        assert image.status_code == 200, image.get_json()
        with fits.open(io.BytesIO(image.data)) as hdul:
            np.testing.assert_array_equal(hdul[0].data, saved[..., 0])
        meta = client.get(f"/viewer/meta/real?source=nexus&models={spec}").get_json()
        tier = meta["tiers"][-1]
        assert tier["key"] == f"m:{spec}" and not tier["available"]
        cube = client.get(f"/viewer/cube/real/0?source=nexus&tier=m:{spec}")
        assert cube.status_code == 200 and cube.headers["X-Cube-Unit"] == "e-"
    card = client.get("/api/real/nexus/f200w-0000").get_json()
    assert card["models"] == {} and card["production_state"] == "missing"


def test_poster_target_is_one_row_whatever_runs_were_saved(client, world):
    fx.make_poster(world["poster"])
    fx.make_poster(world["poster"], run="combiner")       # an old run's SR: not a row, not a tier
    listing.invalidate()
    listed = client.get("/api/real/poster").get_json()
    assert [tile["ref"] for tile in listed["tiles"]] == ["poster/target_181255_test"]
    card = client.get("/api/real/poster/target_181255_test").get_json()
    assert card["models"] == {} and card["production_state"] == "missing"
    assert card["model_ready"]


def test_real_tier_label_for_legacy_outputs():
    legacy = {"legacy": True, "member_count": 10}
    current = {"legacy": False}
    catalogue = "Mean of 30 STARFULL members"
    assert real_tiles.model_tier_label("mean", catalogue, []) == "Mean · 30 starfull members"
    assert real_tiles.model_tier_label("mean", catalogue, [(current, "current")]) == "Mean · 30 starfull members"
    # a legacy output that is still current is the catalogue's model
    assert real_tiles.model_tier_label("rbf", "RBF · x", [(legacy, "current")]) == "RBF · x"
    assert real_tiles.model_tier_label("mean", catalogue, [({"legacy": True, "member_count": 4}, "stale")]) \
        == "Mean (4 members, legacy)"
    assert real_tiles.model_tier_label("rbf", "RBF · x", [(legacy, "stale"), ({"legacy": True, "member_count": 20}, "stale")]) \
        == "RBF (10 or 20 members, legacy)"
    assert real_tiles.model_tier_label("rbf", "RBF · x", [(legacy, "stale"), ({"legacy": True}, "stale"),
                                                  ({"legacy": True, "member_count": 30}, "stale"),
                                                  ({"legacy": True, "member_count": 20}, "stale")]) \
        == "RBF (10–30 members, legacy)"
    assert real_tiles.model_tier_label("production", "Production · gate", [({"legacy": True}, "stale")]) \
        == "Production (legacy)"
    assert real_tiles.model_tier_label("rbf", "RBF · x", [(legacy, "stale"), (current, "current")]) \
        == "RBF · x (a legacy SR on 1 of 2 tiles)"


def test_real_tier_label_names_the_model_and_says_production_beside_it():
    made = {"label": "Production · Universal 279", "member_labels": ["279·psnr"]}
    catalogue = "Production · Universal 279"
    assert real_tiles.model_tier_label("production", catalogue, [(made, "current")]) \
        == "EuclidPOLISH 279 · production"
    assert real_tiles.model_tier_label("production", catalogue, [(made, "stale")]) == "EuclidPOLISH 279 · stale"
    older = {"label": "Production · Universal 257", "member_labels": ["257·psnr"]}
    assert real_tiles.model_tier_label("production", catalogue, [(made, "current"), (older, "stale")]) \
        == "Production SR (279 on 1 tile, 257 on 1)"
    silent = {"label": "Production"}
    assert real_tiles.model_tier_label("production", catalogue, [(older, "stale")] * 3 + [(silent, "stale")]) \
        == "Production SR (257 on 3 tiles, not recorded on 1)"
    # no record says which model: the catalogue's model of today is not claimed for them
    assert real_tiles.model_tier_label("production", catalogue, [(silent, "current")]) \
        == "Production SR (model not recorded)"
    assert real_tiles.model_tier_label("universal:member_257", "Universal 257", []) == "EuclidPOLISH 257"
    assert real_tiles.model_tier_label("milestone:member_257@4000000", "Milestone 257 @ 4M", []) \
        == "EuclidPOLISH 257 at 4M steps"


def test_model_names_are_those_of_the_page():
    assert model_names.model_name("universal:279") == "EuclidPOLISH 279"
    assert model_names.model_name("milestone:member_257@200000", short=True) == "257 @ 200k"
    assert model_names.model_name("milestone:member_257@1005000") == "EuclidPOLISH 257 at 1.005M steps"
    assert model_names.compact_name("member_279") == "EuclidPOLISH 279"
    assert model_names.model_name("rbf") == "rbf"
    assert model_names.maker_of("production", "Production · Universal 257") == "universal:member_257"
    assert model_names.maker_of("production", "Production · gate") is None


def test_experiment_refused_when_disk_is_full(client, monkeypatch):
    monkeypatch.setattr(disk, "free_bytes", lambda _path: 0)
    response = client.post("/api/experiments", data={"tiles": "nexus/f200w-0000",
                                                     "models": "production"})
    payload = response.get_json()
    assert response.status_code == 507 and payload["code"] == "insufficient_storage"
    assert payload["needed_bytes"] > 0 and payload["free_bytes"] == 0


def test_card_disk_counts_the_member_cache(client, world):
    _run_experiment(client, models="member:1,member:2,member:3")
    disk = client.get("/api/real/nexus/f200w-0000").get_json()["disk"]
    assert disk["cache_bytes"] >= 3 * 80 * 80 * 4 * 4 and disk["output_bytes"] > 0
    assert disk["total_bytes"] == sum(disk[key] for key in (
        "tile_bytes", "output_bytes", "cache_bytes", "legacy_bytes"))


def test_caching_one_tile_twice_reattaches_instead_of_racing(client, monkeypatch):
    """Two clicks on the same spot must not write the same tile files at once;
    another spot caches concurrently."""
    release = threading.Event()
    calls: list[tuple[float, float]] = []

    def slow_cache(ra, dec, **_kwargs):
        calls.append((ra, dec))
        release.wait(10)
        return {"id": cached_tiles.real_tile_id(ra, dec)}

    monkeypatch.setattr(tile_download, "cache_tile", slow_cache)
    here = {"ra": str(fx.NEXUS_RA), "dec": str(fx.NEXUS_DEC)}
    try:
        first = client.post("/api/real/tiles", data=here)
        second = client.post("/api/real/tiles", data=here)
        assert first.status_code == second.status_code == 200
        assert second.get_json()["job_id"] == first.get_json()["job_id"]
        assert second.get_json()["already_running"] is True
        elsewhere = client.post("/api/real/tiles", data={"ra": str(fx.NEXUS_RA + 0.02),
                                                         "dec": str(fx.NEXUS_DEC)})
        assert elsewhere.status_code == 200
        assert elsewhere.get_json()["job_id"] != first.get_json()["job_id"]
    finally:
        release.set()
    for response in (first, elsewhere):
        assert wait_for_job(response.get_json()["job_id"])["status"] == "done"
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# universal models (design 2026-10-13 §4)
# ---------------------------------------------------------------------------

UNIVERSAL = "211·psnr"


@pytest.fixture
def universe(tmp_path, monkeypatch):
    store = fx.point_store(tmp_path, monkeypatch)
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)     # 211 predates the panel's 257
    models = fx.stub_models(tmp_path, monkeypatch, universal=(UNIVERSAL,))
    fx.make_nexus_field(n_tiles=2)
    runner = fx.StubRunner()
    monkeypatch.setattr(prediction, "CheckpointRunner", lambda *a, **k: runner)
    return {**store, **models, "runner": runner}


@pytest.fixture
def universal_client(universe):
    app = web_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_models_payload_lists_universal_models_last(universal_client):
    payload = universal_client.get("/api/models").get_json()
    assert "members" not in payload
    rows = payload["models"]
    assert [row["spec"] for row in rows] == [
        "production", "universal:member_50", "universal:member_211"]
    row = rows[-1]
    assert row["spec"] == "universal:member_211" and row["label"] == "Universal 211"
    assert row["slug"] == "universal-member_211" and row["available"]
    assert row["members"] == row["reads"] == [UNIVERSAL] and row["n_members"] == 1
    assert row["details"]["class"] == "universal" and row["details"]["knee"] == "learned"
    assert row["details"]["num_res_blocks"] == 16 and row["details"]["steps"] == 2000
    assert row["details"]["train_hours"] == pytest.approx(2.0)


def test_a_universal_model_runs_on_real_tiles_and_is_served(universal_client, universe):
    response = universal_client.post("/api/experiments", data={
        "tiles": "nexus/f200w-0000", "models": "production,universal:211"})
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["models"] == ["production", "universal:member_211"]
    assert wait_for_job(payload["job_id"])["status"] == "done"
    card = universal_client.get("/api/real/nexus/f200w-0000").get_json()
    row = card["models"]["universal:member_211"]
    assert row["state"] == "current" and row["kind"] == "universal"
    assert row["label"] == "Universal 211"
    assert "universal:member_211" in card["runnable_models"]
    vis = row["metrics"]["per_band"]["VIS"]
    assert vis["flux_ratio"] == pytest.approx(211.0, rel=1e-5)
    image = universal_client.get(
        "/api/real/nexus/f200w-0000/image.fits?tier=m:universal:211&band=VIS")
    assert image.status_code == 200
    meta = universal_client.get("/viewer/meta/real?source=nexus").get_json()
    tiers = {tier["key"]: tier for tier in meta["tiers"]}
    assert list(tiers)[2:] == ["m:production", "m:universal:member_211"]
    assert tiers["m:universal:member_211"]["label"] == "EuclidPOLISH 211"
    assert tiers["m:universal:member_211"]["available"]
    # archived: the output stays listed under its name, no longer runnable
    universe["universal"].clear()
    meta = universal_client.get("/viewer/meta/real?source=nexus").get_json()
    tier = next(t for t in meta["tiers"] if t["key"] == "m:universal:member_211")
    assert tier["label"] == "EuclidPOLISH 211" and not tier["available"]
    assert meta["objects"][0]["model_states"]["universal:member_211"] == "unavailable"


def test_pair_inference_with_a_universal_model(universal_client, universe):
    pair = fx.make_pair()
    listing.invalidate()
    inference.run_starfull_pair_inference(pair, spec="universal:211",
                                            runner=universe["runner"])
    listing.invalidate()
    card = universal_client.get(f"/api/real/pair/{pair}").get_json()
    row = card["models"]["universal:member_211"]
    assert row["state"] == "current" and row["kind"] == "universal"


def test_real_default_tier_order(monkeypatch):
    """Default tiers: production, then the universal models and milestones
    the panel lists (natural order); members, gates, mean and RBF only on
    ``?models=``."""
    outputs = [{"universal:member_258": {}, "gate:two": {}, "member:member_03": {},
                "mean": {}, "milestone:member_257@1000000": {}, "universal:member_211": {}},
               {"production": {}, "member:member_01": {}, "rbf": {}, "universal:member_257": {},
                "milestone:member_257@200000": {}, "milestone:member_227@15000000": {}}]
    assert real_tiles._default_specs(outputs) == [
        "production", "universal:member_257", "universal:member_258",
        "milestone:member_257@200000", "milestone:member_257@1000000"]
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)
    assert real_tiles._default_specs(outputs) == [
        "production", "universal:member_211", "universal:member_257", "universal:member_258",
        "milestone:member_227@15000000", "milestone:member_257@200000",
        "milestone:member_257@1000000"]


def test_real_tier_label_names_members_and_universal_models_without_the_catalogue():
    assert real_tiles.model_tier_label("universal:member_211", None, []) == "EuclidPOLISH 211"
    assert real_tiles.model_tier_label("member:member_09", None, []) == "EuclidPOLISH 9"
    assert real_tiles.model_tier_label("universal:member_211", "Universal 211",
                               [({"legacy": True, "member_count": 1}, "stale")]) \
        == "EuclidPOLISH 211 (1 member, legacy)"
