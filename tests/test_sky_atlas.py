"""Sky atlas backend (contract C9, plan WP-B2 T7): layer catalogue and compact
feature shapes over local data, point lookup, JWST discovery against the
committed Q1 polygons (MAST mocked), footprint cone queries, pairing."""

from __future__ import annotations

import csv
import json
import threading
import time

import pytest

from euclid_polish.catalog import jwst_discovery, jwst_overlap
from euclid_polish.eval.jwst_fields import locations, nexus_field, nexus_pair, pair_download, pair_input
from euclid_polish.population.census import files
from euclid_polish.sky.observation import q1_mer_tiles
from euclid_polish.web import app as web_app
from euclid_polish.web.helpers import jwst_euclid, sky_atlas
from euclid_polish.web.jobs import REGISTRY
from tests import _real_fixtures as fx

JADES = (53.16, -27.78)
# A NIRCam footprint around JADES (inside Q1 tile 102044185, EDF-F).
JADES_REGION = "POLYGON ICRS 53.10 -27.83 53.22 -27.83 53.22 -27.73 53.10 -27.73"


@pytest.fixture
def world(tmp_path, monkeypatch):
    store = fx.point_store(tmp_path, monkeypatch)
    fx.stub_models(tmp_path, monkeypatch)
    fx.make_nexus_field(n_tiles=2)
    fx.make_eval_store()
    fx.make_poster(store["poster"])
    return store


@pytest.fixture
def client(world):
    app = web_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _wait(job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = REGISTRY.get(job_id)
        if job is not None and job.status != "running":
            return job.to_dict()
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def _mast_rows():
    return [
        {"obs_id": "jw01180-o001_t001_nircam_clear-f200w", "instrument_name": "NIRCAM/IMAGE",
         "filters": "F200W", "target_name": "GOODS-S", "dataRights": "PUBLIC",
         "t_exptime": 1000.0, "s_ra": 53.16, "s_dec": -27.78, "s_region": JADES_REGION,
         "proposal_id": "1180"},
        {"obs_id": "jw9-miri", "instrument_name": "MIRI/IMAGE", "filters": "F770W",
         "dataRights": "PUBLIC", "s_ra": 53.16, "s_dec": -27.78, "s_region": ""},
        {"obs_id": "jw9-spec", "instrument_name": "NIRSPEC/MSA", "dataRights": "PUBLIC",
         "s_ra": 53.16, "s_dec": -27.78, "s_region": JADES_REGION},
        {"obs_id": "jw9-private", "instrument_name": "NIRCAM/IMAGE", "filters": "F444W",
         "dataRights": "EXCLUSIVE_ACCESS", "s_ra": 53.16, "s_dec": -27.78,
         "s_region": JADES_REGION},
    ]


@pytest.fixture
def mast(monkeypatch):
    calls = []

    def fake(scope, *, cache_dir, refresh):
        calls.append(scope)
        return _mast_rows()

    monkeypatch.setattr(jwst_overlap, "mast_rows_for_scope", fake)
    return calls


def test_layer_catalogue_lists_every_spec_layer(world):
    payload = sky_atlas.layers_payload()
    assert payload["groups"] == ["real", "targets", "inputs", "coverage"]
    layers = {layer["id"]: layer for layer in payload["layers"]}
    for key in ("q1-tiles", "q1-fields", "nexus-footprint", "nexus-tiles", "real-tiles",
                "real-fields", "poster", "pairs", "archive-fields", "eval-objects",
                "experiments", "lens-candidates", "galaxies", "stars", "psf-clusters",
                "noise-positions", "population-cones", "jwst-mast"):
        assert key in layers, key
        layer = layers[key]
        assert {"id", "label", "group", "kind", "count", "bbox", "style", "ready",
                "reason", "fill_action", "url"} <= set(layer)
    assert layers["q1-tiles"]["count"] == 352 and layers["q1-tiles"]["ready"]
    assert layers["noise-positions"]["count"] == 294
    assert layers["nexus-tiles"]["count"] == 2 and layers["poster"]["count"] == 1
    assert layers["eval-objects"]["count"] == 1
    assert not layers["jwst-mast"]["ready"]
    assert layers["jwst-mast"]["fill_action"]["url"] == "/api/sky/jwst/discover"
    assert layers["stars"]["fill_action"]["requires_fasrc"] is True
    json.dumps(payload, allow_nan=False)


def test_layers_are_grouped_by_what_they_are_and_link_their_home_tab(world):
    """The atlas Layers panel groups (console regrouping): real tiles, science
    targets, the scene inputs of the synthetic data and coverage. Each layer
    names the tab that owns (and fills) its data; the Gaia fields layer is gone."""
    layers = {layer["id"]: layer for layer in sky_atlas.layers_payload()["layers"]}
    groups = {}
    for layer in layers.values():
        groups.setdefault(layer["group"], []).append(layer["id"])
    assert groups == {
        "real": ["nexus-tiles", "real-tiles", "real-fields", "poster", "pairs", "experiments"],
        "targets": ["eval-objects", "lens-candidates", "galaxies"],
        "inputs": ["stars", "psf-clusters", "noise-positions", "population-cones", "archive-fields"],
        "coverage": ["q1-tiles", "q1-fields", "nexus-footprint", "jwst-mast"],
    }
    assert "gaia-fields" not in layers
    homes = {key: (layer["home"] or {}).get("path") for key, layer in layers.items()}
    assert homes["nexus-tiles"] == "/sky/targets?set=nexus"
    assert homes["real-tiles"] == "/sky/targets?set=cached"
    assert homes["real-fields"] == "/sky/targets?set=legacy"
    assert homes["experiments"] == "/sky/compare"
    assert homes["lens-candidates"] == "/sky/targets?set=lenses"
    assert homes["galaxies"] == "/sky/targets?set=galaxies"
    assert homes["stars"] == "/synthetic/psf?view=catalogue"
    assert homes["psf-clusters"] == "/synthetic/psf?view=epsf"
    assert homes["noise-positions"] == "/synthetic/noise"
    assert homes["population-cones"] == "/synthetic/galaxies?how=1"
    assert homes["archive-fields"] == "/synthetic/fields?ref=1"
    for key in ("real", "targets", "inputs"):
        for layer_id in groups[key]:
            home = layers[layer_id]["home"]
            assert home["path"].startswith("/") and home["label"], layer_id
    assert layers["stars"]["label"] == "PSF stars"
    assert layers["archive-fields"]["label"] == "Archive reference fields"


def test_feature_shapes(world):
    tiles = sky_atlas.layer_features("q1-tiles")
    assert tiles["kind"] == "polygons" and tiles["count"] == 352
    feature = tiles["features"][0]
    assert len(feature["polygon"]) == 4 and feature["inspect"]["kind"] == "source"
    assert feature["props"]["state"] in {"measured", "rejected", "unmeasured"}
    nexus = sky_atlas.layer_features("nexus-tiles")
    first = nexus["features"][0]
    assert first["inspect"] == {"kind": "realtile", "id": "nexus/f200w-0000"}
    assert first["props"]["state"] == "missing" and first["props"]["has_jwst"]
    evals = sky_atlas.layer_features("eval-objects")
    assert evals["kind"] == "points" and evals["columns"][:2] == ["ra", "dec"]
    assert evals["inspect"] == {"kind": "realtile", "prefix": "eval/", "id_column": "id"}
    fields = sky_atlas.layer_features("q1-fields")
    assert fields["kind"] == "circles" and fields["features"][0]["radius_deg"] == 6.0
    hull = sky_atlas.layer_features("nexus-footprint")["features"][0]["polygon"]
    assert q1_mer_tiles.point_in_polygon(fx.NEXUS_RA + 0.001, fx.NEXUS_DEC, hull)


def test_catalogue_layers_from_local_files(world, tmp_path, monkeypatch):
    stars = tmp_path / "stars.csv"
    with stars.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "ra", "dec", "magnitude", "valid:VIS:255", "valid:H_E:511",
                         "valid:J_E:255"])
        writer.writerow([0, 268.1, 65.1, 17.5, "True", "True", ""])
        writer.writerow([1, 53.0, -27.9, 18.2, "", "", "True"])
    monkeypatch.setattr(sky_atlas, "stars_path", lambda: stars)
    payload = sky_atlas.layer_features("stars")
    assert payload["columns"] == ["ra", "dec", "mag", "flags"]
    assert payload["rows"] == [[268.1, 65.1, 17.5, 1 | 8], [53.0, -27.9, 18.2, 4]]
    assert payload["flag_bits"] == {"VIS": 1, "Y_E": 2, "J_E": 4, "H_E": 8}
    lenses = sky_atlas.lens_catalog_path()
    lenses.parent.mkdir(parents=True)
    lenses.write_text("id,ra,dec,grade,subset\nL1,53.1,-27.7,A,discovery_engine\n")
    rows = sky_atlas.layer_features("lens-candidates")["rows"]
    assert rows == [[53.1, -27.7, "A", "discovery_engine", "L1", "EDF-F"]]
    meta = files.euclid_catalog_meta_path()
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"radius_arcmin": 5.0,
                                "cones": [{"ra": 61.0, "dec": -48.0, "rows": 10}]}))
    cone = sky_atlas.layer_features("population-cones")["features"][0]
    assert cone["radius_deg"] == pytest.approx(5.0 / 60.0) and cone["props"]["field"] == "EDF-S"


def test_the_cones_layer_shows_the_census_of_the_active_release(world, monkeypatch):
    monkeypatch.setenv("EUCLID_POLISH_CALIBRATION_RELEASE", "dr1")
    meta = files.euclid_catalog_meta_path()
    assert meta.parent.name == "dr1"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"radius_arcmin": 5.0, "cones": [{"ra": 61.0, "dec": -48.0, "rows": 10}]}))
    assert sky_atlas.layer_features("population-cones")["count"] == 1


def test_a_damaged_census_file_is_the_reason_of_its_layer(world):
    meta = files.euclid_catalog_meta_path()
    meta.parent.mkdir(parents=True)
    meta.write_text('{"cones": [')
    layers = {layer["id"]: layer for layer in sky_atlas.layers_payload()["layers"]}
    assert "JSONDecodeError" in layers["population-cones"]["reason"]
    assert layers["noise-positions"]["count"] == 294


def test_at_reports_q1_tile_real_tiles_and_jwst(world, mast):
    payload = sky_atlas.at(fx.NEXUS_RA, fx.NEXUS_DEC)
    assert payload["in_q1"] and payload["best_tile"] == "102158584"
    assert payload["field"] == "EDF-N"
    assert [item["ref"] for item in payload["nexus"]] == ["nexus/f200w-0000"]
    assert payload["q1_tiles"][0]["margin_arcsec"] > 0
    assert not payload["jwst_discovered"]
    jwst_discovery.discover_jwst_overlap(fields=["EDF-F"])
    jades = sky_atlas.at(*JADES)
    assert [item["obs_id"] for item in jades["jwst"]] == [
        "jw01180-o001_t001_nircam_clear-f200w"]
    outside = sky_atlas.at(150.1, 2.2)
    assert not outside["in_q1"] and outside["q1_tiles"] == [] and outside["field"] is None
    assert outside["q1_verdict"] == "outside" and not outside["q1_observed"]
    assert payload["q1_verdict"] == "observed" and payload["q1_observed"]


def test_at_flags_points_inside_only_unobserved_q1_tiles(world):
    payload = sky_atlas.at(57.9990518, -51.4999861)             # rejected tile 102018211
    assert payload["in_q1"] and not payload["q1_observed"]
    assert payload["q1_verdict"] == "unobserved"
    assert payload["q1_tiles"][0]["rejected"].startswith("no coverage")


def test_parse_s_region_handles_multiple_polygons():
    single = jwst_discovery.parse_s_region(JADES_REGION)
    assert single == [[[53.10, -27.83], [53.22, -27.83], [53.22, -27.73], [53.10, -27.73]]]
    double = jwst_discovery.parse_s_region(
        "POLYGON 10 1 11 1 11 2 10 2 POLYGON ICRS 20 1 21 1 21 2 20 2")
    assert len(double) == 2 and double[1][0] == [20.0, 1.0]
    assert jwst_discovery.parse_s_region("CIRCLE ICRS 10 20 1") == []
    assert jwst_discovery.parse_s_region("") == []


def test_discovery_writes_exact_rows_footprints_and_merges(world, mast, monkeypatch):
    result = jwst_discovery.discover_jwst_overlap(fields=["EDF-F"])
    assert result["fields"] == ["EDF-F"] and mast
    rows, _status = locations.overlap_rows()
    by_obs = {}
    for row in rows:
        by_obs.setdefault(row["jwst_observation_id"], []).append(row)
    assert set(by_obs) == {"jw01180-o001_t001_nircam_clear-f200w", "jw9-miri"}
    exact = by_obs["jw01180-o001_t001_nircam_clear-f200w"]
    assert "102044185" in {row["euclid_tile_index"] for row in exact}
    assert {row["footprint_status"] for row in exact} == {"exact_intersection"}
    assert {row["footprint_status"] for row in by_obs["jw9-miri"]} == {"candidate_only"}
    footprints = jwst_discovery.load_footprints()["footprints"]
    assert set(footprints) == {"jw01180-o001_t001_nircam_clear-f200w", "jw9-miri"}
    assert footprints["jw01180-o001_t001_nircam_clear-f200w"]["fields"] == ["EDF-F"]
    cone = jwst_discovery.footprints_in_cone(*JADES, 0.2)
    assert cone["ready"] and cone["count"] == 2
    assert jwst_discovery.footprints_in_cone(268.0, 65.0, 0.2)["count"] == 0
    groups, _ = locations.location_groups()
    assert groups                      # discovery feeds the pairing input
    # a later discovery merges instead of overwriting
    mast_rows = _mast_rows()[:1]
    mast_rows[0] = {**mast_rows[0], "obs_id": "jw-second"}
    monkeypatch.setattr(jwst_overlap, "mast_rows_for_scope", lambda *a, **k: mast_rows)
    jwst_discovery.discover_jwst_overlap(fields=["EDF-F"])
    ids = {row["jwst_observation_id"] for row in locations.overlap_rows()[0]}
    assert {"jw-second", "jw01180-o001_t001_nircam_clear-f200w"} <= ids


@pytest.mark.parametrize(("name", "damage"), [
    ("overlap.csv", b""),
    ("overlap.csv", b"\0\0\0\0"),
    ("overlap.csv", b"\xff\xfe not text"),
    ("jwst_footprints.json", b'{"version": 1, "footprints": {'),
])
def test_discovery_keeps_a_damaged_table(world, mast, name, damage):
    path = jwst_overlap.overlap_root() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(damage)
    with pytest.raises(ValueError, match=f"{name}.* is damaged.*[Mm]ove it away"):
        jwst_discovery.discover_jwst_overlap(fields=["EDF-F"])
    assert path.read_bytes() == damage


def test_discovery_scope_validation(world):
    with pytest.raises(ValueError):
        jwst_discovery.discover_jwst_overlap(region=(150.1, 2.2, 0.1))
    assert len(jwst_discovery.discovery_tiles(fields=["LDN1641"])) == 8
    assert len(jwst_discovery.discovery_tiles(fields=["edf-f"])) == 72


def test_convex_hull():
    points = [(10.0, 0.0), (11.0, 0.0), (11.0, 1.0), (10.0, 1.0), (10.5, 0.5)]
    hull = sky_atlas.convex_hull(points)
    assert len(hull) == 4 and [10.5, 0.5] not in hull
    assert sky_atlas.convex_hull([(1.0, 1.0)]) == []


def test_sky_routes(client, mast):
    assert client.get("/api/sky/layers").get_json()["layers"]
    # The 'Gaia fields' layer existed only for the deleted Realism › Stars gaia view.
    ids = {layer["id"] for layer in client.get("/api/sky/layers").get_json()["layers"]}
    assert "gaia-fields" not in ids
    assert client.get("/api/sky/layer/gaia-fields").status_code == 404
    layer = client.get("/api/sky/layer/nexus-tiles").get_json()
    assert layer["kind"] == "polygons" and layer["count"] == 2
    missing = client.get("/api/sky/layer/nope")
    assert missing.status_code == 404 and missing.is_json
    assert client.get("/api/sky/at?ra=268.4625").status_code == 400
    assert client.get("/api/sky/at?ra=999&dec=0").status_code == 400
    assert client.get("/api/sky/at?ra=268.4625&dec=65.19917").get_json()["in_q1"]
    assert client.get("/api/sky/nothing").is_json          # prefix-wide JSON errors
    assert client.get("/api/sky/jwst/footprints?ra=53&dec=-27&r=9").status_code == 400
    assert client.get("/api/sky/jwst/footprints?ra=53&dec=-27").get_json()["ready"] is False
    bad_field = client.post("/api/sky/jwst/discover", data={"fields": "COSMOS"})
    assert bad_field.status_code == 400 and "unknown Q1 field" in bad_field.get_json()["error"]
    assert client.post("/api/sky/jwst/discover", data={"region": "1,2"}).status_code == 400
    assert client.post("/api/sky/jwst/discover",
                       data={"region": "150.1,2.2,0.1"}).status_code == 400
    started = client.post("/api/sky/jwst/discover", data={"fields": "EDF-F"}).get_json()
    assert started["ok"] and started["tile_count"] == 72
    job = _wait(started["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["kind"] == "jwst-discover" and job["result"]["footprint_count"] == 2
    cone = client.get("/api/sky/jwst/footprints?ra=53.16&dec=-27.78&r=0.3").get_json()
    assert cone["count"] == 2 and cone["footprints"][0]["polygons"]


def test_pair_route(client, mast, monkeypatch):
    not_found = client.post("/api/sky/jwst/pair", data={"obs_id": "jw-unknown"})
    assert not_found.status_code == 404 and not_found.get_json()["code"] == "not_discovered"
    nowhere = client.post("/api/sky/jwst/pair", data={"ra": "61.0", "dec": "-48.0"})
    assert nowhere.status_code == 404
    assert client.post("/api/sky/jwst/pair", data={"ra": "61", "dec": "-48",
                                                   "size_arcsec": "500"}).status_code == 400
    jwst_discovery.discover_jwst_overlap(fields=["EDF-F"])
    downloads, inputs = [], []
    monkeypatch.setattr(pair_download, "download_and_align_pair",
                        lambda group, **kw: downloads.append(group) or
                        {"field_id": group["field_id"]})
    monkeypatch.setattr(pair_input, "pair_lr_input",
                        lambda identifier, **kw: inputs.append(identifier))
    response = client.post("/api/sky/jwst/pair",
                           data={"obs_id": "jw01180-o001_t001_nircam_clear-f200w"})
    payload = response.get_json()
    assert response.status_code == 200 and payload["mode"] == "archive"
    job = _wait(payload["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["kind"] == "jwst-pair" and inputs == [payload["pair_id"]]
    nexus_calls = []
    monkeypatch.setattr(nexus_pair, "download_nexus_pair",
                        lambda **kw: nexus_calls.append(kw) or {"field_id": "nexus-pair"})
    near = client.post("/api/sky/jwst/pair",
                       data={"ra": str(fx.NEXUS_RA + 0.001), "dec": str(fx.NEXUS_DEC)}).get_json()
    assert near["mode"] == "nexus"
    assert _wait(near["job_id"])["status"] == "done"
    assert nexus_calls and nexus_calls[0]["filter_name"] == "F200W"


def test_pair_route_tests_the_nexus_tiles_not_their_hull(tmp_path, monkeypatch):
    """An L of three NEXUS tiles: the hull holds the empty corner, the tiles do not."""
    fx.point_store(tmp_path, monkeypatch)
    fx.stub_models(tmp_path, monkeypatch)
    fx.make_nexus_field(offsets=[(0, 0), (1, 0), (0, 1)])
    app = web_app.create_app()
    app.config["TESTING"] = True
    corner = fx.tile_position(1.0, 1.0)                        # centre of the missing cell
    hull = sky_atlas.layer_features("nexus-footprint")["features"][0]["polygon"]
    assert q1_mer_tiles.point_in_polygon(*fx.tile_position(0.8, 0.8), hull)
    calls = []
    monkeypatch.setattr(nexus_pair, "download_nexus_pair",
                        lambda **kw: calls.append(kw) or {"field_id": "nexus-pair"})
    monkeypatch.setattr(pair_input, "pair_lr_input", lambda *a, **k: None)
    with app.test_client() as client:
        gap = client.post("/api/sky/jwst/pair", data={"ra": str(corner[0] - 0.0001),
                                                      "dec": str(corner[1] - 0.0001)})
        assert gap.status_code == 404 and gap.get_json()["code"] == "not_discovered"
        inside = client.post("/api/sky/jwst/pair", data={"ra": str(fx.tile_position(0, 1)[0]),
                                                         "dec": str(fx.tile_position(0, 1)[1])})
        assert inside.status_code == 200 and inside.get_json()["mode"] == "nexus"
        assert _wait(inside.get_json()["job_id"])["status"] == "done"
    assert calls and calls[0]["filter_name"] == "F200W"


# ---------------------------------------------------------------------------
# single-run guard of the jobs that read the NEXUS mosaic (a crop streams a
# 4.46 GB plane: two at once would contend for memory and disk)
# ---------------------------------------------------------------------------

def test_nexus_mosaic_jobs_run_one_at_a_time(client, monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def slow_field(**_kwargs):
        started.set()
        release.wait(10)
        return {"field_id": "nexus-field"}

    monkeypatch.setattr(nexus_field, "download_nexus_field", slow_field)
    monkeypatch.setattr(nexus_pair, "download_nexus_pair",
                        lambda **kw: {"field_id": "nexus-pair"})
    monkeypatch.setattr(pair_input, "pair_lr_input", lambda *a, **k: None)
    try:
        first = client.post("/api/jwst-euclid/nexus/download-field", data={"filter": "F200W"})
        assert first.status_code == 200
        job_id = first.get_json()["job_id"]
        assert started.wait(5)
        # The same request again re-attaches to the running job.
        again = client.post("/api/jwst-euclid/nexus/download-field", data={"filter": "F200W"})
        assert again.status_code == 200
        assert again.get_json()["job_id"] == job_id and again.get_json()["already_running"]
        # Any other job over the mosaic is refused while it runs.
        pair = client.post("/api/sky/jwst/pair",
                           data={"ra": str(fx.NEXUS_RA + 0.001), "dec": str(fx.NEXUS_DEC)})
        assert pair.status_code == 409
        body = pair.get_json()
        assert body["ok"] is False and body["code"] == "busy" and body["job_id"] == job_id
        legacy = client.post("/api/jwst-euclid/nexus/download",
                             data={"ra": str(fx.NEXUS_RA), "dec": str(fx.NEXUS_DEC)})
        assert legacy.status_code == 409 and legacy.get_json()["code"] == "busy"
        other_filter = client.post("/api/jwst-euclid/nexus/download-field",
                                   data={"filter": "F444W"})
        assert other_filter.status_code == 409
    finally:
        release.set()
    assert _wait(job_id)["status"] == "done"
    after = client.post("/api/sky/jwst/pair",
                        data={"ra": str(fx.NEXUS_RA + 0.001), "dec": str(fx.NEXUS_DEC)})
    assert after.status_code == 200 and after.get_json()["mode"] == "nexus"
    job = _wait(after.get_json()["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["kind"] == "nexus-mosaic"


def test_fill_actions_describe_what_they_do(client):
    """The atlas confirm dialog and toast read these flags: an action that
    connects to FASRC by itself says so, and a synchronous pull (no job id)
    is ``sync`` so the client refreshes at once instead of waiting for a job."""
    actions = {layer["id"]: layer["fill_action"]
               for layer in client.get("/api/sky/layers").get_json()["layers"]}
    assert actions["archive-fields"]["self_connects"] is True
    assert not actions["archive-fields"].get("requires_fasrc")
    assert actions["lens-candidates"]["sync"] is True
    assert actions["stars"]["sync"] is True and actions["stars"]["requires_fasrc"] is True
    for layer_id in ("nexus-footprint", "real-tiles", "pairs", "jwst-mast", "psf-clusters"):
        assert not actions[layer_id].get("sync"), layer_id
