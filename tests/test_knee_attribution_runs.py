"""Knee-attribution runs and routes: request validation, a whole run on a tiny
random multi-knee network over a hand-built synthetic field and a real tile,
the stored record and field images, and the API (nothing starts on a GET)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.image import Image
from euclid_polish.image.tfio import open_writer
from euclid_polish.sky.generation.scene_stars import deposit_point
from euclid_polish.training.models.wdsr import wdsr
from euclid_polish_lab.eval import knee_attribution as ka
from euclid_polish_lab.eval.real_tiles import listing
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.helpers import knee_attribution_runs as runs
from euclid_polish_lab.web.jobs import JobCancelled

KNEES = (0.01, 1.0, 100.0)


class _Cap:
    def __init__(self):
        self.ticks = []

    def tick(self, done, total, label=""):
        self.ticks.append((done, total, label))

    def check_cancelled(self):
        return None


class _Member:
    """What a run needs of a member: the full-field SR in electrons."""

    def __init__(self, net):
        self.net = net

    def upsample_array(self, lr_e):
        stretched = tf.constant(ka.stretch(lr_e[None], self.net.knees))
        return self.net.predict_electrons(stretched).numpy()[0]


@pytest.fixture()
def tiny(monkeypatch, tmp_path):
    """A tiny learned-knee network served for any spec; runs write under tmp."""
    tf.keras.utils.set_random_seed(3)
    model = wdsr(scale=2, num_res_blocks=1, nchan_in=4 * len(KNEES), nchan_out=4,
                 input_knees=len(KNEES), learned_output_knee=10.0, eager_weight_norm_init=True)
    net = ka.KneeNet(model=model, knees=KNEES, depth=1)
    monkeypatch.setattr(runs, "root", lambda: tmp_path / "knee_attribution")
    monkeypatch.setattr(runs, "_load", lambda spec: (net, _Member(net)))
    return net


def _synthetic_field(n=24, seed=0):
    rng = np.random.default_rng(seed)
    lr = np.abs(rng.normal(20, 5, (n, n, 4))).astype(np.float32)
    lr[5, 5, :] = 0.0                                   # a blanked (saturated) core
    galaxy = np.full((2 * n, 2 * n, 4), 3.0, np.float32)
    galaxy[20:24, 20:24] = 400.0                         # a galaxy core
    star = np.zeros_like(galaxy)
    star[10:12, 10:12] = 900.0                           # a saturated star (LR 5,5 blanked)
    star[30:32, 30:32] = 20.0                            # a star wing
    return lr, galaxy, star


def test_parse_request_validates(monkeypatch):
    monkeypatch.setattr(runs, "candidate_models", lambda: [
        {"spec": "universal:member_09", "available": True, "reason": None},
        {"spec": "member:member_03", "available": False, "reason": "a single-knee model"}])
    monkeypatch.setattr(listing, "get_entry", lambda s, i: object())
    ok = runs.parse_request({"models": "universal:member_09", "synthetic": "5", "tiles": "poster/t1",
                             "per_class": "8", "seed": "2"})
    assert ok == {"models": ["universal:member_09"], "synthetic": 5, "tiles": ["poster/t1"],
                  "per_class": 8, "seed": 2, "ablation": True, "sampling": "class", "per_band": 512}
    uniform = runs.parse_request({"models": "universal:member_09", "synthetic": "5",
                                  "sampling": "uniform", "per_band": "64"})
    assert uniform["sampling"] == "uniform" and uniform["per_band"] == 64
    for form, message in [({}, "at least one"),
                          ({"models": "member:member_03", "synthetic": "1"}, "single-knee"),
                          ({"models": "universal:member_09", "synthetic": "101"}, "synthetic"),
                          ({"models": "universal:member_09", "synthetic": "0"}, "pick synthetic"),
                          ({"models": "universal:member_09", "per_class": "0", "synthetic": "1"}, "per_class"),
                          ({"models": "universal:member_09", "synthetic": "1", "sampling": "x"}, "sampling"),
                          ({"models": "universal:member_09", "synthetic": "1", "per_band": "0"}, "per_band")]:
        with pytest.raises(ValueError, match=message):
            runs.parse_request(form)


def test_a_run_writes_samples_aggregates_and_field_images(tiny, monkeypatch):
    lr, galaxy, star = _synthetic_field()
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [7][:n])
    monkeypatch.setattr(runs, "_synthetic_fields",
                        lambda indices: iter([("test/7", lr, galaxy, star)]))
    monkeypatch.setattr(runs, "_real_lr", lambda ref: lr)
    cap = _Cap()
    result = runs.job_knee_attribution(cap, run_id="20261015-000000-abcdef", models=["universal:member_09"],
                      synthetic=1, tiles=["poster/t1"], per_class=3, seed=1)
    assert result["status"] == "done" and result["errors"] == {}
    record = runs.get_run("20261015-000000-abcdef")
    entry = record["models"]["universal:member_09"]
    assert entry["knees"] == list(KNEES) and entry["depth"] == 1
    kinds = {f["ref"]: f["kind"] for f in entry["fields"]}
    assert kinds == {"test/7": "synthetic", "poster/t1": "real"}
    synth = next(f for f in entry["fields"] if f["ref"] == "test/7")
    assert record["version"] == runs.RECORD_VERSION == 5
    np.testing.assert_allclose(synth["noise_sigma_e"], ka.noise_sigma(lr), rtol=1e-3)
    assert "knee_share_by_input" not in synth["samples"]       # aggregates only
    classes = set(synth["samples"]["class"])
    assert {"saturated", "galaxy core", "star wing"} <= classes
    for key in ("knee_share", "knee_share_local", "knee_share_own", "knee_share_own_local"):
        for share in synth["samples"][key]:
            assert len(share) == len(KNEES) and abs(sum(share) - 1.0) < 1e-3
    agg = entry["aggregate"]
    assert set(agg) == {"synthetic", "real"}
    assert "galaxy core" in agg["synthetic"]["by_class"]["0"]
    split = agg["synthetic"]["by_class"]["0"]["galaxy core"]["knee_share_by_input"]
    assert np.asarray(split).shape == (4, len(KNEES))
    np.testing.assert_allclose(np.asarray(split).sum(axis=1), 1.0, rtol=1e-3)
    local = agg["synthetic"]["by_class"]["0"]["galaxy core"]
    assert len(local["knee_share_local"]) == len(KNEES)
    assert np.asarray(local["knee_share_by_input_local"]).shape == (4, len(KNEES))
    assert len(agg["synthetic"]["cross_band_local"]) == 4
    assert set(agg["real"]["by_class"]["0"]) <= set(ka.REAL_CLASSES)
    assert len(agg["synthetic"]["by_brightness"]["edges_e"]) == len(ka.LOG_EDGES_E)
    # the field explorer's image
    png = runs.field_png(record["id"], runs.slug("universal:member_09"), runs.slug("test/7"),
                         band="VIS", layer="sr")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert cap.ticks[-1][0] == cap.ticks[-1][1]
    assert [r["id"] for r in runs.list_runs()] == ["20261015-000000-abcdef"]


def test_a_uniform_run_samples_every_band_alike_and_keeps_the_truth(tiny, monkeypatch):
    lr, galaxy, star = _synthetic_field()
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [7][:n])
    monkeypatch.setattr(runs, "_synthetic_fields",
                        lambda indices: iter([("test/7", lr, galaxy, star)]))
    runs.job_knee_attribution(_Cap(), run_id="20261015-000004-abcdef", models=["universal:member_09"],
                              synthetic=1, tiles=[], per_class=3, seed=1, ablation=False,
                              sampling="uniform", per_band=40)
    record = runs.get_run("20261015-000004-abcdef")
    assert record["params"]["sampling"] == "uniform" and record["params"]["per_band"] == 40
    samples = record["models"]["universal:member_09"]["fields"][0]["samples"]
    assert samples["band"] == [0] * 40 + [1] * 40 + [2] * 40 + [3] * 40
    np.testing.assert_allclose(samples["weight"], 48 * 48 / 40)
    with np.load(runs.field_path("20261015-000004-abcdef", "universal:member_09", "test/7")) as stored:
        truth = np.asarray(stored["truth"], np.float32)
    np.testing.assert_allclose(truth, galaxy + star, rtol=1e-3)


def test_every_model_samples_the_same_uniform_pixels_of_a_field(tiny, monkeypatch):
    lr, galaxy, star = _synthetic_field()
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [7][:n])
    monkeypatch.setattr(runs, "_synthetic_fields",
                        lambda indices: iter([("test/7", lr, galaxy, star)]))
    monkeypatch.setattr(runs, "_real_lr", lambda ref: lr)
    runs.job_knee_attribution(_Cap(), run_id="20261015-000005-abcdef",
                              models=["universal:member_01", "universal:member_02"], synthetic=1,
                              tiles=["poster/t1", "nexus/t2"], per_class=3, seed=4, ablation=False,
                              sampling="mixed", per_band=10)
    record = runs.get_run("20261015-000005-abcdef")
    first, second = (record["models"][m]["fields"] for m in ("universal:member_01", "universal:member_02"))
    for a, b in zip(first, second, strict=True):
        assert a["ref"] == b["ref"]
        for key in ("band", "y", "x"):
            assert a["samples"][key][:40] == b["samples"][key][:40]      # the uniform draw
    # Fields draw from their own streams.
    assert first[1]["samples"]["y"][:40] != first[2]["samples"]["y"][:40]


def test_a_failing_model_is_recorded_not_fatal(tiny, monkeypatch):
    def load(spec):
        raise ValueError("boom")
    monkeypatch.setattr(runs, "_load", load)
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [])
    result = runs.job_knee_attribution(_Cap(), run_id="20261015-000001-abcdef", models=["universal:member_09"],
                      synthetic=0, tiles=[], per_class=2, seed=0)
    assert result["status"] == "failed"
    assert "boom" in result["errors"]["universal:member_09"]


def test_a_cancelled_run_says_so_and_keeps_its_finished_models(tiny, monkeypatch):
    lr, galaxy, star = _synthetic_field()
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [7][:n])
    monkeypatch.setattr(runs, "_synthetic_fields",
                        lambda indices: iter([("test/7", lr, galaxy, star)]))

    class _CancelOnSecondModel(_Cap):
        def check_cancelled(self):
            if self.ticks:                              # the first model's field is done
                raise JobCancelled("job")

    cap = _CancelOnSecondModel()
    with pytest.raises(JobCancelled):
        runs.job_knee_attribution(cap, run_id="20261015-000003-abcdef",
                                  models=["universal:member_01", "universal:member_02"],
                                  synthetic=1, tiles=[], per_class=2, seed=0)
    record = runs.get_run("20261015-000003-abcdef")
    assert record["status"] == "cancelled" and record["finished"]
    assert list(record["models"]) == ["universal:member_01"]


def test_a_crashed_run_is_recorded_failed_not_running(tiny, monkeypatch):
    def crash(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(runs, "_run_models", crash)
    with pytest.raises(OSError):
        runs.job_knee_attribution(_Cap(), run_id="20261015-000006-abcdef", models=["universal:member_09"],
                                  synthetic=0, tiles=[], per_class=2, seed=0)
    record = runs.get_run("20261015-000006-abcdef")
    assert record["status"] == "failed" and record["finished"]
    assert "disk full" in record["errors"]["_run"]


def test_routes_list_read_and_start_without_starting_on_get(tiny, monkeypatch):
    from euclid_polish_lab.web.jobs import REGISTRY

    spawned = []
    monkeypatch.setattr(REGISTRY, "spawn", lambda label, target, kind=None: spawned.append(
        (label, kind)) or "job-1")
    monkeypatch.setattr(runs, "candidate_models", lambda: [
        {"spec": "universal:member_09", "label": "u9", "kind": "universal", "knees": list(KNEES),
         "depth": 1, "available": True, "reason": None}])
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: list(range(n)))
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    assert client.get("/api/knee-attribution").get_json() == {"runs": []}
    assert client.get("/api/knee-attribution/models").get_json()["models"][0]["spec"] == "universal:member_09"
    assert client.get("/api/knee-attribution/20261015-000000-abcdef").status_code == 404
    assert client.get("/api/knee-attribution/nonsense").status_code == 404
    assert spawned == []                                    # nothing starts on a GET
    r = client.post("/api/knee-attribution", data={"models": "universal:member_09", "synthetic": "3"})
    body = r.get_json()
    assert r.status_code == 200 and body["ok"] and body["job_id"] == "job-1"
    assert runs._RUN_ID.fullmatch(body["run_id"])
    assert spawned == [("knee attribution · 1 model(s) × 3 field(s)", "knee-attribution")]
    r = client.post("/api/knee-attribution", data={"models": "", "synthetic": "3"})
    assert r.status_code == 400 and "at least one" in r.get_json()["error"]


def test_record_is_valid_json_without_nan(tiny, monkeypatch, tmp_path):
    lr, galaxy, star = _synthetic_field(seed=4)
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [0])
    monkeypatch.setattr(runs, "_synthetic_fields", lambda indices: iter([("test/0", lr, galaxy, star)]))
    runs.job_knee_attribution(_Cap(), run_id="20261015-000002-abcdef", models=["universal:member_09"],
             synthetic=1, tiles=[], per_class=2, seed=0)
    text = (tmp_path / "knee_attribution" / "20261015-000002-abcdef.json").read_text()
    json.loads(text)                                      # strict JSON (allow_nan=False wrote it)
    assert "NaN" not in text


def test_the_runs_list_follows_a_rewritten_record(tiny):
    record = {"version": 5, "id": "20261015-000009-abcdef", "status": "running", "params": {"models": ["m"], "seed": 3},
              "models": {}, "errors": {}}
    runs._write(record)
    assert runs.list_runs()[0]["status"] == "running"
    assert runs.list_runs()[0]["seed"] == 3                     # from the cache, still the record's
    runs._write(dict(record, status="done", finished="2026-10-15T00:00:09+00:00"))
    assert runs.list_runs()[0]["status"] == "done"


def _stored_record(run_id, samples):
    return {"version": 3, "id": run_id, "created": "2026-10-15T00:00:00+00:00", "finished": None,
            "status": "running", "params": {"models": ["universal:member_257"], "synthetic": 2,
                                            "tiles": ['a ", "models": {" tile'], "per_class": 4, "seed": 1},
            "models": samples, "errors": {}}


def test_the_list_of_runs_never_parses_the_samples(tiny, monkeypatch):
    runs._write(_stored_record("20261015-000008-abcdef", {"universal:member_257": {"x": [0.5] * 50000}}))
    parsed = []
    loads = json.loads
    monkeypatch.setattr(runs.json, "loads", lambda text: parsed.append(len(text)) or loads(text))
    (row,) = runs.list_runs()
    assert row["id"] == "20261015-000008-abcdef" and row["status"] == "running" and row["finished"] is None
    assert row["models"] == ["universal:member_257"] and row["tiles"] == ['a ", "models": {" tile']
    assert row["sampling"] == "class" and row["per_band"] is None
    assert parsed and max(parsed) < 1000


def test_the_list_of_runs_reads_a_record_in_another_layout_and_skips_a_damaged_one(tiny):
    folder = runs.root()
    folder.mkdir(parents=True)
    record = _stored_record("20261015-000009-abcdef", {"m": {"x": [0.5] * 50000}})
    (folder / "20261015-000009-abcdef.json").write_text(json.dumps(record, indent=1))
    (folder / "20261015-000010-abcdef.json").write_text('{"version": 3, "id"')
    assert [row["id"] for row in runs.list_runs()] == ["20261015-000009-abcdef"]


def test_the_run_route_answers_with_aggregates_and_each_field_on_its_own(tiny, monkeypatch):
    lr, galaxy, star = _synthetic_field()
    monkeypatch.setattr(runs, "synthetic_indices", lambda n: [7][:n])
    monkeypatch.setattr(runs, "_synthetic_fields",
                        lambda indices: iter([("test/7", lr, galaxy, star)]))
    run_id = "20261015-000000-abcdef"
    runs.job_knee_attribution(_Cap(), run_id=run_id, models=["universal:member_09"], synthetic=1,
                              tiles=[], per_class=3, seed=1)
    full = runs.get_run(run_id)["models"]["universal:member_09"]
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    url = f"/api/knee-attribution/{run_id}"
    entry = client.get(url).get_json()["models"]["universal:member_09"]
    assert entry["aggregate"] == full["aggregate"] and entry["knees"] == full["knees"]
    (field,) = entry["fields"]
    assert "samples" not in field and field["ref"] == "test/7"
    assert field["image"] == full["fields"][0]["image"]
    assert field["n_samples"] == len(full["fields"][0]["samples"]["band"])
    assert client.get(url + "?fields=1").get_json() == runs.get_run(run_id)
    one = client.get(url + "/samples?model=universal:member_09&field=test/7").get_json()
    assert one == {**full["fields"][0], "n_samples": field["n_samples"], "model": "universal:member_09"}
    assert client.get(url + "/samples?model=universal:member_09&field=test/8").status_code == 404
    assert client.get(url + "/samples").status_code == 404
    assert client.get("/api/knee-attribution/20261015-000000-000000/samples").status_code == 404


@pytest.mark.parametrize("positions", ["nearest_pixel", "exact"])
def test_the_star_image_has_the_light_of_the_stars(tmp_path, monkeypatch, positions):
    """A star between the pixels is a patch with negative weights, which must stay until the blur."""
    galaxies = np.full((64, 64, 4), 5.0, np.float32)
    for index, (x, y) in enumerate([(30.5, 32.5), (30.25, 32.25), (31.0, 32.0)]):
        stars = np.zeros_like(galaxies)
        deposit_point(stars, x, y, [1e4, 2e4, 3e4, 4e4], positions=positions)
        images = {"dirty": np.zeros((32, 32, 4), np.float32), "hr": galaxies + stars, "clean": galaxies}
        for kind, data in images.items():
            image = Image(data=data, pixel_scale_arcsec=0.1 if kind == "dirty" else 0.05,
                          band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=kind != "dirty")
            image.index = 0
            folder = tmp_path / str(index)
            with open_writer(f"{kind}_test", records_dir=str(folder)) as writer:
                writer.write(image, index=0)
        monkeypatch.setattr(runs, "records_local_dir", lambda folder=folder: str(folder))
        [(_, _, galaxy, star)] = runs._synthetic_fields([0])
        np.testing.assert_allclose(star.sum((0, 1)), [1e4, 2e4, 3e4, 4e4], rtol=2e-3)
        np.testing.assert_allclose(galaxy, 5.0, rtol=1e-4)
        assert star.min() >= 0.0
