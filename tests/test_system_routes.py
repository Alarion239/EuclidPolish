"""The console's system facts (System › Code and Storage, ``helpers/system_facts.py``) and
the Home health checks (``helpers/health.py``), with their addresses.

Everything here is local and must work offline; nothing touches FASRC.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

from euclid_polish.config import Config
from euclid_polish.sky.observation.noise import NOISE_MODEL
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish_lab.web import fasrc_config, fasrc_fetcher
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.helpers import health, system_alerts, system_facts
from euclid_polish_lab.web.jobs import REGISTRY
from tests._stand_ins import wait_for_job

GIB = 1024 ** 3
Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture(autouse=True)
def _fresh_state(tmp_path, monkeypatch):
    """A private disk-usage cache file and no memoised checks."""
    monkeypatch.setattr(system_facts, "DISK_USAGE_CACHE_PATH", str(tmp_path / "cache" / "disk.json"))
    monkeypatch.setattr(system_facts, "_DISK_CACHE", None)
    monkeypatch.setattr(health, "_ALERTS", None)


# ---------------------------------------------------------------------------
# free space
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("free", "total", "level"), [
    (200 * GIB, 460 * GIB, "ok"),
    (19 * GIB, 460 * GIB, "warn"),       # the laptop today: 96 % used, 19 GiB free
    (30 * GIB, 600 * GIB, "warn"),       # plenty of GiB but ≥ 95 % used
    (9 * GIB, 460 * GIB, "bad"),         # below the experiments' floor
    (0, 0, "unknown"),
])
def test_disk_level_thresholds(free, total, level):
    assert system_facts.disk_level(free, total) == level


def test_system_reports_runtime_and_free_space(client, monkeypatch):
    monkeypatch.setattr(system_facts.shutil, "disk_usage", lambda _p: Usage(460 * GIB, 441 * GIB, 19 * GIB))
    body = client.get("/api/system").get_json()
    assert body["python"]["version"] == platform.python_version()
    assert body["platform"]["system"] == platform.system()
    assert "flask" in body["packages"]
    disk = body["disk"]
    assert disk["free_bytes"] == 19 * GIB and disk["total_bytes"] == 460 * GIB
    assert disk["level"] == "warn"
    assert disk["warn_below_bytes"] == system_facts.DISK_WARN_FREE_BYTES
    assert disk["bad_below_bytes"] == system_facts.DISK_BAD_FREE_BYTES
    assert body["experiments"]["cache_budget_bytes"] > 0
    assert body["experiments"]["min_free_bytes"] > 0


def test_system_get_never_starts_a_job(client, monkeypatch):
    spawned = []
    monkeypatch.setattr(system_facts, "spawn_disk_usage_refresh", lambda: spawned.append(1) or "x")
    roots = client.get("/api/system").get_json()["roots"]
    assert spawned == []
    assert roots["items"] == [] and roots["computed_at"] is None
    assert roots["stale"] is True and roots["refresh_job"] is None


def test_system_get_reports_the_fetch_cache_budget_without_measuring(client, monkeypatch):
    monkeypatch.setattr(fasrc_fetcher, "cache_usage",
                        lambda: (_ for _ in ()).throw(AssertionError("a GET must not walk")))
    cache = client.get("/api/system").get_json()["fasrc_cache"]
    assert cache["budget_bytes"] == Config.WebFetch.MAX_CACHE_BYTES
    assert cache["pinned_bytes"] is None and cache["evictable_bytes"] is None
    assert cache["measured_at"] is None


# ---------------------------------------------------------------------------
# disk usage per data root (a job; cached)
# ---------------------------------------------------------------------------

def _tree(tmp_path):
    data = tmp_path / "data"
    (data / "vis" / "ensemble").mkdir(parents=True)
    (data / "vis" / "ensemble" / "a.npy").write_bytes(b"x" * 1000)
    (data / "vis" / "b.png").write_bytes(b"x" * 24)
    (data / "euclid_psf").mkdir()
    (data / "euclid_psf" / "p.fits").write_bytes(b"x" * 500)
    (data / "loose.txt").write_bytes(b"x" * 7)
    ckpt = tmp_path / "ckpt" / "wdsr"
    ckpt.mkdir(parents=True)
    (tmp_path / "ckpt" / "ensemble").mkdir()
    (tmp_path / "ckpt" / "ensemble" / "m.index").write_bytes(b"x" * 300)
    return data


def test_measure_tree_counts_bytes_and_files_without_following_links(tmp_path):
    data = _tree(tmp_path)
    (data / "vis" / "link").symlink_to(data / "euclid_psf")
    out = system_facts.measure_tree(str(data / "vis"))
    assert out["bytes"] == 1024 and out["files"] == 2
    assert system_facts.measure_tree(str(tmp_path / "missing")) == {"bytes": 0, "files": 0, "exists": False}


def test_refresh_job_measures_every_root_and_caches_it(client, tmp_path, monkeypatch):
    data = _tree(tmp_path)
    monkeypatch.setattr(Config, "DATA_DIR", str(data))
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt" / "wdsr"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(Config, "FASRC_CACHE_DIR", str(data / "_fasrc_cache"))
    monkeypatch.setattr(system_facts, "REPO_ROOT", str(tmp_path))
    started = client.post("/api/system/disk-usage/refresh").get_json()
    assert started["ok"] is True
    job = wait_for_job(started["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["kind"] == system_facts.DISK_USAGE_JOB_KIND
    roots = client.get("/api/system").get_json()["roots"]
    assert roots["stale"] is False and roots["computed_at"]
    by_id = {item["id"]: item for item in roots["items"]}
    assert by_id["data/vis"]["bytes"] == 1024
    assert by_id["data/euclid_psf"]["bytes"] == 500
    assert by_id["ckpt"]["bytes"] == 300
    assert by_id["tracking"]["exists"] is False
    # biggest first
    sizes = [item["bytes"] for item in roots["items"]]
    assert sizes == sorted(sizes, reverse=True)
    assert roots["total_bytes"] == sum(sizes)
    # persisted: a restart (cleared memory) still shows the last numbers
    monkeypatch.setattr(system_facts, "_DISK_CACHE", None)
    again = client.get("/api/system").get_json()["roots"]
    assert {i["id"] for i in again["items"]} == set(by_id)
    assert json.loads(open(system_facts.DISK_USAGE_CACHE_PATH).read())["items"]


def test_refresh_splits_the_fetch_cache_into_pinned_and_evictable_bytes(client, tmp_path, monkeypatch):
    """System › Storage: the synced dataset mirrors (records, star catalog)
    are pinned in the fetch cache, so only the rest counts against its cap."""
    data = _tree(tmp_path)
    cache = data / "_fasrc_cache"
    remote = cache / "n" / "data"
    (remote / "images" / "records_v2").mkdir(parents=True)
    (remote / "images" / "records_v2" / "hr_test.tfrecord").write_bytes(b"x" * 700)
    (remote / "images" / "records_v2_local_backup_20260919").mkdir()
    (remote / "images" / "records_v2_local_backup_20260919" / "hr_test.tfrecord").write_bytes(b"x" * 90)
    (remote / "euclid_stars").mkdir()
    (remote / "euclid_stars" / "stars.csv").write_bytes(b"x" * 50)
    (remote / "euclid_psf").mkdir()
    (remote / "euclid_psf" / "euclid_psf_VIS.fits").write_bytes(b"x" * 200)
    monkeypatch.setattr(Config, "DATA_DIR", str(data))
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt" / "wdsr"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(Config, "FASRC_CACHE_DIR", str(cache))
    monkeypatch.setattr(fasrc_config, "load", lambda: fasrc_config.FasrcConfig(data_dir="/n/data"))
    monkeypatch.setattr(system_facts, "REPO_ROOT", str(tmp_path))

    job = wait_for_job(client.post("/api/system/disk-usage/refresh").get_json()["job_id"])
    assert job["status"] == "done", job["error"]
    body = client.get("/api/system").get_json()

    fetch = body["fasrc_cache"]
    assert fetch["pinned_bytes"] == 750 and fetch["evictable_bytes"] == 290
    assert fetch["total_bytes"] == 1040
    assert fetch["budget_bytes"] == Config.WebFetch.MAX_CACHE_BYTES
    assert fetch["measured_at"] == body["roots"]["computed_at"]
    assert {p["id"]: p["bytes"] for p in fetch["pinned"]} == {"records": 700, "stars-catalog": 50}
    item = next(i for i in body["roots"]["items"] if i["id"] == "data/_fasrc_cache")
    assert item["bytes"] == 1040
    assert item["pinned_bytes"] == 750 and item["evictable_bytes"] == 290


def test_refresh_runs_one_job_at_a_time(client, monkeypatch):
    gate = []
    monkeypatch.setattr(system_facts, "compute_disk_usage",
                        lambda progress=None: (gate.append(1), time.sleep(0.3),
                                               {"computed_at": "x", "items": []})[-1])
    first = client.post("/api/system/disk-usage/refresh").get_json()["job_id"]
    second = client.post("/api/system/disk-usage/refresh").get_json()["job_id"]
    assert first == second
    assert client.get("/api/system").get_json()["roots"]["refresh_job"] == first
    wait_for_job(first)


def test_old_cache_reads_stale(client, monkeypatch):
    os.makedirs(os.path.dirname(system_facts.DISK_USAGE_CACHE_PATH), exist_ok=True)
    with open(system_facts.DISK_USAGE_CACHE_PATH, "w") as fh:
        json.dump({"computed_at": "2020-01-01T00:00:00+00:00", "computed_ts": 1.0,
                   "items": [{"id": "data/vis", "bytes": 5}]}, fh)
    roots = client.get("/api/system").get_json()["roots"]
    assert roots["stale"] is True and roots["items"][0]["id"] == "data/vis"


# ---------------------------------------------------------------------------
# Home health checks
# ---------------------------------------------------------------------------

def _only(monkeypatch, **checks):
    """Replace the check list with the given callables (id → fn)."""
    monkeypatch.setattr(health, "CHECKS", tuple((key, key, check) for key, check in checks.items()))


def _check(state, **extra):
    return lambda: {"state": state, "title": f"{state} title", "detail": "d", "to": "/x", **extra}


def test_alerts_list_only_warn_and_bad_checks(client, monkeypatch):
    _only(monkeypatch, a=_check("ok"), b=_check("warn"), c=_check("bad"), d=_check("unknown"))
    body = client.get("/api/system/alerts").get_json()
    assert [c["id"] for c in body["checks"]] == ["a", "b", "c", "d"]
    assert [a["id"] for a in body["alerts"]] == ["c", "b"]        # worst first
    assert body["counts"] == {"bad": 1, "warn": 1, "ok": 1, "unknown": 1}
    assert body["computed_at"]


def test_a_failing_check_reads_unknown_not_500(client, monkeypatch):
    def boom():
        raise RuntimeError("records dir unreadable")
    _only(monkeypatch, fine=_check("ok"), broken=boom)
    r = client.get("/api/system/alerts")
    assert r.status_code == 200
    broken = next(c for c in r.get_json()["checks"] if c["id"] == "broken")
    assert broken["state"] == "unknown" and "records dir unreadable" in broken["detail"]


def test_alerts_are_memoised_until_fresh(client, monkeypatch):
    calls = []
    _only(monkeypatch, a=lambda: calls.append(1) or {"state": "ok", "title": "t"})
    client.get("/api/system/alerts")
    client.get("/api/system/alerts")
    assert len(calls) == 1
    client.get("/api/system/alerts?fresh=1")
    assert len(calls) == 2


def test_loop_route_serves_the_staleness_service_and_never_starts_a_job(client, monkeypatch):
    """GET /api/system/loop is the one staleness service Home's Loop and
    System › Lineage read: it passes ?fresh=1 through and starts nothing."""
    seen = []

    def loop_payload(*, fresh=False):
        seen.append(fresh)
        return {"stages": [{"id": "records", "state": "stale"}]}

    monkeypatch.setattr(system_alerts, "loop_payload", loop_payload)
    before = len(REGISTRY.list())
    body = client.get("/api/system/loop").get_json()
    assert body["stages"] == [{"id": "records", "state": "stale"}]
    client.get("/api/system/loop?fresh=1")
    assert seen == [False, True]
    assert len(REGISTRY.list()) == before


def test_disk_check(monkeypatch):
    monkeypatch.setattr(system_facts.shutil, "disk_usage", lambda _p: Usage(460 * GIB, 441 * GIB, 19 * GIB))
    check = health.check_disk()
    assert check["state"] == "warn" and "19.0 GiB free" in check["title"]
    assert check["to"] == "/system/storage"
    monkeypatch.setattr(system_facts.shutil, "disk_usage", lambda _p: Usage(460 * GIB, 300 * GIB, 160 * GIB))
    assert health.check_disk()["state"] == "ok"


def _layer(states):
    return {"features": [{"props": {"state": s}} for s in states]}


def test_real_sr_check_counts_production_states(monkeypatch):
    layers = {"nexus-tiles": _layer(["stale"] * 445), "real-fields": _layer(["missing"] * 100),
              "real-tiles": _layer(["current", "stale"]), "poster": _layer(["stale"] * 4),
              "pairs": _layer([])}
    monkeypatch.setattr(health.sky_atlas, "layer_features", lambda lid: layers[lid])
    check = health.check_real_sr()
    assert check["state"] == "warn"
    assert check["facts"]["stale"] == 450 and check["facts"]["current"] == 1
    by = {s["source"]: s for s in check["facts"]["sources"]}
    assert by["nexus"] == {"source": "nexus", "label": "NEXUS tiles", "current": 0, "stale": 445, "missing": 0}
    assert "450" in check["title"] and check["to"] == "/sky/targets"


def test_real_sr_check_is_ok_when_everything_is_current(monkeypatch):
    monkeypatch.setattr(health.sky_atlas, "layer_features",
                        lambda lid: _layer(["current"] if lid == "nexus-tiles" else []))
    assert health.check_real_sr()["state"] == "ok"


def _spec(spec, available, reason=None, members=()):
    return SimpleNamespace(spec=spec, available=available, reason=reason,
                           member_labels=tuple(members))


def _universal_summary(available, reason=None):
    return lambda specs=None: {"kind": "universal", "spec": "universal:member_257",
                               "name": "member_257", "label": "257", "available": available,
                               "reason": reason}


def test_production_check_names_the_universal_production(monkeypatch):
    monkeypatch.setattr(health.model_list, "list_specs",
                        lambda: [_spec("production", True)])
    monkeypatch.setattr(health.model_list, "production_summary", _universal_summary(True))
    ok = health.check_production()
    assert ok["state"] == "ok" and ok["title"] == "Production is 257"
    assert ok["to"] == "/models/universal"
    assert ok["facts"] == {"model": "universal:member_257", "label": "257"}


def test_production_check_warns_when_the_universal_production_cannot_run(monkeypatch):
    monkeypatch.setattr(health.model_list, "list_specs",
                        lambda: [_spec("production", False, "member_257 has no checkpoint")])
    monkeypatch.setattr(health.model_list, "production_summary",
                        _universal_summary(False, "member_257 has no checkpoint"))
    check = health.check_production()
    assert check["state"] == "warn" and "cannot run" in check["title"]
    assert check["detail"] == "member_257 has no checkpoint"
    assert check["to"] == "/models/universal" and check["facts"]["label"] == "257"


def test_production_check_warns_without_a_universal_production(monkeypatch):
    monkeypatch.setattr(health.model_list, "list_specs",
                        lambda: [_spec("production", False, "no model is production")])
    monkeypatch.setattr(health.model_list, "production_summary", lambda specs=None: {
        "kind": None, "spec": "production", "name": None, "label": "Production",
        "available": False, "reason": "no model is production"})
    check = health.check_production()
    assert check["state"] == "warn" and check["title"] == "No universal model is production"
    assert check["to"] == "/models/universal" and "facts" not in check
    # no production spec in the list at all
    monkeypatch.setattr(health.model_list, "list_specs", lambda: [])
    assert health.check_production()["state"] == "warn"


@pytest.fixture
def ensemble_dirs(tmp_path, monkeypatch):
    scores = tmp_path / "vis" / "ensemble" / "starfull" / "universal"
    scores.mkdir(parents=True)
    monkeypatch.setattr(health, "scores_dir", lambda: str(scores))
    monkeypatch.setattr(health.tile_experiments, "records_root", lambda: tmp_path / "experiments")
    return SimpleNamespace(scores=scores)


def test_records_noise_check(tmp_path, monkeypatch):
    for name in ("dirty_validate", "dirty_test"):
        (tmp_path / f"{name}.tfrecord").write_bytes(b"x")
    monkeypatch.setattr(health, "records_local_dir", lambda: str(tmp_path))
    seen = {"dirty_validate": Config.NOISE_MODEL, "dirty_test": "noise-v3"}
    monkeypatch.setattr(health, "record_noise_model",
                        lambda path: seen[os.path.basename(path).removesuffix(".tfrecord")])
    check = health.check_records_noise()
    assert check["state"] == "bad" and "dirty_test" in check["detail"] and "noise-v3" in check["detail"]
    seen["dirty_test"] = Config.NOISE_MODEL
    assert health.check_records_noise()["state"] == "ok"
    seen.update(dirty_test=None, dirty_validate=None)
    unknown = health.check_records_noise()
    assert unknown["state"] == "unknown" and "provenance" in unknown["detail"]
    # honest about its reach: FASRC-only splits are never examined
    assert "dirty_train" in unknown["detail"] and unknown["facts"]["local_only"] is True


def test_records_noise_check_follows_the_generator_not_the_config_copy(tmp_path, monkeypatch):
    # Records carry the name the generator stamps; writing the Config copy must not make them look stale.
    (tmp_path / "dirty_validate.tfrecord").write_bytes(b"x")
    monkeypatch.setattr(health, "records_local_dir", lambda: str(tmp_path))
    monkeypatch.setattr(health, "record_noise_model", lambda path: ObservationSimulatorConfig().noise_model)
    monkeypatch.setattr(Config, "NOISE_MODEL", "an-edited-copy")
    check = health.check_records_noise()
    assert check["state"] == "ok" and check["facts"]["noise_model"] == NOISE_MODEL


def test_console_reads_the_observation_homes_not_the_config_copies():
    # Config's NOISE_MODEL, SATURATION_* and Color are copies; the console reads their homes.
    copies = re.compile(r"Config\.(NOISE_MODEL|Color|SATURATION_MASK_PROB_BRIGHT|SATURATION_MASK_RAMP_WELL_RATIOS"
                        r"|SATURATION_EXTENDED_WELL_FACTOR)\b")
    web = Path(health.__file__).parents[1]
    readers = sorted(f"{path.relative_to(web)}:{number}" for path in web.rglob("*.py")
                     for number, line in enumerate(path.read_text().splitlines(), 1) if copies.search(line))
    assert readers == []


def test_records_noise_check_without_records(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "records_local_dir", lambda: str(tmp_path / "none"))
    assert health.check_records_noise()["state"] == "unknown"


def test_tracking_check_flags_results_newer_than_the_last_entry(tmp_path, monkeypatch, ensemble_dirs):
    tracking = tmp_path / "tracking"
    (tracking / "current").mkdir(parents=True)
    (tracking / "current" / "log.md").write_text(
        "# notebook\n\n## 2026-09-20T10:00:00Z\n\nold\n\n## 2026-09-21T14:42:29Z\n\nlast\n")
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tracking))
    index = ensemble_dirs.scores / "index.json"
    index.write_text(json.dumps({"schema": 1, "models": {}}))
    stamp = time.mktime(time.strptime("2026-09-25 12:00", "%Y-%m-%d %H:%M"))
    os.utime(index, (stamp, stamp))
    check = health.check_tracking()
    assert check["state"] == "warn"
    assert check["facts"]["last_entry"].startswith("2026-09-21T14:42:29")
    assert "universal scores" in check["detail"]
    assert [row["label"] for row in check["facts"]["unlogged"]] == ["universal scores"]
    assert check["to"] == "/notebook/log"
    old = time.mktime(time.strptime("2026-09-19 12:00", "%Y-%m-%d %H:%M"))
    os.utime(index, (old, old))
    assert health.check_tracking()["state"] == "ok"


def test_tracking_check_without_a_log(tmp_path, monkeypatch, ensemble_dirs):
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "nothing"))
    assert health.check_tracking()["state"] == "unknown"


def test_last_log_entry_parses_iso_headings():
    text = "## 2026-09-21T01:36:56Z\n\nx\n## not a date\n## 2026-09-21T14:42:29Z\n"
    assert health.last_log_entry(text).isoformat().startswith("2026-09-21T14:42:29")
    assert health.last_log_entry("no headings") is None


def test_every_default_check_answers_on_an_empty_checkout(client):
    body = client.get("/api/system/alerts").get_json()
    ids = [c["id"] for c in body["checks"]]
    assert ids == ["disk", "real-sr", "production", "records-noise", "tracking"]
    for check in body["checks"]:
        assert check["state"] in {"ok", "warn", "bad", "unknown"}
        assert check["title"]
