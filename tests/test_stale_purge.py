"""The automatic purge of stale network outputs: the durable request flag, the
idle-time job the registry hook starts, and what the purge deletes."""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.web.helpers import purge_requests, stale_purge
from euclid_polish_lab.web.jobs import JobRegistry
from tests._model_fixtures import write_member


def test_requests_accumulate_and_clear_only_with_their_token():
    assert purge_requests.read_pending() is None
    purge_requests.request_stale_purge("archived member_03")
    first = purge_requests.read_pending()
    purge_requests.request_stale_purge("pulled member_04")
    second = purge_requests.read_pending()

    assert second["reasons"] == ["archived member_03", "pulled member_04"]
    assert purge_requests.clear_pending(first["requested_at"]) is False   # newer request
    assert purge_requests.clear_pending(second["requested_at"]) is True
    assert purge_requests.read_pending() is None


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(tmp_path / "inference"))
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt" / "wdsr"))
    base = Path(locations.ensemble_dir())
    write_member(base, 1)
    ensemble_registry.add_universal_entry(str(base), "257")
    write_member(base, 257)
    return base


def _cached(base: Path, number: int, fingerprint: str | None) -> Path:
    """A cached SR of model ``number``, made by the checkpoint ``fingerprint``."""
    folder = locations.member_cache_dir("nexus", "t1")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"member_{number:02d}.npy"
    np.save(path, np.zeros(4, np.float32))
    path.with_suffix(".json").write_text(json.dumps(
        {"label": f"{number:02d}·psnr", "member_fingerprint": fingerprint}))
    return path


def test_the_purge_deletes_the_outputs_of_replaced_and_departed_checkpoints(env):
    current = _cached(env, 257, ensemble_registry.member_fingerprint(str(env / "member_257")))
    replaced = _cached(env, 1, "ckpt-1:1:1")
    departed = _cached(env, 9, "ckpt-9:1:1")

    report = stale_purge.purge_stale_caches()

    assert report["bytes_freed"] > 0 and report["files_deleted"] == 4
    assert report["member_sr_cache"]["members"] == ["01·psnr", "09·psnr"]
    assert current.is_file() and not replaced.exists() and not departed.exists()


def test_a_folder_without_checkpoints_purges_nothing(env):
    cached = _cached(env, 1, "ckpt-1:1:1")
    shutil.rmtree(env)

    assert stale_purge.purge_stale_caches()["bytes_freed"] == 0 and cached.is_file()


def test_the_hook_starts_the_purge_only_when_the_registry_is_idle(monkeypatch):
    registry = JobRegistry()
    ran = threading.Event()
    monkeypatch.setattr(stale_purge, "purge_stale_caches",
                        lambda progress=None: (ran.set(), _empty_report())[1])
    registry.add_finish_hook(lambda job: stale_purge.on_job_finished(job, registry))
    release = threading.Event()
    registry.spawn("blocker", lambda _cap: release.wait(2))
    purge_requests.request_stale_purge("archived member_03")
    registry.spawn("archive", lambda _cap: None)
    time.sleep(0.1)
    assert not ran.is_set()                          # the blocker still runs

    release.set()
    assert ran.wait(2)
    _wait_idle(registry)
    assert purge_requests.read_pending() is None
    assert [j["label"] for j in registry.list() if j["kind"] == stale_purge.JOB_KIND] \
        == [stale_purge.JOB_LABEL]


def test_a_failing_purge_does_not_restart_itself(monkeypatch):
    registry = JobRegistry()
    calls = []

    def failing(progress=None):
        calls.append(1)
        raise RuntimeError("disk error")

    monkeypatch.setattr(stale_purge, "purge_stale_caches", failing)
    registry.add_finish_hook(lambda job: stale_purge.on_job_finished(job, registry))
    purge_requests.request_stale_purge("pulled member_04")
    registry.spawn("pull", lambda _cap: None)
    _wait_idle(registry)
    time.sleep(0.1)

    assert calls == [1]
    assert purge_requests.read_pending() is not None   # retried after the next job


def _empty_report():
    return {"bytes_freed": 0, "files_deleted": 0,
            "member_sr_cache": {"bytes_freed": 0, "files_deleted": 0, "members": []}}


def _wait_idle(registry):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        time.sleep(0.01)
        if not any(j["status"] == "running" for j in registry.list(summary=True)):
            return
    raise AssertionError("registry did not go idle")
