"""Archiving a trained model: zip into the tracking store, tombstone, delete here and on FASRC."""
from __future__ import annotations

import os
import zipfile
from types import SimpleNamespace

import pytest

from euclid_polish.config import Config
from euclid_polish_lab import ensemble_registry as er
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.tracking import default_store
from euclid_polish_lab.web.helpers import model_archive, purge_requests
from euclid_polish_lab.web.remote import STATE


class _Cap:
    def tick(self, *a):
        pass


@pytest.fixture
def base(tmp_path, monkeypatch):
    """An empty model folder and an open tracking campaign, without an SSH session."""
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(STATE, "ssh", None)
    default_store().create_campaign("archive test")
    return locations.ensemble_dir()


def _mk_members(base, *idxs):
    for i in idxs:
        d = os.path.join(base, f"member_{i:02d}")
        os.makedirs(d)
        with open(os.path.join(d, "checkpoint"), "w") as f:
            f.write("weights")


def _connect(monkeypatch, run, ckpt_dir):
    monkeypatch.setattr(STATE, "ssh", SimpleNamespace(is_connected=lambda: True, run=run))
    monkeypatch.setattr(model_archive.fasrc_config, "load", lambda: SimpleNamespace(ckpt_dir=ckpt_dir))


def test_archiving_zips_tombstones_and_deletes(base):
    _mk_members(base, 0, 1)
    out = model_archive.job_archive_member(_Cap(), name="member_01")
    assert out["member"] == "member_01" and out["class"] == "member" and out["zip"].endswith(".zip")
    assert not os.path.isdir(os.path.join(base, "member_01"))
    registry = er.load_registry(base)
    assert registry["active"] == ["member_00"]
    assert registry["archived"][0]["name"] == "member_01"
    with zipfile.ZipFile(os.path.join(default_store().current_dir, "models", out["zip"])) as archive:
        assert "checkpoint" in archive.namelist()
    log = default_store().read_log()
    assert "member_01" in log and "FASRC copy:" in log
    assert "NOT deleted on FASRC" in out["remote"]                # no session: flagged, not hidden
    assert purge_requests.read_pending()["reasons"] == ["archived member_01"]


def test_archiving_deletes_the_fasrc_copy_when_connected(base, monkeypatch):
    _mk_members(base, 0, 1)
    ran = []
    _connect(monkeypatch, lambda cmd, timeout=0: ran.append(cmd) or (0, "", ""),
             "/n/netscratch/lab/user/EuclidPolish/ckpt/wdsr")
    out = model_archive.job_archive_member(_Cap(), name="member_01")
    assert "deleted on FASRC" in out["remote"]
    assert ran == ["rm -rf /n/netscratch/lab/user/EuclidPolish/ckpt/ensemble/member_01"]


def test_the_remote_delete_refuses_an_unsafe_path(base, monkeypatch):
    _connect(monkeypatch, lambda cmd, timeout=0: pytest.fail("rm must not run"), "ckpt/wdsr")
    assert "refused unsafe path" in model_archive._delete_remote_member("member_01")


def test_bad_names_are_refused(base):
    _mk_members(base, 0)
    with pytest.raises(RuntimeError, match="invalid member name"):
        model_archive.job_archive_member(_Cap(), name="../../etc")
    with pytest.raises(RuntimeError, match="not an active"):
        model_archive.job_archive_member(_Cap(), name="member_09")


def test_archiving_requires_a_campaign(base, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking2"))
    _mk_members(base, 3)
    with pytest.raises(RuntimeError, match="Notebook › Log"):
        model_archive.job_archive_member(_Cap(), name="member_03")
