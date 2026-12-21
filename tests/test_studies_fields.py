"""Attached study fields (``euclid_polish_lab/studies/fields.py`` + ``cache.py``): fetched from
holylabs into the bounded LRU cache, verified by sha256, with the disk margin. The remote is a
local directory."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

from euclid_polish_lab.io import disk
from euclid_polish_lab.studies import cache as study_cache
from euclid_polish_lab.studies import fields
from tests._studies_fixtures import (
    REMOTE_FIELDS,
    STUDY_ID,
    field_record,
    place_study,
    saved_product,
)

CORE = ["field.json", "truth.json", "lr", "hr", "mean", "gate"]


@pytest.fixture
def remote(tmp_path, monkeypatch):
    return place_study(tmp_path, monkeypatch)


def _fetch(remote, record, cache, products=None):
    return fields.fetch_field(remote, STUDY_ID, record, f"{REMOTE_FIELDS}/{record['fid']}", cache,
                              products=products)


def _is_cached(cache, study_id, fid, names, products):
    return set(names) <= cache.cached_products(study_id, fid, products)


def test_fetch_pulls_the_core_products_verified(remote, tmp_path):
    record = field_record("test-00001")
    cache = study_cache.FieldCache(tmp_path / "cache")
    out = _fetch(remote, record, cache)
    assert sorted(out["fetched"]) == sorted(CORE) and out["skipped"] == []
    assert _is_cached(cache, STUDY_ID, "test-00001", fields.core_products(record), record["products"])
    assert not _is_cached(cache, STUDY_ID, "test-00001", ["member_01"], record["products"])
    np.testing.assert_array_equal(cache.load(STUDY_ID, "test-00001", "hr"), saved_product("test-00001", "hr"))
    # Every pull is one product file, never the whole field directory.
    assert all(p.rsplit("/", 1)[-1].endswith((".npz", ".json")) for p in remote.pulled)
    # A second fetch is a cache hit (no transfer).
    before = list(remote.pulled)
    assert _fetch(remote, record, cache)["fetched"] == []
    assert remote.pulled == before


def test_members_are_fetched_explicitly(remote, tmp_path):
    record = field_record("test-00001")
    cache = study_cache.FieldCache(tmp_path / "cache")
    _fetch(remote, record, cache)
    out = _fetch(remote, record, cache, products=["member_02"])
    assert out["fetched"] == ["member_02"]
    np.testing.assert_array_equal(cache.load(STUDY_ID, "test-00001", "member_02"),
                                  saved_product("test-00001", "member_02"))
    with pytest.raises(ValueError):
        _fetch(remote, record, cache, products=["member_99"])


def test_fetch_all_members_that_fit(remote, tmp_path):
    record = field_record("test-00001")
    member = record["products"]["member_01"]["bytes"]
    core = sum(record["products"][name]["bytes"] for name in CORE)
    cache = study_cache.FieldCache(tmp_path / "cache", budget=core + 2 * member + member // 2)
    _fetch(remote, record, cache)
    out = _fetch(remote, record, cache, products="members")
    assert out["fetched"] == ["member_01", "member_02"] and out["skipped"] == ["member_03"]
    assert _is_cached(cache, STUDY_ID, "test-00001", fields.core_products(record), record["products"])


def test_fetch_rejects_a_corrupted_remote_copy(remote, tmp_path):
    record = field_record("test-00001")
    remote_file = remote.local(f"{REMOTE_FIELDS}/test-00001/mean.npz")
    remote_file.write_bytes(remote_file.read_bytes()[:-3] + b"xyz")
    cache = study_cache.FieldCache(tmp_path / "cache")
    with pytest.raises(fields.FetchError, match="mean"):
        _fetch(remote, record, cache)
    assert not _is_cached(cache, STUDY_ID, "test-00001", ["mean"], record["products"])
    assert not (cache.field_dir(STUDY_ID, "test-00001") / "mean.npz").exists()


def test_the_budget_evicts_least_recently_used_products_of_other_fields(remote, tmp_path):
    a = field_record("test-00000")
    b = field_record("test-00001")
    core = sum(a["products"][name]["bytes"] for name in CORE)
    cache = study_cache.FieldCache(tmp_path / "cache", budget=int(core * 1.6))
    _fetch(remote, a, cache)
    _fetch(remote, b, cache)
    assert _is_cached(cache, STUDY_ID, "test-00001", fields.core_products(b), b["products"])
    assert not _is_cached(cache, STUDY_ID, "test-00000", fields.core_products(a), a["products"])
    assert cache.total() <= cache.budget


def test_a_product_larger_than_the_budget_is_refused(remote, tmp_path):
    record = field_record("test-00000")
    cache = study_cache.FieldCache(tmp_path / "cache", budget=100)
    with pytest.raises(disk.DiskSpaceError):
        _fetch(remote, record, cache)


def test_fetch_refuses_to_break_the_disk_margin(remote, tmp_path, monkeypatch):
    record = field_record("test-00000")
    cache = study_cache.FieldCache(tmp_path / "cache")
    monkeypatch.setattr(disk, "free_bytes",
                        lambda _path: disk.MIN_FREE_BYTES + 100)
    with pytest.raises(disk.DiskSpaceError):
        _fetch(remote, record, cache)


def test_the_lru_follows_local_use_not_upload_time(remote, tmp_path):
    b = field_record("test-00001")                             # uploaded first …
    old = 1_000_000_000
    for path in remote.local(f"{REMOTE_FIELDS}/test-00001").iterdir():
        os.utime(path, (old, old))                           # … long ago
    a = field_record("test-00000")
    c = field_record("test-00002")
    core = sum(a["products"][name]["bytes"] for name in CORE)
    cache = study_cache.FieldCache(tmp_path / "cache", budget=int(core * 2.5))
    _fetch(remote, a, cache)                                    # used first locally
    time.sleep(0.01)
    _fetch(remote, b, cache)
    _fetch(remote, c, cache)
    assert fields.core_products(b) and _is_cached(cache, STUDY_ID, "test-00001",
                                                        fields.core_products(b), b["products"])
    assert not _is_cached(cache, STUDY_ID, "test-00000", fields.core_products(a), a["products"])


def test_reservations_keep_two_jobs_inside_the_margin(remote, tmp_path, monkeypatch):
    monkeypatch.setattr(disk, "free_bytes",
                        lambda _path: disk.MIN_FREE_BYTES + 1000)
    with study_cache.claim(tmp_path, 800):
        with pytest.raises(disk.DiskSpaceError), study_cache.claim(tmp_path, 800):
            pass                                             # 800 + 800 > 1000 spare
        with study_cache.claim(tmp_path, 150):
            pass
    with study_cache.claim(tmp_path, 1000):                  # every reservation was given back
        pass
