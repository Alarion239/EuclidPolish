"""Tests for euclid_polish_lab.catalog.catalog_object.CatalogObject."""
import os

import numpy as np

import euclid_polish_lab.catalog.catalog_object as catalog_mod
from euclid_polish.provenance.store import ProvStore
from euclid_polish_lab.catalog.catalog_object import (
    CatalogObject,
    by_status,
    merge_new,
    next_id,
    summarize,
)


def _obj(i=0, ra=10.0, dec=-5.0, mag=18.0):
    return CatalogObject(ra=ra, dec=dec, id=i, magnitude=mag,
                         flux_psf_uJy=123.0, fluxerr_psf_uJy=4.0)


def test_defaults_and_kind():
    o = CatalogObject(ra=1.0, dec=2.0)
    assert o.kind == "star"
    assert o.id is None
    assert not o.is_valid() and not o.is_corrupted()


def test_flag_set_read_and_supersede():
    o = _obj()
    o.set_valid(64, band="VIS")
    assert o.is_valid(64, "VIS") and o.is_valid(band="VIS")  # size=None → any
    assert o.valid_sizes("VIS") == [64]
    assert o.valid_bands() == ["VIS"]
    # corrupted supersedes valid for that (band,size)
    o.set_corrupted(64, "VIS")
    assert o.is_corrupted(64, "VIS") and not o.is_valid(64, "VIS")
    # a fresh valid clears corrupted again
    o.set_valid(64, "VIS")
    assert o.is_valid(64, "VIS") and not o.is_corrupted(64, "VIS")


def test_download_failed_flag():
    o = _obj()
    o.set_download_failed(64)
    assert o.is_download_failed(64) and o.has_any("download_failed")
    o.clear_download_failed(64)
    assert not o.is_download_failed(64)


def test_to_row_from_row_roundtrip():
    o = _obj(i=3, ra=0.0, dec=0.0)
    o.kind = "galaxy"
    o.set_valid(64, "VIS")
    o.set_corrupted(128, "Y_E")
    back = CatalogObject.from_row(o.to_row())
    assert (back.id, back.ra, back.dec, back.kind) == (3, 0.0, 0.0, "galaxy")
    assert back.flux_psf_uJy == 123.0
    assert back.is_valid(64, "VIS") and back.is_corrupted(128, "Y_E")


def test_write_read_roundtrip_and_stable_prov(tmp_path, monkeypatch):
    store = ProvStore(str(tmp_path / "prov"))
    monkeypatch.setattr(catalog_mod, "default_store", lambda: store)
    path = str(tmp_path / "stars.csv")
    objs = [_obj(0, ra=0.0, dec=0.0), _obj(1)]
    objs[0].kind = "galaxy"
    objs[0].set_valid(64, "VIS")
    CatalogObject.write(objs, path)
    assert os.path.exists(path)
    pid = CatalogObject.prov_id(path)
    assert pid is not None

    back = CatalogObject.read(path)
    assert sorted(o.id for o in back) == [0, 1]
    first = next(o for o in back if o.id == 0)
    assert (first.ra, first.dec, first.kind) == (0.0, 0.0, "galaxy")
    assert first.is_valid(64, "VIS")

    # rewriting reuses the same provenance id
    CatalogObject.write(back, path)
    assert CatalogObject.prov_id(path) == pid


def test_legacy_row_without_kind_defaults_to_star():
    obj = CatalogObject.from_row({"id": 7, "ra": 1.0, "dec": 2.0})
    assert obj.kind == "star"


def test_read_missing_file_is_empty(tmp_path):
    assert CatalogObject.read(str(tmp_path / "nope.csv")) == []


def test_next_id():
    assert next_id([]) == 0
    assert next_id([_obj(0), _obj(4), _obj(2)]) == 5


def test_merge_new_dedupes_and_assigns_ids():
    existing = [CatalogObject(ra=10.0, dec=-5.0, id=0)]
    candidates = [
        CatalogObject(ra=10.0, dec=-5.0),           # duplicate of existing
        CatalogObject(ra=20.0, dec=15.0),           # new
        CatalogObject(ra=20.0, dec=15.0),           # duplicate of the new one
    ]
    res = merge_new(existing, candidates)
    assert res["added"] == 1 and res["skipped"] == 2
    assert len(existing) == 2
    assert existing[1].id == 1 and (existing[1].ra, existing[1].dec) == (20.0, 15.0)


def test_merge_new_respects_limit():
    existing = []
    candidates = [CatalogObject(ra=float(i), dec=0.0) for i in range(5)]
    res = merge_new(existing, candidates, limit=2)
    assert res["added"] == 2 and len(existing) == 2
    assert [o.id for o in existing] == [0, 1]


def test_summarize_and_by_status():
    a, b, c, d = _obj(0), _obj(1), _obj(2), _obj(3)
    a.set_valid(64, "VIS")
    b.set_corrupted(64, "VIS")
    c.set_download_failed(64, "VIS")
    # d stays pending
    objs = [a, b, c, d]
    s = summarize(objs)
    assert s["total"] == 4 and s["valid"] == 1 and s["corrupted"] == 1
    assert s["failed"] == 1 and s["pending"] == 1 and s["next_id"] == 4
    assert s["valid_by_band"]["VIS"] == 1
    st = by_status(objs)
    assert st["valid"] == [a] and st["pending"] == [d] and st["all"] == objs
