"""The star catalog gets a STABLE identity — minted once, reused across the
incremental writes of a download run."""

from __future__ import annotations

import os

import pytest

import euclid_polish_lab.catalog.catalog_object as catalog_mod
from euclid_polish.config import Config
from euclid_polish.provenance import defaults
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.store import ProvStore
from euclid_polish.sky.generation import gen_provenance
from euclid_polish.sky.generation.gen_provenance import make_generation_context
from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig
from euclid_polish_lab.catalog.catalog_object import CatalogObject


@pytest.fixture(autouse=True)
def _tmp_store(tmp_path, monkeypatch):
    """Mint the catalog id through a store under tmp, not the live data dir."""
    store = ProvStore(str(tmp_path / "prov"))
    monkeypatch.setattr(catalog_mod, "default_store", lambda: store)


def _path(tmp_path):
    return os.path.join(str(tmp_path), Config.CATALOG_FILE)


def test_catalog_identity_is_stable(tmp_path):
    path = _path(tmp_path)
    CatalogObject.write([], path)
    first = CatalogObject.prov_id(path)
    assert first is not None
    assert not first.is_sentinel

    CatalogObject.write([], path)             # write again (incremental)
    assert CatalogObject.prov_id(path) == first   # same id, not a new one


def test_catalog_without_write_has_no_identity(tmp_path):
    assert CatalogObject.prov_id(_path(tmp_path)) is None


def test_a_catalog_without_an_id_says_so(tmp_path, monkeypatch, caplog):
    def unreadable():
        raise PermissionError("the store is not readable")

    monkeypatch.setattr(catalog_mod, "default_store", unreadable)
    path = _path(tmp_path)
    CatalogObject.write([], path)
    assert os.path.exists(path) and CatalogObject.prov_id(path) is None
    assert "without a provenance id" in caplog.text and "the store is not readable" in caplog.text


def test_a_damaged_stamp_is_reported_and_kept(tmp_path, caplog):
    path = _path(tmp_path)
    stamp = tmp_path / f"{Config.CATALOG_FILE}.prov.json"
    stamp.write_text('{"id": "4b1e')
    CatalogObject.write([], path)
    assert CatalogObject.prov_id(path) is None
    assert stamp.read_text() == '{"id": "4b1e'
    assert str(stamp) in caplog.text


@pytest.mark.parametrize("make", [mint_id, lambda: make_generation_context(SkySimulatorConfig())])
def test_only_a_store_that_cannot_be_read_is_survived(make, monkeypatch, caplog):
    for module in (defaults, gen_provenance):
        monkeypatch.setattr(module, "default_store", _raising(OSError("disk is full")))
    assert make() in (None, ProvId.sentinel())
    assert "without" in caplog.text and "disk is full" in caplog.text
    for module in (defaults, gen_provenance):
        monkeypatch.setattr(module, "default_store", _raising(TypeError("a mistake in the program")))
    with pytest.raises(TypeError):
        make()


def _raising(error):
    def fail():
        raise error
    return fail
