"""``Config`` as tests and scripts use it: every name can be patched, and every patch is undone."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest import mock

import pytest

from euclid_polish import settings as settings_module
from euclid_polish.config import Config
from euclid_polish.settings import get_settings, settings_context

NAMES = sorted(name for name in vars(Config) if not name.startswith("_"))


def _new_value(name: str) -> object:
    """A value that differs from the current one and keeps the kind of text values."""
    return f"/patched/{name}" if isinstance(getattr(Config, name), str) else object()


def _same(name: str, value: object) -> bool:
    current = getattr(Config, name)
    return current == value if isinstance(value, str) else current is value


@pytest.mark.parametrize("name", NAMES)
def test_monkeypatch_sets_and_undoes_every_name(name):
    before = getattr(Config, name)
    value = _new_value(name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Config, name, value)
        assert _same(name, value)
    assert getattr(Config, name) == before


@pytest.mark.parametrize("name", NAMES)
def test_mock_patch_sets_and_undoes_every_name(name):
    before = getattr(Config, name)
    value = _new_value(name)
    with mock.patch.object(Config, name, value):
        assert _same(name, value)
    assert getattr(Config, name) == before


@pytest.mark.parametrize("name", ["DATA_DIR", "EUCLID_PSF_DIR", "TARGET_PSF_FWHM_ARCSEC"])
def test_an_inner_patch_gives_back_the_outer_value(name):
    before = getattr(Config, name)
    outer, inner = _new_value(name), _new_value(name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Config, name, outer)
        with mock.patch.object(Config, name, inner):
            assert _same(name, inner)
        assert _same(name, outer)
    assert getattr(Config, name) == before


def test_a_new_name_is_deleted_again():
    """For a name the class does not have, monkeypatch deletes it on undo."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Config, "NOT_A_SETTING", 1, raising=False)
        assert Config.NOT_A_SETTING == 1
    assert not hasattr(Config, "NOT_A_SETTING")


def test_the_groups_can_be_patched():
    before = Config.Tng.STAR_MASK
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Config.Tng, "STAR_MASK", not before)
        assert Config.Tng.STAR_MASK is (not before)
    assert Config.Tng.STAR_MASK is before


# ------------------------------------------------------------------ the folders read and write the settings


def test_a_written_folder_is_what_the_library_sees_in_every_thread(monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", "/written")
    seen = []
    thread = threading.Thread(target=lambda: seen.append((get_settings().data_dir, Config.VIS_CUTOUTS_DIR)))
    thread.start()
    thread.join()
    assert seen == [("/written", "/written/vis/cutouts")]


def test_a_written_path_stays_when_the_data_folder_moves(monkeypatch):
    monkeypatch.setattr(Config, "EUCLID_PSF_DIR", Path("/psfs"))
    monkeypatch.setattr(Config, "DATA_DIR", "/moved")
    assert (Config.EUCLID_PSF_DIR, Config.RECORDS_DIR_V2) == ("/psfs", "/moved/images/records_v2")
    assert get_settings().path("euclid_psf_dir") == "/psfs"


def test_writing_the_sky_folder_leaves_the_archive_fields(monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", "/data")
    monkeypatch.setattr(Config, "EUCLID_SKY_DIR", "/sky")
    assert Config.EUCLID_ARCHIVE_FIELDS_DIR == "/data/euclid_sky/archive_fields"


def test_a_context_wins_over_a_written_folder(monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", "/written")
    with settings_context(data_dir="/context"):
        assert (Config.DATA_DIR, Config.VIS_CUTOUTS_DIR) == ("/context", "/context/vis/cutouts")
    assert Config.DATA_DIR == "/written"


def test_deleting_a_folder_forgets_the_written_value():
    before = vars(Config)["TNG_SKIRT_STORE_DIR"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EUCLID_POLISH_TNG_STORE_DIR", "/from/variable")
        patch.setattr(Config, "TNG_SKIRT_STORE_DIR", "/written")
        patch.delattr(Config, "TNG_SKIRT_STORE_DIR")
        assert Config.TNG_SKIRT_STORE_DIR == "/from/variable"
        assert "tng_store_dir" not in settings_module._process_values
    assert vars(Config)["TNG_SKIRT_STORE_DIR"] is before
    assert "tng_store_dir" not in settings_module._process_values


def test_a_folder_refuses_a_value_that_is_not_a_path():
    with pytest.raises(TypeError, match="setting data_dir must be"):
        Config.DATA_DIR = 3
    assert isinstance(Config.DATA_DIR, str)


def test_the_namespace_of_the_class_holds_plain_text():
    """``vars(Config)`` gives text, as the config snapshot and the CLI golden read it."""
    for name in ("DATA_DIR", "EUCLID_PSF_DIR", "TNG_SKIRT_STORE_DIR"):
        assert isinstance(vars(Config)[name], str)
