"""``Config`` as tests and scripts use it: every name can be patched, and every patch is undone."""

from __future__ import annotations

from unittest import mock

import pytest

from euclid_polish.config import Config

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
