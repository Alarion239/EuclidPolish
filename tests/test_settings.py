"""The machine settings: their order, the environment variables, the data paths and the scopes of a change."""

from __future__ import annotations

import ast
import copy
import dataclasses
import pickle
import re
import threading
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import pytest

from euclid_polish import settings as settings_module
from euclid_polish.settings import (
    DATA_PATHS,
    SETTING_NAMES,
    VARIABLES,
    DataPath,
    Settings,
    SettingValues,
    get_settings,
    settings_context,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def no_variables(monkeypatch):
    """No ``EUCLID_POLISH_*`` variable and no process-wide value, such as the ones tests/conftest.py sets."""
    for variable in VARIABLES:
        monkeypatch.delenv(variable.name, raising=False)
    monkeypatch.setattr(settings_module, "_process_values", MappingProxyType({}))


def test_without_variables_the_settings_are_the_defaults(no_variables):
    assert get_settings() == Settings()
    assert Settings().path("euclid_psf_dir") == "./data/euclid_psf"


def test_an_explicit_value_beats_the_variable_which_beats_the_default(no_variables, monkeypatch):
    assert get_settings().checkpoint_dir == "./ckpt/wdsr"
    monkeypatch.setenv("EUCLID_POLISH_CKPT_DIR", "/from/variable")
    assert get_settings().checkpoint_dir == "/from/variable"
    with settings_context(checkpoint_dir="/explicit"):
        assert get_settings().checkpoint_dir == "/explicit"
    assert get_settings().checkpoint_dir == "/from/variable"


def test_the_settings_of_one_setting_read_only_its_variables(no_variables, monkeypatch):
    """What ``Config`` reads: a bad word in another variable does not matter, explicit values may."""
    monkeypatch.setenv("EUCLID_POLISH_DATA_DIR", "/from/variable")
    with settings_context(data_dir="/explicit", allow_psf_fallback=True):
        monkeypatch.setenv("EUCLID_POLISH_DISABLE_AUTO_SSH", "2")
        assert settings_module._settings_for("vis_dir").path("vis_dir") == "/explicit/vis"
        assert settings_module._settings_for("data_dir", explicit=False) == Settings(data_dir="/from/variable")
        with pytest.raises(ValueError, match="EUCLID_POLISH_DISABLE_AUTO_SSH='2'"):
            settings_module._settings_for("disable_auto_ssh")


def test_variables_are_read_at_every_call(no_variables, monkeypatch):
    first = get_settings()
    monkeypatch.setenv("EUCLID_POLISH_DATA_DIR", "/later")
    assert get_settings().data_dir == "/later"
    assert first.data_dir == "./data"


@pytest.mark.parametrize("raw, value", [("", ""), ("/d", "/d"), (" spaced ", " spaced ")])
def test_a_text_is_kept_as_it_is(no_variables, monkeypatch, raw, value):
    monkeypatch.setenv("EUCLID_POLISH_DATA_DIR", raw)
    assert get_settings().data_dir == value


@pytest.mark.parametrize("raw, value", [("1", True), ("True", True), (" yes ", True), ("ON", True),
                                        ("1.0", True), ("", False), ("0", False), ("off", False),
                                        ("No", False)])
def test_flags(no_variables, monkeypatch, raw, value):
    monkeypatch.setenv("EUCLID_POLISH_ALLOW_PSF_FALLBACK", raw)
    assert get_settings().allow_psf_fallback is value


def test_a_word_that_is_no_flag_is_an_error_naming_the_variable(no_variables, monkeypatch):
    monkeypatch.setenv("EUCLID_POLISH_DISABLE_AUTO_SSH", "dust")
    with pytest.raises(ValueError, match="EUCLID_POLISH_DISABLE_AUTO_SSH='dust' is not a flag"):
        get_settings()


@pytest.mark.parametrize("raw, value", [("", "q1"), ("q1", "q1"), (" DR1 ", "dr1")])
def test_releases(no_variables, monkeypatch, raw, value):
    monkeypatch.setenv("EUCLID_POLISH_CALIBRATION_RELEASE", raw)
    assert get_settings().calibration_release == value


def test_an_unknown_release_is_an_error_naming_the_variable(no_variables, monkeypatch):
    monkeypatch.setenv("EUCLID_POLISH_CALIBRATION_RELEASE", "dr2")
    with pytest.raises(ValueError, match="EUCLID_POLISH_CALIBRATION_RELEASE='dr2' is not one of q1, dr1"):
        get_settings()


# ------------------------------------------------------------------ data paths


def test_data_paths_follow_the_data_folder_unless_given():
    settings = Settings(data_dir="/d", paths={"vis_dir": "/v"})
    assert settings.path("records_dir_v2") == "/d/images/records_v2"
    assert settings.path("vis_dir") == "/v"
    assert settings.path("vis_psf_dir") == "/d/vis/psf"
    assert settings.path("cosmos_population_prior_path") == (
        "/d/population_comparison/cosmos2025/cosmos2025_population_prior.npz")


def test_every_data_path_follows_only_the_data_folder():
    """As before the settings: a sky folder given explicitly does not move the archive fields."""
    assert Settings(data_dir="/d").path("euclid_archive_fields_dir") == "/d/euclid_sky/archive_fields"
    moved = Settings(data_dir="/d", paths={"euclid_sky_dir": "/sky"})
    assert moved.path("euclid_archive_fields_dir") == "/d/euclid_sky/archive_fields"


def test_every_data_path_has_a_place():
    for name, parts in DATA_PATHS.items():
        assert parts and all(parts), name
    assert set(get_args(DataPath)) == set(DATA_PATHS)
    assert len(set(SETTING_NAMES)) == len(SETTING_NAMES)


# ------------------------------------------------------------------ settings_context


def test_contexts_nest_and_restore(no_variables):
    with settings_context(data_dir="/outer") as outer:
        assert outer.data_dir == "/outer"
        with settings_context(vis_dir="/inner/vis") as inner:
            assert (inner.data_dir, inner.path("vis_dir")) == ("/outer", "/inner/vis")
            assert inner.path("vis_psf_dir") == "/outer/vis/psf"
        assert get_settings().path("vis_dir") == "/outer/vis"
    assert get_settings() == Settings()


def test_a_context_restores_after_an_error(no_variables):
    with pytest.raises(RuntimeError), settings_context(data_dir="/inside"):
        raise RuntimeError
    assert get_settings().data_dir == "./data"


def test_a_context_takes_paths(no_variables, tmp_path):
    with settings_context(data_dir=tmp_path, prov_dir=tmp_path / "prov") as settings:
        assert settings.data_dir == str(tmp_path)
        assert settings.path("prov_dir") == str(tmp_path / "prov")


def test_the_typed_values_of_a_context_are_the_setting_names():
    assert set(SettingValues.__optional_keys__) == set(SETTING_NAMES)
    assert not SettingValues.__required_keys__


@pytest.mark.parametrize("values, error, message", [
    ({"data_folder": "/d"}, TypeError, "unknown setting 'data_folder'"),
    ({"data_dir": 3}, TypeError, "setting data_dir must be str, got 3"),
    ({"results_dir": 3}, TypeError, "setting results_dir must be str or None, got 3"),
    ({"allow_psf_fallback": "yes"}, TypeError, "setting allow_psf_fallback must be bool, got 'yes'"),
    ({"calibration_release": "dr2"}, ValueError, "must be one of q1, dr1"),
    ({"vis_dir": None}, TypeError, "data path vis_dir must be a str"),
])
def test_a_context_refuses_what_is_not_a_setting(no_variables, values, error, message):
    with pytest.raises(error, match=message), settings_context(**values):
        pass
    assert get_settings() == Settings()


def test_a_context_holds_only_in_its_thread(no_variables):
    seen = {}
    inside, done = threading.Event(), threading.Event()

    def other():
        inside.wait()
        seen["other"] = get_settings().data_dir
        done.set()

    thread = threading.Thread(target=other)
    thread.start()
    with settings_context(data_dir="/mine"):
        inside.set()
        done.wait()
        seen["mine"] = get_settings().data_dir
    thread.join()
    assert seen == {"mine": "/mine", "other": "./data"}


def test_process_values_hold_in_every_thread_and_yield_to_a_context(no_variables):
    settings_module._set_process_value("data_dir", Path("/process"))
    seen = []
    thread = threading.Thread(target=lambda: seen.append(get_settings().data_dir))
    thread.start()
    thread.join()
    assert seen == ["/process"]
    with settings_context(data_dir="/context"):
        assert get_settings().data_dir == "/context"
    settings_module._clear_process_value("data_dir")
    assert get_settings().data_dir == "./data"


def test_a_wrong_process_value_is_refused_at_once(no_variables):
    with pytest.raises(TypeError, match="setting disable_auto_ssh must be"):
        settings_module._set_process_value("disable_auto_ssh", "1")


def test_settings_refuse_an_unknown_data_path():
    with pytest.raises(TypeError, match="unknown data path 'nope'"):
        Settings(paths={"nope": "/x"})


def test_settings_can_be_pickled_copied_and_hashed():
    """So that they can go to another process, and serve as a key of a cache."""
    settings = Settings(data_dir="/d", allow_psf_fallback=True, paths={"vis_dir": "/v"})
    for copied in (pickle.loads(pickle.dumps(settings)), copy.deepcopy(settings), copy.copy(settings)):
        assert copied == settings and hash(copied) == hash(settings)
        assert copied.path("vis_dir") == "/v"
    assert {settings: 1}[Settings(data_dir="/d", allow_psf_fallback=True, paths={"vis_dir": "/v"})] == 1
    assert hash(get_settings()) == hash(get_settings())


def test_settings_are_frozen():
    settings = Settings(paths={"vis_dir": "/v"})
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.data_dir = "/x"
    with pytest.raises(TypeError):
        settings.paths["vis_dir"] = "/w"


# ------------------------------------------------------------------ the variables


def test_every_variable_is_declared_once_and_sets_a_field():
    names = [variable.name for variable in VARIABLES]
    assert len(names) == len(set(names))
    assert all(name.startswith("EUCLID_POLISH_") for name in names)
    fields = {item.name for item in dataclasses.fields(Settings)} - {"paths"}
    assert {variable.setting for variable in VARIABLES} - {None} == fields


def test_the_code_names_only_declared_variables():
    declared = {variable.name for variable in VARIABLES}
    named = set()
    for folder in ("euclid_polish", "euclid_polish_lab", "scripts", "services"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in {".py", ".sh", ".sbatch"} and "node_modules" not in path.parts:
                named |= set(re.findall(r"EUCLID_POLISH_[A-Z0-9_]*[A-Z0-9]", path.read_text(encoding="utf-8")))
    assert named <= declared, sorted(named - declared)


#: Names that hold the name of a variable, outside euclid_polish/settings.py.
_VARIABLE_NAMES = {"PSF_FALLBACK_ENV", "RELEASE_ENV", "ENV_EVENTS_PATH"}


def _names_a_variable(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value.startswith("EUCLID_POLISH_")
    return isinstance(node, ast.Name) and node.id in _VARIABLE_NAMES


def _reads_a_variable(node: ast.AST) -> bool:
    """``os.environ.get(..)``, ``os.getenv(..)``, ``os.environ[..]`` or ``.. in os.environ`` of a variable."""
    if isinstance(node, ast.Call):
        return (bool(node.args) and _names_a_variable(node.args[0])
                and ast.unparse(node.func).endswith(("environ.get", "getenv", "environ.pop")))
    if isinstance(node, ast.Subscript):
        return (isinstance(node.ctx, ast.Load) and ast.unparse(node.value).endswith("environ")
                and _names_a_variable(node.slice))
    if isinstance(node, ast.Compare):
        return _names_a_variable(node.left) and any(ast.unparse(item).endswith("environ")
                                                    for item in node.comparators)
    return False


def _environment_reads(tree: ast.AST) -> list[int]:
    return sorted(node.lineno for node in ast.walk(tree) if _reads_a_variable(node))


def test_only_the_settings_read_the_variables():
    found = {}
    for folder in ("euclid_polish", "euclid_polish_lab", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if path == ROOT / "euclid_polish" / "settings.py":
                continue
            if lines := _environment_reads(ast.parse(path.read_text(encoding="utf-8"))):
                found[str(path.relative_to(ROOT))] = lines
    assert found == {}


def test_the_read_finder_finds_reads():
    code = ('os.environ.get("EUCLID_POLISH_X"); os.getenv(RELEASE_ENV); os.environ["EUCLID_POLISH_Y"]\n'
            '"EUCLID_POLISH_Z" in os.environ\nos.environ["EUCLID_POLISH_W"] = "1"\n')
    assert _environment_reads(ast.parse(code)) == [1, 1, 1, 2]


@pytest.mark.parametrize("name", ["tng_require_dust_free", "tng_star_mask"])
def test_the_tng_switches_are_no_machine_settings(no_variables, name):
    """They change pixels, so they are TNGSettings, which a scene configuration records."""
    with pytest.raises(TypeError, match=rf"unknown setting '{name}'"), settings_context(**{name: True}):
        pass
    with pytest.raises(TypeError, match=rf"unknown setting '{name}'"):
        settings_module._set_process_value(name, True)
    assert name not in SETTING_NAMES
    assert not hasattr(get_settings(), name)
