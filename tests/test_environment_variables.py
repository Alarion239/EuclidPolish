"""What every ``EUCLID_POLISH_*`` variable gives when it is unset, set or empty, and when it is read.

The folders of ``Config`` and the TNG switches are read in a fresh interpreter, because they may be read when
``euclid_polish.config`` is imported. The other variables are read by functions, in this process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from euclid_polish.config import Config
from euclid_polish.observability.reporter import Reporter
from euclid_polish.psf.psf_library import psf_fallback_allowed
from euclid_polish_lab.sky.observation.calibration_release import active_release
from euclid_polish_lab.web import app as web_app
from euclid_polish_lab.web.helpers import nexus_plates
from euclid_polish_lab.web.helpers.paths import REPO_ROOT
from euclid_polish_lab.web.remote import SSHError
from euclid_polish_lab.web.saved_results import bundles

REPO = Path(__file__).resolve().parents[1]

#: The names of ``Config`` that variables set, with the variable of each.
FOLDERS = {
    "DATA_DIR": "EUCLID_POLISH_DATA_DIR",
    "DEFAULT_CHECKPOINT_DIR": "EUCLID_POLISH_CKPT_DIR",
    "TRACKING_DIR": "EUCLID_POLISH_TRACKING_DIR",
    "TIMETRAVEL_DIR": "EUCLID_POLISH_TIMETRAVEL_DIR",
    "TNG_SKIRT_STORE_DIR": "EUCLID_POLISH_TNG_STORE_DIR",
}
SWITCHES = {"REQUIRE_DUST_FREE": "EUCLID_POLISH_TNG_REQUIRE_DUST_FREE",
            "STAR_MASK": "EUCLID_POLISH_TNG_STAR_MASK"}

_PRINT_CONFIG = f"""
import json
from euclid_polish.config import Config
values = {{name: getattr(Config, name) for name in {[*FOLDERS, "EUCLID_PSF_DIR"]!r}}}
values.update({{name: getattr(Config.Tng, name) for name in {[*SWITCHES]!r}}})
print(json.dumps(values))
"""


def _config_in_a_fresh_interpreter(variables: dict[str, str]) -> dict[str, object]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("EUCLID_POLISH_")}
    done = subprocess.run([sys.executable, "-c", _PRINT_CONFIG], env={**env, **variables}, cwd=REPO,
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


def test_config_without_the_variables():
    assert _config_in_a_fresh_interpreter({}) == {
        "DATA_DIR": "./data", "DEFAULT_CHECKPOINT_DIR": "./ckpt/wdsr", "TRACKING_DIR": "./tracking",
        "TIMETRAVEL_DIR": "./.timetravel", "TNG_SKIRT_STORE_DIR": "", "EUCLID_PSF_DIR": "./data/euclid_psf",
        "REQUIRE_DUST_FREE": False, "STAR_MASK": False,
    }


def test_config_with_the_variables_set():
    variables = {variable: f"/set/{name.lower()}" for name, variable in FOLDERS.items()}
    variables.update(dict.fromkeys(SWITCHES.values(), "1"))
    assert _config_in_a_fresh_interpreter(variables) == {
        "DATA_DIR": "/set/data_dir", "DEFAULT_CHECKPOINT_DIR": "/set/default_checkpoint_dir",
        "TRACKING_DIR": "/set/tracking_dir", "TIMETRAVEL_DIR": "/set/timetravel_dir",
        "TNG_SKIRT_STORE_DIR": "/set/tng_skirt_store_dir", "EUCLID_PSF_DIR": "/set/data_dir/euclid_psf",
        "REQUIRE_DUST_FREE": True, "STAR_MASK": True,
    }


def test_config_with_the_variables_empty():
    """An empty folder is kept: the data paths then start in the working folder."""
    variables = dict.fromkeys([*FOLDERS.values(), *SWITCHES.values()], "")
    assert _config_in_a_fresh_interpreter(variables) == {
        "DATA_DIR": "", "DEFAULT_CHECKPOINT_DIR": "", "TRACKING_DIR": "", "TIMETRAVEL_DIR": "",
        "TNG_SKIRT_STORE_DIR": "", "EUCLID_PSF_DIR": "euclid_psf", "REQUIRE_DUST_FREE": False, "STAR_MASK": False,
    }


def test_a_bad_word_in_another_variable_does_not_stop_config():
    """A folder of ``Config`` reads only its own variable, so the import and the folders work."""
    bad = {"EUCLID_POLISH_DISABLE_AUTO_SSH": "2", "EUCLID_POLISH_ALLOW_PSF_FALLBACK": "y",
           "EUCLID_POLISH_CALIBRATION_RELEASE": "dr2"}
    assert _config_in_a_fresh_interpreter(bad) == _config_in_a_fresh_interpreter({})


@pytest.fixture
def data_dir_not_written(monkeypatch):
    """Forget the data folder that tests/conftest.py writes, so that its variable counts."""
    monkeypatch.delattr(Config, "DATA_DIR")


def test_the_folders_of_config_are_read_at_every_call(monkeypatch, data_dir_not_written):
    monkeypatch.setenv("EUCLID_POLISH_DATA_DIR", "/later/data")
    monkeypatch.setenv("EUCLID_POLISH_TNG_STORE_DIR", "/later/store")
    assert (Config.DATA_DIR, Config.EUCLID_PSF_DIR, Config.TNG_SKIRT_STORE_DIR) == (
        "/later/data", "/later/data/euclid_psf", "/later/store")


def test_a_bad_word_fails_where_its_setting_is_read(monkeypatch, data_dir_not_written):
    monkeypatch.setenv("EUCLID_POLISH_DATA_DIR", "/data")
    monkeypatch.setenv("EUCLID_POLISH_DISABLE_AUTO_SSH", "2")
    assert (Config.DATA_DIR, Config.EUCLID_PSF_DIR) == ("/data", "/data/euclid_psf")
    with pytest.raises(ValueError, match="EUCLID_POLISH_DISABLE_AUTO_SSH='2' is not a flag"):
        web_app._try_startup_ssh_connect()


def test_the_tng_switches_are_read_at_import(monkeypatch):
    before = (Config.Tng.REQUIRE_DUST_FREE, Config.Tng.STAR_MASK)
    for variable in SWITCHES.values():
        monkeypatch.setenv(variable, "0" if before[0] else "1")
    assert before == (Config.Tng.REQUIRE_DUST_FREE, Config.Tng.STAR_MASK)


def test_config_imported_inside_a_context_takes_the_tng_switches_from_the_environment():
    code = ("from euclid_polish.settings import settings_context\n"
            "with settings_context(data_dir='/context'):\n"
            "    from euclid_polish.config import Config\n"
            "print(Config.Tng.STAR_MASK, Config.Tng.REQUIRE_DUST_FREE, vars(Config)['DATA_DIR'])\n")
    env = {name: value for name, value in os.environ.items() if not name.startswith("EUCLID_POLISH_")}
    done = subprocess.run([sys.executable, "-c", code], env={**env, "EUCLID_POLISH_TNG_STAR_MASK": "1"},
                          cwd=REPO, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["True", "False", "./data"]


def test_writing_the_data_folder_moves_the_paths_not_written(monkeypatch):
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", "/written/inference")
    monkeypatch.setattr(Config, "DATA_DIR", "/moved")
    assert (Config.EUCLID_PSF_DIR, Config.EUCLID_INFERENCE_DIR) == ("/moved/euclid_psf", "/written/inference")


# ------------------------------------------------------------------ read by functions, at every call


@pytest.mark.parametrize("value, allowed", [(None, False), ("", False), ("1", True), ("0", False)])
def test_psf_fallback(monkeypatch, value, allowed):
    _set(monkeypatch, "EUCLID_POLISH_ALLOW_PSF_FALLBACK", value)
    assert psf_fallback_allowed() is allowed


@pytest.mark.parametrize("value, name", [(None, "q1"), ("", "q1"), ("dr1", "dr1"), (" DR1 ", "dr1"), ("Q1", "q1")])
def test_calibration_release(monkeypatch, value, name):
    _set(monkeypatch, "EUCLID_POLISH_CALIBRATION_RELEASE", value)
    assert active_release().name == name


def test_an_unknown_calibration_release_is_an_error(monkeypatch):
    monkeypatch.setenv("EUCLID_POLISH_CALIBRATION_RELEASE", "dr2")
    with pytest.raises(ValueError, match="'dr2'"):
        active_release()


@pytest.mark.parametrize("value", [None, "", "/jobs/7.events"])
def test_events_path(monkeypatch, tmp_path, value):
    _set(monkeypatch, "EUCLID_POLISH_EVENTS_PATH", value)
    reporter = Reporter.from_env()
    assert reporter.events_path == value
    monkeypatch.chdir(tmp_path)
    if not value:
        reporter.set_stage("nothing is written")
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value, expected", [
    (None, REPO_ROOT / "output" / "nexus_comparisons"),
    ("", REPO_ROOT / "output" / "nexus_comparisons"),
    ("/plates", Path("/plates")),
    ("~/plates", Path.home() / "plates"),
])
def test_nexus_plates_folder(monkeypatch, value, expected):
    _set(monkeypatch, "EUCLID_POLISH_NEXUS_PLATES_DIR", value)
    assert nexus_plates.plates_root() == expected


@pytest.mark.parametrize("results, data, expected", [
    ("~/results", "/data", Path.home() / "results"),
    ("", "/data", Path("/data/viewer_results")),
    (None, "/data", Path("/data/viewer_results")),
    (None, None, Path("./data/viewer_results")),
    (None, "", Path("viewer_results")),
])
def test_results_folder(monkeypatch, data_dir_not_written, results, data, expected):
    """Without the results variable (or with it empty) the results are in the data folder of the settings."""
    _set(monkeypatch, "EUCLID_POLISH_RESULTS_DIR", results)
    _set(monkeypatch, "EUCLID_POLISH_DATA_DIR", data)
    assert bundles.results_root() == expected


def test_the_results_folder_follows_a_written_data_folder_over_the_variable(monkeypatch):
    monkeypatch.delenv("EUCLID_POLISH_RESULTS_DIR", raising=False)
    monkeypatch.setenv("EUCLID_POLISH_DATA_DIR", "/from/variable")
    monkeypatch.setattr(Config, "DATA_DIR", "/from/config")
    assert bundles.results_root() == Path("/from/config/viewer_results")


@pytest.mark.parametrize("value, connects", [(None, True), ("", True), ("0", True), ("1", False),
                                             ("yes", False)])
def test_auto_connect_of_the_console(monkeypatch, value, connects):
    _set(monkeypatch, "EUCLID_POLISH_DISABLE_AUTO_SSH", value)

    def refuse():
        raise SSHError("no cluster in tests")

    monkeypatch.setattr(web_app, "connect_from_config", refuse)
    monkeypatch.setattr(web_app.STATE, "last_error", None)
    reason = web_app._try_startup_ssh_connect()
    assert reason == ("no cluster in tests" if connects else
                      "auto-connect disabled by EUCLID_POLISH_DISABLE_AUTO_SSH env var (test mode)")


def _set(monkeypatch, variable: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, value)
