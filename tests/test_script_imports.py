"""The names that scripts and cluster jobs use from euclid_polish and scripts/ keep working.

tests/fixtures/script_imports.json lists them: modules, names imported from a module, attributes read from an
imported module or object, ``python -m`` entry points and ``scripts/*.py`` files that jobs run.
tests/_script_imports_probe.py checks them all in one new interpreter, with connections, name lookups, new
processes and new threads refused, so the check also pins that importing starts no connection, ssh session or
server. No entry point is run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

from tests._script_imports_probe import KINDS

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "script_imports.json"
PROBE = REPO / "tests" / "_script_imports_probe.py"
NAMES = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    # Importing the console creates files in HOME; -P keeps tests/ off sys.path, so only the repository and
    # scripts/ provide the names, as in the owner's scripts.
    home = tmp_path_factory.mktemp("script_imports_home")
    environment = {**os.environ,
                   "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "scripts")]),
                   "HOME": str(home), "MPLCONFIGDIR": matplotlib.get_configdir(), "MPLBACKEND": "Agg",
                   "EUCLID_POLISH_DATA_DIR": str(home / "data"), "EUCLID_POLISH_DISABLE_AUTO_SSH": "1"}
    run = subprocess.run([sys.executable, "-P", str(PROBE), str(FIXTURE)], cwd=REPO, env=environment,
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.splitlines()[-1])


def test_the_fixture_lists_each_name_once_in_order():
    assert set(NAMES) == {"_about", *KINDS}
    for kind in KINDS:
        assert NAMES[kind] == sorted(set(NAMES[kind])), kind


def test_importing_starts_no_connection_process_or_server(probe):
    assert not probe["side_effects"], "\n".join(probe["side_effects"])


@pytest.mark.parametrize("kind", KINDS)
def test_every_name_still_works(probe, kind):
    assert not probe["broken"][kind], "\n".join(probe["broken"][kind])
