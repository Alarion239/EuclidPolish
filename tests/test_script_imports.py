"""The names that scripts and cluster jobs use from euclid_polish and scripts/ keep working.

tests/fixtures/script_imports.json lists them: modules, names imported from a module, attributes read from an
imported module or object, ``python -m`` entry points and ``scripts/*.py`` files that jobs run. One new
interpreter imports them all, with the network, the console and new processes refused, so the check also pins
that importing starts no connection, ssh session or server. No entry point is run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "script_imports.json"
NAMES = json.loads(FIXTURE.read_text(encoding="utf-8"))
KINDS = ("modules", "from_imports", "attributes", "entry_points", "script_files")

#: Runs in a new interpreter with the fixture's path as its argument; prints one JSON line of what is broken.
_PROBE = r"""
import ast, importlib, importlib.util, json, os, platform, socket, subprocess, sys, threading

# Libraries that probe the machine once when first imported (the processor name, IPv6, the fonts) do it now.
platform.uname().processor
import matplotlib.font_manager, urllib3

importing = ["(start)"]
side_effects = []

def refuse(what):
    def refused(*args, **_kwargs):
        target = [arg for arg in args if not isinstance(arg, (socket.socket, subprocess.Popen, threading.Thread))]
        side_effects.append(f"{importing[0]}: {what} {target[:1]}")
        raise OSError(f"{what} is refused while importing")
    return refused

socket.socket.connect = socket.socket.connect_ex = refuse("socket connect")
socket.socket.bind = socket.socket.listen = refuse("socket bind or listen")
socket.getaddrinfo = socket.create_connection = refuse("name lookup or connection")
subprocess.Popen.__init__ = refuse("new process")
os.system = os.posix_spawn = os.posix_spawnp = refuse("new process")
threading.Thread.start = refuse("new thread")

names = json.load(open(sys.argv[1], encoding="utf-8"))
broken = {kind: [] for kind in ("modules", "from_imports", "attributes", "entry_points", "script_files")}

def has(obj, name):
    if hasattr(obj, name):
        return True
    if isinstance(obj, type(sys)):
        try:
            importlib.import_module(f"{obj.__name__}.{name}")
        except ImportError:
            return False
        return True
    return False

def resolve(dotted):
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:end]))
        except ImportError:
            continue
        for part in parts[end:]:
            obj = getattr(obj, part)
        return obj
    raise ImportError(dotted)

def check(kind, entry, test, missing="missing"):
    importing[0] = entry
    try:
        if not test():
            broken[kind].append(f"{entry}: {missing}")
    except Exception as error:
        broken[kind].append(f"{entry}: {type(error).__name__}: {error}")

def has_main_block(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    return any(isinstance(node, ast.If) and ast.unparse(node.test).replace("'", '"') == '__name__ == "__main__"'
               for node in tree.body)

def runs_with_dash_m(module):
    spec = importlib.util.find_spec(module)
    if spec is not None and spec.submodule_search_locations is not None:
        return importlib.util.find_spec(module + ".__main__") is not None
    return spec is not None and has_main_block(spec.origin)

for module in names["modules"]:
    check("modules", module, lambda: importlib.import_module(module) is not None)
for entry in names["from_imports"]:
    module, name = entry.split(":")
    check("from_imports", entry, lambda: has(importlib.import_module(module), name))
for entry in names["attributes"]:
    base, name = entry.split(":")
    check("attributes", entry, lambda: has(resolve(base), name))
for module in names["entry_points"]:
    check("entry_points", module, lambda: runs_with_dash_m(module), "no __main__ module or main block")
for script in names["script_files"]:
    check("script_files", script, lambda: os.path.isfile(script) and has_main_block(script),
          "no file or no main block")
print(json.dumps({"broken": broken, "side_effects": side_effects}))
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> dict:
    home = tmp_path_factory.mktemp("script_imports_home")
    environment = {**os.environ,
                   "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "scripts")]),
                   "HOME": str(home), "MPLCONFIGDIR": matplotlib.get_configdir(), "MPLBACKEND": "Agg",
                   "EUCLID_POLISH_DATA_DIR": str(home / "data"), "EUCLID_POLISH_DISABLE_AUTO_SSH": "1"}
    run = subprocess.run([sys.executable, "-c", _PROBE, str(FIXTURE)], cwd=REPO, env=environment,
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.splitlines()[-1])


def test_the_fixture_lists_each_name_once_in_order():
    assert set(NAMES) == {"_about", *KINDS}
    for kind in KINDS:
        assert NAMES[kind] == sorted(set(NAMES[kind])), kind


def test_importing_starts_no_connection_process_or_server(probe):
    assert not probe["side_effects"]


@pytest.mark.parametrize("kind", KINDS)
def test_every_name_still_works(probe, kind):
    assert not probe["broken"][kind], "\n".join(probe["broken"][kind])
