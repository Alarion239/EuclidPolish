"""The clients of the sky archives are made at their first use, so imports open no connection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

#: Runs in a new interpreter, in which any connection ends the program.
_PROGRAM = """
import pkgutil, socket, sys

def refuse(*args, **_kwargs):
    sys.exit(f"a connection was opened: {args}")

socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = refuse

import euclid_polish_lab.catalog as package
for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
    __import__(module.name)
for name in package.__all__:
    getattr(package, name)

import euclid_polish_lab.cli.main
from euclid_polish_lab.web.app import create_app
create_app()

clients = sorted(name for name in sys.modules if name.startswith("astroquery.esa."))
sys.exit(f"clients were made: {clients}" if clients else 0)
"""


def test_the_catalog_the_menu_and_the_console_start_without_a_connection(tmp_path):
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                   "EUCLID_POLISH_DISABLE_AUTO_SSH": "1", "EUCLID_POLISH_DATA_DIR": str(tmp_path)}
    run = subprocess.run([sys.executable, "-c", _PROGRAM], cwd=tmp_path, env=environment,
                         capture_output=True, text=True, timeout=600, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
