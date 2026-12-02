"""The POLISH viewer's search box (services/cutout/static/search.js), tested in Node:
coordinates in many notations, Galactic l/b, and the built-in object list."""
import shutil
import subprocess
from pathlib import Path

import pytest

TEST = Path(__file__).with_name("viewer_search.test.mjs")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_search_parser_and_object_list():
    r = subprocess.run(["node", "--no-warnings", str(TEST)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
