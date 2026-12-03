"""The POLISH viewer's workers (services/cutout/static/blocks_worker.js, model_worker.js),
tested in Node with stand-ins for the browser: the order of work that keeps panning
responsive (the ring's Euclid does not wait for the model, the view goes to the model
first, no model run starts during a gesture, a dropped block's run is cancelled), the
CPU thread count, and the model input to float32 precision."""
import shutil
import subprocess
from pathlib import Path

import pytest

TEST = Path(__file__).with_name("viewer_worker.test.mjs")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_viewer_workers():
    r = subprocess.run(["node", "--no-warnings", str(TEST)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
