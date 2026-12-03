"""The POLISH viewer in a real browser (services/cutout/perf/run.py: Playwright's Chromium on
a phone profile, against a synthetic bucket and the cutout server): the first load and long
swipes into new sky, against budgets. The budgets are loose for a shared machine; what they
catch is new sky waiting on the model (before the model had its own worker, Euclid for a
swiped-to view took ~40 s and the first load's ~73 s).

Opt-in, as it starts a browser and takes ~2 minutes: ``POLISH_PERF=1``; ``POLISH_PERF_DEPS``
names a node_modules folder with the page's CDN libraries (run.py --deps)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[1] / "services" / "cutout" / "perf" / "run.py"


@pytest.mark.skipif(os.environ.get("POLISH_PERF") != "1", reason="opt-in: POLISH_PERF=1 (browser, ~2 min)")
@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js with Playwright")
def test_phone_open_and_explore(tmp_path):
    out = tmp_path / "perf.json"
    cmd = [sys.executable, str(RUN), "--profile", "phone", "--only", "open,explore", "--json", str(out)]
    if os.environ.get("POLISH_PERF_DEPS"):
        cmd += ["--deps", os.environ["POLISH_PERF_DEPS"]]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert out.exists(), r.stdout[-4000:] + r.stderr[-4000:]
    s = json.loads(out.read_text())["scenarios"]
    for name, metrics in s.items():
        assert "error" not in metrics, (name, metrics)
    assert s["open"]["all_euclid_s"] < 20, s["open"]
    assert s["explore"]["then_all_euclid_s"] < 20, ("Euclid for new sky waits on the model", s["explore"])
    assert s["explore"]["fps"] >= 45 and s["explore"]["dropped_pct"] < 10, s["explore"]
    assert s["explore"]["longtask_ms"] < 200, s["explore"]
