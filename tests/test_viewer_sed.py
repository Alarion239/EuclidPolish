"""The POLISH viewer's spectrum-panel photometry (services/cutout/static/sed.js), tested
in Node on synthetic Euclid windows with Gaussian PSFs: magnitudes, matched colours,
empty-aperture errors, blanks, upper limits, and POLISH measured like Euclid."""
import shutil
import subprocess
from pathlib import Path

import pytest

TEST = Path(__file__).with_name("viewer_sed.test.mjs")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_sed_photometry():
    r = subprocess.run(["node", "--no-warnings", str(TEST)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
