"""The training settings import without the forward model.

The console and the command line read the settings to build their forms, so loading them must not pull in
the Euclid forward model and astropy behind it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

_SCRIPT = """
import json, sys
import euclid_polish.training.settings
print(json.dumps(sorted(name for name in ("astropy", "euclid_polish.forward.euclid") if name in sys.modules)))
"""


def test_training_settings_import_without_the_forward_model():
    done = subprocess.run([sys.executable, "-c", _SCRIPT], check=True, capture_output=True, text=True, cwd=REPO)
    assert json.loads(done.stdout.splitlines()[-1]) == []
