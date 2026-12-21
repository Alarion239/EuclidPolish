"""The console starts with a damaged log of the cluster jobs and says what is wrong with it."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import matplotlib

_START = """
import json, socket
def refuse(*_args):
    raise OSError("no network in this test")
socket.socket.connect = refuse
from euclid_polish_lab.web.app import create_app
client = create_app().test_client()
answers = {}
for address in ("/api/models", "/api/fasrc/history"):
    answer = client.get(address)
    answers[address] = [answer.status_code, answer.get_json().get("error")]
print(json.dumps(answers))
"""


def test_the_console_starts_with_a_damaged_job_log(tmp_path):
    log = tmp_path / ".euclid_polish" / "fasrc_job_log.csv"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"42,ensemble_train,RUNNING\n")
    started = subprocess.run(
        [sys.executable, "-c", _START], capture_output=True, text=True, cwd=tmp_path, check=False,
        env={**os.environ, "PYTHONPATH": os.getcwd(), "HOME": str(tmp_path),
             "EUCLID_POLISH_DATA_DIR": str(tmp_path / "data"), "EUCLID_POLISH_DISABLE_AUTO_SSH": "1",
             "MPLCONFIGDIR": matplotlib.get_configdir()})
    assert started.returncode == 0, started.stderr
    answers = json.loads(started.stdout.splitlines()[-1])
    assert answers["/api/models"][0] == 200
    status, reason = answers["/api/fasrc/history"]
    assert status == 500 and "fasrc_job_log.csv cannot be read" in reason
    assert log.read_bytes() == b"42,ensemble_train,RUNNING\n"
