"""The angular power spectrum served as curves (``/api/evaluation/angular-power-spectrum.json``)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.io.tolerant import finite_list
from euclid_polish_lab.eval import power_spectrum
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.helpers import evaluation_runs
from euclid_polish_lab.web.routes import evaluation as evaluation_routes


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_the_angular_power_spectrum_is_served_as_curves_cache_only(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
    os.makedirs(Config.EVAL_RESULTS_DIR)
    # no synced records: the cache's target record cannot have changed since
    for module in (evaluation_routes, evaluation_runs):
        monkeypatch.setattr(module, "records_local_dir", lambda: str(tmp_path / "records"))
    missing = client.get("/api/evaluation/angular-power-spectrum.json")
    assert missing.status_code == 404 and "not measured yet" in missing.get_json()["error"]
    data = {"subset": "validate", "n_fields": 2, "field_n": 64, "pixel_scale": 0.05, "lr_scale": 0.1,
            "theta_max": 4.0, "band_names": ["VIS"], "bands": {"VIS": {"psf_fwhm": 0.16, "linear": {}, "asinh": {}}},
            "target": {"kind": "hr", "records": "hr_validate.tfrecord", "fingerprint": "f"}}
    asked: list[str] = []

    def summary(subset=None, *, records_dir):
        asked.append(records_dir)
        return data
    monkeypatch.setattr(power_spectrum, "power_spectrum_summary_data", summary)
    monkeypatch.setattr(power_spectrum, "render_power_spectrum_figure", lambda out_png, d: out_png)
    assert client.post("/api/evaluation/angular-power-spectrum").get_json() == {"ok": True, "rendered": True}
    assert asked == [str(tmp_path / "records")]               # the route names the synced records
    served = client.get("/api/evaluation/angular-power-spectrum.json")
    assert served.status_code == 200 and served.get_json() == data


def test_the_spectrum_curves_are_json_ready():
    assert finite_list([1.0, np.nan, np.inf, 2]) == [1.0, None, None, 2.0]
