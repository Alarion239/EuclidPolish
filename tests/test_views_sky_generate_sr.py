"""``/api/sky/generate-sr`` refusals name places that exist in the console.

The production model is pulled and chosen in Models › Universal. No model and no
records are on disk: their probes are stubbed.
"""

from __future__ import annotations

import pytest

from euclid_polish_lab.web import record_jobs
from euclid_polish_lab.web.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_generate_sr_without_a_production_model_says_where_to_choose_one(
        client, monkeypatch, tmp_path):
    monkeypatch.setattr(record_jobs, "records_local_dir", lambda: str(tmp_path))
    monkeypatch.setattr(record_jobs.sky_records, "present_subsets", lambda _d: ["test"])
    monkeypatch.setattr(record_jobs.sky_records, "checkpoint_present", lambda *_a: False)

    r = client.post("/api/sky/generate-sr")

    assert r.status_code == 400
    error = r.get_json()["error"]
    assert error.startswith("no production model on disk")
    assert "Models › Universal" in error
    assert "/ensemble" not in error
