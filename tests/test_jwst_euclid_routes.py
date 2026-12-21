"""The JWST × Euclid addresses that start jobs: what they refuse and what they answer. No job runs."""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish_lab.catalog import jwst_overlap
from euclid_polish_lab.web import jobs
from euclid_polish_lab.web.app import create_app

_CSV = """\
euclid_tile_index,euclid_ra_deg,euclid_dec_deg,jwst_archive,jwst_observation_id,jwst_target_name,jwst_ra_deg,jwst_dec_deg,jwst_instrument
T123,10,20,esa,jw0001-o001_nircam_clear-f150w,Target,10.0,20.0,NIRCAM/IMAGE
T124,11,21,esa,jw0002-o001_nircam_clear-f200w,Elsewhere,11.0,21.0,NIRCAM/IMAGE
"""
_NO_FIELD = {"error": "save a valid JWST × Euclid field before inference"}
_BAD_SIZE = {"error": "size_arcsec must be between 1 and 120 arcsec"}
_OUTSIDE = {"error": "NEXUS coordinates or cutout size are outside the supported range"}


@pytest.fixture
def started(monkeypatch):
    """The labels of the jobs that the requests start."""
    labels = []

    def spawn(label, target, **_options):
        labels.append(label)
        return f"job{len(labels)}"

    def spawn_exclusive(label, target, *, kind, key, per_key=False):
        labels.append(f"{label} [{kind}, {key}]")
        return jobs.Job(job_id=f"job{len(labels)}", label=label), True

    monkeypatch.setattr(jobs.REGISTRY, "spawn", spawn)
    monkeypatch.setattr(jobs.REGISTRY, "spawn_exclusive", spawn_exclusive)
    return labels


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("EUCLID_POLISH_DISABLE_AUTO_SSH", "1")
    app = create_app()
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    jwst_overlap.overlap_root().mkdir(parents=True)
    return app.test_client()


def _save_pair(identifier):
    folder = jwst_overlap.overlap_root() / "paired_fields" / identifier
    folder.mkdir(parents=True)
    plane = np.arange(64, dtype=np.float32).reshape(8, 8)
    for name in ("euclid_vis.fits", "jwst_native.fits"):
        header = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 20.0,
                              "CRPIX1": 4.0, "CRPIX2": 4.0, "CDELT1": -1e-4, "CDELT2": 1e-4})
        fits.writeto(folder / name, plane, header)
    for name in ("euclid_vis.png", "jwst_aligned.png"):
        (folder / name).write_bytes(b"png")
    manifest = {"field_id": identifier, "files": {"euclid": "euclid_vis.fits", "jwst_native": "jwst_native.fits",
                                                  "escape": "../../secret.txt", "gone": "gone.fits"},
                "inference": {"files": {"starfull": "jwst_aligned.png", "other": "euclid_vis.png"}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (jwst_overlap.overlap_root() / "secret.txt").write_text("secret", encoding="utf-8")


@pytest.mark.parametrize(("address", "form", "status", "answer"), [
    ("download", {"size_arcsec": "wide"}, 400, {"error": "size_arcsec must be a number"}),
    ("download", {"size_arcsec": "wide", "field_id": "a/b"}, 400, {"error": "size_arcsec must be a number"}),
    ("download", {}, 400, {"error": "select a sky location from the field list"}),
    ("download", {"field_id": "a/b"}, 400, {"error": "select a sky location from the field list"}),
    ("download", {"field_id": "a", "size_arcsec": "0.5"}, 400, _BAD_SIZE),
    ("download", {"field_id": "a", "size_arcsec": "nan"}, 400, _BAD_SIZE),
    ("download", {"field_id": "a"}, 400,
     {"error": "select a sky location from the cached field list before downloading"}),
    ("download-all", {"size_arcsec": "wide"}, 400, {"error": "size_arcsec must be a number"}),
    ("download-all", {"size_arcsec": "121"}, 400, _BAD_SIZE),
    ("infer", {}, 404, _NO_FIELD),
    ("infer", {"field_id": "a/b"}, 404, _NO_FIELD),
    ("infer", {"field_id": "a"}, 404, _NO_FIELD),
    ("nexus/download", {}, 400, {"error": "NEXUS RA, Dec, and cutout size must be numbers"}),
    ("nexus/download", {"ra": "1", "dec": "2", "filter": "F1"}, 400,
     {"error": "NEXUS filter must be F200W or F444W"}),
    ("nexus/download", {"ra": "360", "dec": "2"}, 400, _OUTSIDE),
    ("nexus/download", {"ra": "1", "dec": "91"}, 400, _OUTSIDE),
    ("nexus/download", {"ra": "1", "dec": "2", "size_arcsec": "121"}, 400, _OUTSIDE),
    ("nexus/download-field", {"filter": "F1"}, 400, {"error": "NEXUS filter must be F200W or F444W"}),
    ("nexus/matched-bands", {"field_id": "a"}, 404,
     {"ok": False, "error": "save a valid NEXUS Euclid field first"}),
    ("nexus/infer", {"field_id": "a"}, 404,
     {"ok": False, "error": "save a valid NEXUS Euclid field before inference"}),
])
def test_refused_requests_name_the_reason_and_start_nothing(client, started, address, form, status, answer):
    response = client.post(f"/api/jwst-euclid/{address}", data=form)
    assert (response.status_code, response.get_json()) == (status, answer)
    assert started == []


def test_a_location_of_the_list_is_downloaded_and_so_are_all_that_remain(client, started):
    (jwst_overlap.overlap_root() / "esa_partial.csv").write_text(_CSV, encoding="utf-8")
    every = client.post("/api/jwst-euclid/download-all")
    assert (every.status_code, every.get_json()) == (200, {"job_id": "job1", "remaining_count": 2})
    assert started == ["download remaining JWST bands + Euclid (2 locations)"]


def test_nexus_downloads_run_one_at_a_time(client, started):
    one = client.post("/api/jwst-euclid/nexus/download", data={"ra": "268.5", "dec": "65.1", "filter": " f444w "})
    assert one.status_code == 200
    assert {key: one.get_json()[key] for key in ("ok", "job_id")} == {"ok": True, "job_id": "job1"}
    identifier = one.get_json()["field_id"]
    field = client.post("/api/jwst-euclid/nexus/download-field")
    assert field.get_json() == {"ok": True, "job_id": "job2"}
    assert started == [
        f"download NEXUS F444W + matching Euclid VIS ({identifier}) [nexus-mosaic, pair:{identifier}]",
        "cache NEXUS F200W mosaic + four-band Euclid coverage [nexus-mosaic, field:F200W]",
    ]


def test_a_saved_pair_is_inferred_and_its_files_are_served(client, started):
    _save_pair("pair-1")
    answer = client.post("/api/jwst-euclid/infer", data={"field_id": " pair-1 "})
    assert answer.get_json() == {"job_id": "job1", "field_id": "pair-1"}
    assert started == ["run the production model (pair-1)"]

    address = "/api/jwst-euclid/field/pair-1/download/"
    served = client.get(address + "euclid")
    assert served.status_code == 200
    assert served.headers["Content-Disposition"] == "attachment; filename=euclid_vis.fits"
    assert client.get(address + "starfull").status_code == 200  # recorded with the inference
    for kind in ("other", "lr", "escape", "gone", "nothing"):
        refused = client.get(address + kind)
        assert (refused.status_code, refused.get_json()) == (404, {"error": "paired field asset not found"})
    assert client.get("/api/jwst-euclid/field/pair-2/download/euclid").status_code == 404
