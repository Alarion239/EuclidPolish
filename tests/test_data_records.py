"""Synthetic › Records helpers (``web/helpers/sky_records.py``): O(1) TFRecord
access through a header-scanned offset index, the truth-source sidecar of a
record (``sources_<subset>.csv``) and the SR tier's model identity/staleness.

Everything here is local: small synthetic TFRecords and CSVs in ``tmp_path``.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import struct
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish import ensemble_registry
from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish.image import records as image_records
from euclid_polish.image.tfio import tfrecord_path, write_images
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf.psf_library import psf_kinds
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.web.helpers import sky_records
from euclid_polish.web.routes import views


@dataclass
class _FakeCfg:
    image_size: int = 8


def _images(n: int, size: int = 8, channels: int = 4, seed: int = 0) -> list[Image]:
    rng = np.random.default_rng(seed)
    return [
        Image(data=rng.normal(size=(size, size, channels)).astype(np.float32) + i,
              pixel_scale_arcsec=0.05, band_names=("VIS", "Y_E", "J_E", "H_E")[:channels],
              is_clean=True, role=Role.HR, index=i)
        for i in range(n)
    ]


def _write(tmp_path, name: str, n: int, size: int = 8, seed: int = 0) -> str:
    return write_images(_images(n, size, seed=seed), name, records_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# TFRecord offset index
# ---------------------------------------------------------------------------

def test_masked_crc_matches_the_tensorflow_writer(tmp_path):
    path = _write(tmp_path, "hr_test", 1)
    with open(path, "rb") as handle:
        length, crc = struct.unpack("<QI", handle.read(12))
    assert sky_records.masked_crc32c(struct.pack("<Q", length)) == crc


def test_offsets_count_and_random_access(tmp_path):
    path = _write(tmp_path, "hr_test", 5)
    offsets, complete = sky_records.tfrecord_offsets(path)
    assert complete and len(offsets) == 5
    assert sky_records.record_count(path) == 5
    rec = sky_records.read_record(path, 3)
    assert rec.index == 3
    np.testing.assert_allclose(rec.data, _images(5)[3].data)
    with pytest.raises(IndexError):
        sky_records.read_record(path, 5)


def test_record_count_absent_garbage_and_truncated(tmp_path):
    assert sky_records.record_count(str(tmp_path / "nope.tfrecord")) == 0
    bad = tmp_path / "garbage.tfrecord"
    bad.write_bytes(b"\x00" * 1024 + b"not a real record" + b"\xff" * 1024)
    assert sky_records.record_count(str(bad)) is None

    path = _write(tmp_path, "dirty_test", 3)
    size = os.path.getsize(path)
    with open(path, "r+b") as handle:
        handle.truncate(size - 10)          # an interrupted rsync
    assert sky_records.record_count(path) is None
    # The intact records before the cut stay readable.
    assert sky_records.read_record(path, 1).index == 1


def test_offsets_are_cached_per_file_state(tmp_path, monkeypatch):
    path = _write(tmp_path, "hr_test", 2)
    sky_records.tfrecord_offsets(path)
    calls = []
    real = image_records._scan_offsets
    monkeypatch.setattr(image_records, "_scan_offsets", lambda p: calls.append(p) or real(p))
    sky_records.tfrecord_offsets(path)
    assert calls == []                              # unchanged file: cached
    _write(tmp_path, "hr_test", 3)                  # rewritten
    assert len(sky_records.tfrecord_offsets(path)[0]) == 3
    assert calls == [path]


# ---------------------------------------------------------------------------
# inventory
# ---------------------------------------------------------------------------

def _sources_csv(tmp_path, subset: str, rows: list[dict]) -> str:
    path = os.path.join(str(tmp_path), f"sources_{subset}.csv")
    cols = ["field_index", "type", "render", "x_pix", "y_pix", "off_field", "flux_vis_e",
            "flux_y_e", "flux_j_e", "flux_h_e", "z", "subhalo_id", "orientation",
            "theta_E_arcsec", "re_arcsec", "mag_vis", "mag_y_e", "mag_j_e", "mag_h_e",
            "target_vis_mag", "achieved_vis_2fwhm_mag", "tng_render_trace"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})
    return path


def test_inventory_lists_every_kind_per_subset(tmp_path):
    _write(tmp_path, "dirty_test", 2, size=4)
    _write(tmp_path, "hr_test", 2)
    _write(tmp_path, "clean_train", 3)
    _sources_csv(tmp_path, "test", [{"field_index": 0, "type": "star", "x_pix": 1, "y_pix": 2}])
    inv = sky_records.records_inventory(str(tmp_path))
    test = inv["test"]
    assert test["files"]["dirty"]["count"] == 2
    assert test["files"]["hr"]["count"] == 2
    assert test["files"]["clean"] is None
    assert test["files"]["sources"]["size_bytes"] > 0
    assert test["count"] == 2
    assert inv["train"]["files"]["clean"]["count"] == 3
    assert inv["train"]["count"] == 3
    assert inv["validate"]["count"] == 0
    assert inv["validate"]["present"] is False


# ---------------------------------------------------------------------------
# truth sources
# ---------------------------------------------------------------------------

ROWS = [
    {"field_index": 0, "type": "galaxy", "render": "tng", "x_pix": 10.5, "y_pix": 20.25,
     "off_field": 0, "flux_vis_e": 900.0, "flux_y_e": 180, "re_arcsec": 0.2,
     "subhalo_id": 658592, "orientation": 5, "achieved_vis_2fwhm_mag": 27.1,
     "tng_render_trace": '{"a":1}'},
    {"field_index": 0, "type": "star", "x_pix": 3, "y_pix": 4, "flux_vis_e": 5e5,
     "mag_vis": 18.2, "mag_y_e": 18.0, "mag_j_e": 17.9, "mag_h_e": 17.8},
    {"field_index": 1, "type": "lens", "render": "tng", "x_pix": 100, "y_pix": 90,
     "theta_E_arcsec": 1.2, "flux_vis_e": 1e4, "off_field": 1},
]


def test_record_sources_for_one_field(tmp_path):
    _sources_csv(tmp_path, "test", ROWS)
    out = sky_records.record_sources(str(tmp_path), "test", 0)
    assert out["field_index"] == 0
    assert [s["type"] for s in out["sources"]] == ["galaxy", "star"]
    galaxy, star = out["sources"]
    assert galaxy["row"] == 0 and star["row"] == 1
    assert galaxy["x_pix"] == 10.5 and galaxy["y_pix"] == 20.25
    assert galaxy["subhalo_id"] == "658592"
    assert galaxy["mag_vis"] == pytest.approx(27.1)         # the achieved 2FWHM magnitude
    assert star["mag_vis"] == pytest.approx(18.2)
    assert out["counts"] == {"galaxy": 1, "star": 1, "lens": 0, "other": 0, "off_field": 0}
    other = sky_records.record_sources(str(tmp_path), "test", 1)
    assert other["sources"][0]["off_field"] is True
    assert other["sources"][0]["theta_E_arcsec"] == 1.2
    assert sky_records.record_sources(str(tmp_path), "test", 7)["sources"] == []


def test_record_source_detail_has_every_column(tmp_path):
    _sources_csv(tmp_path, "test", ROWS)
    row = sky_records.record_source_detail(str(tmp_path), "test", 0, 0)
    assert row["values"]["render"] == "tng"
    assert row["values"]["tng_render_trace"] == {"a": 1}      # JSON column parsed
    assert row["values"]["theta_E_arcsec"] is None             # empty → null
    with pytest.raises(KeyError):
        sky_records.record_source_detail(str(tmp_path), "test", 0, 9)


def test_sources_summary_per_field(tmp_path):
    _sources_csv(tmp_path, "test", ROWS)
    summary = sky_records.sources_summary(str(tmp_path), "test")
    by_field = {f["field_index"]: f for f in summary["fields"]}
    assert by_field[0]["galaxy"] == 1 and by_field[0]["star"] == 1
    assert by_field[0]["brightest_star_mag"] == pytest.approx(18.2)
    assert by_field[1]["lens"] == 1 and by_field[1]["off_field"] == 1
    assert summary["present"] is True
    assert sky_records.sources_summary(str(tmp_path), "validate")["present"] is False


def test_sources_missing_file_is_empty_not_an_error(tmp_path):
    out = sky_records.record_sources(str(tmp_path), "validate", 0)
    assert out["present"] is False and out["sources"] == []


# ---------------------------------------------------------------------------
# SR identity + staleness
# ---------------------------------------------------------------------------

IDENTITY = {"member_labels": ["238·psnr"], "combiner_kind": "universal", "combiner_fingerprint": "abc"}


@pytest.fixture
def sr_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path))
    return tmp_path / "sky_sr"


def _make_sr(subset: str, n: int) -> None:
    os.makedirs(sky_records.sky_sr_dir(), exist_ok=True)
    for i in range(n):
        np.save(sky_records.sr_path(subset, i), np.zeros((2, 2, 4), np.float32))


def test_sr_state_current_stale_missing_partial(tmp_path, sr_dir):
    records = _write(tmp_path, "dirty_test", 2, size=4)
    assert sky_records.sr_state("test", IDENTITY, records)["state"] == "missing"

    _make_sr("test", 2)
    sky_records.write_sr_manifest("test", IDENTITY, records, count=2, model_label="model 238")
    state = sky_records.sr_state("test", IDENTITY, records)
    assert state["state"] == "current" and state["count"] == 2 and state["records_count"] == 2
    assert state["manifest"]["model_label"] == "model 238"

    newer = {**IDENTITY, "member_labels": ["279·psnr"]}
    stale = sky_records.sr_state("test", newer, records)
    assert stale["state"] == "stale"
    assert stale["reasons"] == ["production changed (universal model 238 → universal model 279)"]

    time.sleep(0.01)
    _write(tmp_path, "dirty_test", 2, size=4, seed=1)          # regenerated records (same size)
    assert any("records" in r for r in sky_records.sr_state("test", IDENTITY, records)["reasons"])


def test_sr_state_ignores_a_resync_that_only_touches_the_mtime(tmp_path, sr_dir):
    """Every FASRC pull stamps os.utime on the local file: that alone must not
    mark the SR stale (it would push an unneeded TF regeneration)."""
    records = _write(tmp_path, "dirty_test", 2, size=4)
    _make_sr("test", 2)
    sky_records.write_sr_manifest("test", IDENTITY, records, count=2)
    st = os.stat(records)
    os.utime(records, ns=(st.st_atime_ns + 5_000_000_000, st.st_mtime_ns + 5_000_000_000))
    assert sky_records.sr_state("test", IDENTITY, records)["state"] == "current"
    _write(tmp_path, "dirty_test", 2, size=4)                  # a byte-identical re-pull
    assert sky_records.sr_state("test", IDENTITY, records)["state"] == "current"


def test_sr_state_legacy_manifest_without_fingerprint_compares_size_only(tmp_path, sr_dir):
    records = _write(tmp_path, "dirty_test", 2, size=4)
    _make_sr("test", 2)
    manifest = sky_records.write_sr_manifest("test", IDENTITY, records, count=2)
    legacy = {**manifest, "records": {k: v for k, v in manifest["records"].items() if k != "fingerprint"}}
    legacy["records"]["mtime_ns"] -= 10**9
    with open(sky_records.sr_manifest_path("test"), "w") as handle:
        json.dump(legacy, handle)
    assert sky_records.sr_state("test", IDENTITY, records)["state"] == "current"
    _write(tmp_path, "dirty_test", 3, size=4)                  # different size
    assert sky_records.sr_state("test", IDENTITY, records)["state"] == "stale"


def test_sr_state_without_manifest_is_unknown(tmp_path, sr_dir):
    records = _write(tmp_path, "dirty_test", 3, size=4)
    _make_sr("test", 3)
    state = sky_records.sr_state("test", IDENTITY, records)
    assert state["state"] == "unknown"                          # legacy SR: no identity recorded
    _make_sr("test", 1)
    sky_records.write_sr_manifest("test", IDENTITY, records, count=1)
    os.remove(sky_records.sr_path("test", 2))
    assert sky_records.sr_state("test", IDENTITY, records)["state"] == "partial"


def test_clear_sr_removes_only_that_subset(sr_dir):
    _make_sr("test", 2)
    _make_sr("validate", 1)
    sky_records.write_sr_manifest("test", IDENTITY, None, count=2)
    assert sky_records.clear_sr("test") == 2
    assert sky_records.sr_count("test") == 0
    assert sky_records.read_sr_manifest("test") is None
    assert sky_records.sr_count("validate") == 1


def test_tfrecord_path_helper_is_shared():
    assert tfrecord_path("/x", "dirty_test").endswith("dirty_test.tfrecord")


# ---------------------------------------------------------------------------
# what the generation run recorded (the PSF of each band)
# ---------------------------------------------------------------------------

def test_records_generation_reads_the_psf_kinds_from_the_records_sidecar(tmp_path):
    store = ProvStore(str(tmp_path / "store"))
    ctx = begin_generation_run(store, _FakeCfg(), git=None)
    ctx.descriptors["psf_kinds"] = psf_kinds(str(tmp_path / "no-psfs"))
    stamp = ctx.stamp("dirty", "test")
    images = [dataclasses.replace(image, stamp=stamp) for image in _images(2)]
    path = write_images(images, "dirty_test", records_dir=str(tmp_path))
    assert sky_records.records_artifact_id(path) == str(stamp.id)
    # records whose sidecar was not pulled (or predates the stamp) say nothing
    assert sky_records.records_generation(str(tmp_path), "test") is None
    ctx.finalize("dirty", "test", path)                 # the sidecar next to the records
    info = sky_records.records_generation(str(tmp_path), "test")
    assert info is not None and info["kind"] == "dirty" and info["run"] == str(ctx.run_id)
    assert info["psf_kinds"] == {"VIS": "gaussian", "Y_E": "gaussian", "J_E": "gaussian", "H_E": "gaussian"}
    assert sky_records.records_generation(str(tmp_path), "validate") is None
    unstamped = _write(tmp_path, "dirty_validate", 1)
    assert sky_records.records_artifact_id(unstamped) is None


def test_the_records_sync_pulls_each_record_files_provenance_sidecar(tmp_path, monkeypatch):
    """After pulling a record file the sync pulls its generator sidecar
    (``<id>.skytfrecordartifact.json`` beside it on FASRC), best-effort."""
    store = ProvStore(str(tmp_path / "store"))
    ctx = begin_generation_run(store, _FakeCfg(), git=None)
    stamp = ctx.stamp("dirty", "test")
    local = write_images([dataclasses.replace(image, stamp=stamp) for image in _images(1)],
                         "dirty_test", records_dir=str(tmp_path))
    remote = "/n/remote/records/dirty_test.tfrecord"
    fetched: list[str] = []
    monkeypatch.setattr(views._fasrc_fetcher, "_local_path_for", lambda path: local)
    monkeypatch.setattr(views._fasrc_fetcher, "fetch_one_file", lambda path, **_kw: (
        fetched.append(path), SimpleNamespace(ok=True, error=None))[1])
    results = {"dirty_test": {"ok": True}, "sources_test": {"ok": True}, "hr_test": {"ok": False}}
    cap = SimpleNamespace(write=lambda _text: None)
    views._pull_generation_sidecars(cap, {"dirty_test": remote, "sources_test": "/n/remote/records/sources_test.csv",
                                          "hr_test": "/n/remote/records/hr_test.tfrecord"}, results)
    assert fetched == [f"/n/remote/records/{stamp.id}.skytfrecordartifact.json"]
    assert results["dirty_test"]["provenance"] is True


def test_the_production_model_is_the_network_an_sr_run_needs(tmp_path, monkeypatch):
    base = tmp_path / "ensemble"
    monkeypatch.setattr(ensemble_registry, "default_ensemble_dir", lambda: str(base))
    ensemble_registry.add_universal_entry(str(base), "238")
    assert sky_records.checkpoint_present() is False             # no production model is chosen

    member = base / "member_238"
    member.mkdir(parents=True)
    (member / "checkpoint").write_text("x")
    (member / "ckpt-5.index").write_text("x")
    ensemble_registry.set_production(str(base), "238")
    assert sky_records.checkpoint_present() is True
