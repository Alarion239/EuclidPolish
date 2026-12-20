"""Focused checks for the real-versus-synthetic field-statistics workspace."""
from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import archive_manifest
from euclid_polish.image.core import Image
from euclid_polish.image.tfio import write_images
from euclid_polish.web import remote
from euclid_polish.web.app import create_app
from euclid_polish.web.helpers import comparison_inputs, synthetic_census
from euclid_polish.web.helpers import population_comparison as comparison
from euclid_polish.web.helpers.comparison_inputs import comparison_input_state
from euclid_polish.web.helpers.population_comparison import (
    VERSION,
    _archive_fields,
    _comparison_cache_state,
    availability,
    refresh_population_comparison,
)
from euclid_polish.web.helpers.synthetic_census import (
    _parameter_payload,
    _read_synthetic_sources,
)
from euclid_polish.web.routes import population_comparison as routes


def test_comparison_fingerprint_changes_when_equal_count_input_bytes_change(
    monkeypatch, tmp_path,
):
    record = tmp_path / "dirty_test.tfrecord"
    source = tmp_path / "sources_test.csv"
    record.write_bytes(b"first")
    source.write_text("field_index,type\n0,galaxy\n")

    def paths(*, include_training=False):
        del include_training
        return [record], [source]

    monkeypatch.setattr(comparison_inputs, "synthetic_paths", paths)
    archive = {
        "ready": True,
        "collection_fingerprint": "a" * 64,
        "manifest_fingerprint": "m" * 64,
    }
    before = comparison_input_state(archive)
    record.write_bytes(b"other")
    after = comparison_input_state(archive)

    assert before["synthetic"]["records"][0]["size_bytes"] == (
        after["synthetic"]["records"][0]["size_bytes"]
    )
    assert before["synthetic"]["records"][0]["sha256"] != (
        after["synthetic"]["records"][0]["sha256"]
    )
    assert before["fingerprint"] != after["fingerprint"]


def test_comparison_cache_freshness_uses_input_fingerprint(
    monkeypatch, tmp_path,
):
    cache = tmp_path / "comparison.json"
    cache.write_text(json.dumps({
        "version": VERSION,
        "provenance": {"input_fingerprint": "old"},
    }))
    monkeypatch.setattr(comparison, "comparison_path", lambda: cache)
    state = _comparison_cache_state({
        "fingerprint": "new",
        "archive": {"ready": True, "collection_fingerprint": "archive"},
    })

    assert state["fresh"] is False
    assert state["reason"] == "comparison inputs changed"


def test_availability_exposes_multipoint_readiness_and_exact_fingerprint(
    monkeypatch, tmp_path,
):
    record = tmp_path / "dirty_test.tfrecord"
    source = tmp_path / "sources_test.csv"
    record.write_bytes(b"")
    source.write_text("field_index,type\n0,galaxy\n")
    monkeypatch.setattr(
        comparison,
        "synthetic_paths",
        lambda **_kwargs: ([record], [source]),
    )
    monkeypatch.setattr(
        comparison,
        "archive_collection_state",
        lambda: {
            "available": True,
            "valid": True,
            "ready": True,
            "complete": True,
            "current": True,
            "sample_count": 220,
            "planned_sample_count": 220,
            "parent_count": 44,
            "fields": {"EDF-F": 95, "EDF-N": 80, "EDF-S": 45},
            "bands": ["VIS", "Y_E", "J_E", "H_E"],
            "tile_size": 256,
            "collection_fingerprint": "a" * 64,
            "manifest_fingerprint": "b" * 64,
            "source_release": "Q1",
            "source_plan_fingerprint": "c" * 64,
            "source_manifest_sha256": "d" * 64,
        },
    )
    monkeypatch.setattr(
        comparison, "comparison_path", lambda: tmp_path / "missing.json",
    )

    state = availability()

    assert state["real"]["fields"] == 220
    assert state["real"]["independent_parents"] == 44
    assert state["real"]["ready"] is True
    assert state["real"]["collection_fingerprint"] == "a" * 64
    assert len(state["input_fingerprint"]) == 64
    assert state["comparison_cache"]["fresh"] is False


def test_archive_fields_keep_their_parent_and_sample():
    sample = archive_manifest.ArchiveField(
        sample_id=12, source_sample_id=3, parent_id="archive-parent-3", field="EDF-N", ra=17.2, dec=66.1,
        source_release="Q1", source_plan_fingerprint="p" * 64, position_index=2,
        position_name="southeast", path=Path("field_0012.fits"), bundle_sha256="b" * 64)
    collection = SimpleNamespace(comparison_fields=(sample,),
                                 load=lambda _field: np.ones((256, 256, 4), dtype=np.float32))
    fields = list(_archive_fields(collection))

    assert len(fields) == 1
    field, metadata = fields[0]
    assert field.shape == (256, 256, 4)
    assert metadata["sample_id"] == 12
    assert metadata["parent_id"] == "archive-parent-3"
    assert metadata["field"] == "EDF-N"
    assert "path" not in metadata


def test_build_requires_ready_multipoint_archive_without_legacy_fallback(
    monkeypatch, tmp_path,
):
    record = tmp_path / "dirty_test.tfrecord"
    record.write_bytes(b"")
    monkeypatch.setattr(
        comparison,
        "synthetic_paths",
        lambda **_kwargs: ([record], []),
    )
    monkeypatch.setattr(
        comparison,
        "archive_collection_state",
        lambda: {
            "ready": False,
            "reasons": ["archive_fields_manifest.json is missing"],
            "sample_count": 0,
        },
    )

    with pytest.raises(FileNotFoundError, match="multipoint Euclid archive"):
        comparison.build_comparison()


def test_generic_comparison_has_no_legacy_single_point_or_nexus_discovery():
    source = (
        Path(__file__).parents[1]
        / "euclid_polish/web/helpers/population_comparison.py"
    ).read_text()

    assert "EUCLID_INFERENCE_DIR" not in source
    assert "jwst_euclid_overlap" not in source
    assert "nexus_fields" not in source


def test_population_parameter_payload_plots_every_available_parameter():
    rows = [
        {"field_index": 0, "type": "galaxy", "mag_vis": 21.0, "z": 0.4},
        {"field_index": 0, "type": "star", "mag_vis": 18.0,
         "temperature_k": 5400.0},
        {"field_index": 1, "type": "galaxy", "mag_vis": 22.0, "z": 0.8},
    ]
    payload = _parameter_payload(rows, area_arcmin2=2.0,
                                 include_per_field=True)

    assert payload["counts"] == {"galaxy": 2, "star": 1}
    assert payload["density_arcmin2"]["galaxy"] == 1.0
    assert {"objects_per_field", "mag_vis", "z"} <= set(
        payload["parameters"]
    )


def test_population_refresh_preserves_field_statistics(tmp_path, monkeypatch):
    comparison_file = tmp_path / "comparison.json"
    comparison_file.write_text(json.dumps({
        "version": VERSION,
        "samples": {"synthetic": {"fields": 2}},
        "fields": {"sentinel": "unchanged"},
        "population": {},
    }))
    current = {"synthetic_field_count": 2}
    with_training = {"synthetic_field_count": 12}
    refreshed_inputs = {
        "fingerprint": "new-input-fingerprint",
        "archive": {"collection_fingerprint": "archive-a"},
        "synthetic": {
            "records": [{"role": "dirty_test", "sha256": "a"}],
            "current_sources": [{"role": "sources_test", "sha256": "b"}],
            "training_sources": [{"role": "sources_train", "sha256": "new"}],
        },
    }
    original_payload = json.loads(comparison_file.read_text())
    original_payload["provenance"] = {
        "input_fingerprint": "old-input-fingerprint",
        "inputs": {
            "archive": {"collection_fingerprint": "archive-a"},
            "synthetic": {
                "records": [{"role": "dirty_test", "sha256": "a"}],
                "current_sources": [{"role": "sources_test", "sha256": "b"}],
                "training_sources": [{"role": "sources_train", "sha256": "old"}],
            },
        },
    }
    comparison_file.write_text(json.dumps(original_payload))
    monkeypatch.setattr(comparison, "comparison_path", lambda: comparison_file)
    monkeypatch.setattr(
        comparison,
        "population_variants",
        lambda field_count: (current, with_training),
    )
    monkeypatch.setattr(comparison, "comparison_input_state", lambda: refreshed_inputs)

    refreshed = refresh_population_comparison()
    saved = json.loads(comparison_file.read_text())

    assert refreshed is not None
    assert refreshed["synthetic_field_count"] == 2
    assert "euclid" not in refreshed
    assert saved["fields"] == {"sentinel": "unchanged"}
    assert saved["population"] == refreshed
    assert saved["population_with_training"] == with_training
    assert saved["provenance"]["input_fingerprint"] == "new-input-fingerprint"
    assert saved["provenance"]["inputs"] == refreshed_inputs
    assert saved["provenance"]["population_refreshed_at"]


def test_synthetic_paths_exclude_training_by_default(tmp_path, monkeypatch):
    for name in (
        "dirty_test.tfrecord",
        "dirty_validate.tfrecord",
        "sources_test.csv",
        "sources_validate.csv",
        "sources_train.csv",
    ):
        (tmp_path / name).touch()
    monkeypatch.setattr(
        comparison_inputs, "_sky_records_local_dir", lambda: str(tmp_path)
    )

    _, current = comparison_inputs.synthetic_paths()
    _, with_training = comparison_inputs.synthetic_paths(include_training=True)

    assert [path.name for path in current] == [
        "sources_test.csv",
        "sources_validate.csv",
    ]
    assert [path.name for path in with_training] == [
        "sources_test.csv",
        "sources_validate.csv",
        "sources_train.csv",
    ]


def test_population_variants_only_switch_the_synthetic_census(monkeypatch):
    current_paths = [Path("sources_test.csv"), Path("sources_validate.csv")]
    all_paths = [*current_paths, Path("sources_train.csv")]
    monkeypatch.setattr(
        synthetic_census,
        "synthetic_paths",
        lambda *, include_training=False: (
            [],
            all_paths if include_training else current_paths,
        ),
    )

    def fake_payload(paths, field_count):
        return {
            "synthetic_field_count": len(paths),
        }

    monkeypatch.setattr(synthetic_census, "_population_payload", fake_payload)
    current, with_training = synthetic_census.population_variants(200)

    assert current["synthetic_field_count"] == 2
    assert current["training_included"] is False
    assert with_training["synthetic_field_count"] == 3
    assert with_training["training_included"] is True
    assert "tng_prior" not in current
    assert "tng_prior" not in with_training
    assert "calibration_splits" not in current
    assert "calibration_splits" not in with_training


def test_synthetic_lenses_are_merged_into_galaxies(tmp_path):
    sources = tmp_path / "sources.csv"
    sources.write_text(
        "field_index,type,mag_vis,theta_E_arcsec\n"
        "0,galaxy,21.0,\n"
        "0,lens,20.0,1.2\n"
        "0,star,18.0,\n"
    )
    rows = _read_synthetic_sources([sources])
    payload = _parameter_payload(rows, area_arcmin2=1.0,
                                 include_per_field=True)

    assert payload["counts"] == {"galaxy": 2, "star": 1}
    assert "theta_E_arcsec" not in payload["parameters"]


def test_off_field_galaxies_do_not_enter_population_counts(tmp_path):
    sources = tmp_path / "sources.csv"
    sources.write_text(
        "field_index,type,off_field,mag_vis\n"
        "0,galaxy,0,21.0\n"
        "0,galaxy,1,22.0\n"
        "1,galaxy,true,23.0\n"
    )

    rows = _read_synthetic_sources([sources])

    assert len(rows) == 1
    assert rows[0]["mag_vis"] == 21.0


def test_synthetic_catalog_derives_shared_colours(tmp_path):
    sources = tmp_path / "sources.csv"
    sources.write_text(
        "field_index,type,mag_vis,mag_y_e,mag_j_e,mag_h_e\n"
        "0,star,20.0,19.5,19.2,19.0\n"
    )

    row = _read_synthetic_sources([sources])[0]

    assert row["vis_y_color"] == pytest.approx(0.5)
    assert row["y_j_color"] == pytest.approx(0.3)
    assert row["j_h_color"] == pytest.approx(0.2)


def test_ensure_ssh_connected_builds_shared_session(monkeypatch):
    created = []

    class FakeSession:
        def __init__(self, cfg):
            self.cfg = cfg
            self.connected = False
            created.append(self)

        def is_connected(self):
            return self.connected

        def connect(self):
            self.connected = True

    cfg = SimpleNamespace(
        ssh_user="astro",
        ssh_host="cluster.example",
        control_socket="/tmp/test-population-ssh.sock",
        control_persist="8h",
    )
    monkeypatch.setattr(remote.STATE, "ssh", None)
    monkeypatch.setattr(remote.STATE, "connected_at", None)
    monkeypatch.setattr(remote, "SSHSession", FakeSession)
    monkeypatch.setattr("euclid_polish.web.fasrc_config.load", lambda: cfg)

    session = remote.ensure_ssh_connected()

    assert session is created[0]
    assert session.connected
    assert remote.STATE.ssh is session
    assert remote.STATE.connected_at is not None


def test_population_comparison_page_and_status_route(monkeypatch):
    expected_availability = {
        "synthetic": {"fields": 200},
        "real": {"fields": 302},
        "field_area_arcmin2": 0.18,
    }
    monkeypatch.setattr(routes, "availability",
                        lambda: expected_availability)
    monkeypatch.setattr(routes, "read_comparison", lambda: None)
    monkeypatch.setattr(routes, "read_previous_comparison", lambda: None)
    monkeypatch.setattr(routes.euclid_session, "is_authenticated",
                        lambda: False)
    client = create_app().test_client()

    page = client.get("/synthetic/fields")
    assert page.status_code == 200
    assert b'<div id="root">' in page.data

    status = client.get("/api/population-comparison")
    assert status.status_code == 200
    payload = status.get_json()
    assert payload["comparison"] is None
    assert payload["availability"] == expected_availability
    assert payload["authenticated"] is False
    assert "vis_noise_calibration" not in payload
    assert "calibrations" not in payload


def test_population_comparison_serves_an_older_cache_as_previous(monkeypatch, tmp_path):
    """A cache built at an older schema stays visible (Fields shows it with a
    stale badge and a Measure button); the current-schema key stays null, and
    a current cache is never also sent as previous."""
    path = tmp_path / "comparison.json"
    monkeypatch.setattr(comparison, "comparison_path", lambda: path)
    monkeypatch.setattr(routes, "availability", lambda: {})
    monkeypatch.setattr(routes.euclid_session, "is_authenticated", lambda: False)
    client = create_app().test_client()
    assert client.get("/api/population-comparison").get_json()["previous"] is None
    old = {"version": VERSION - 1, "fields": {"bands": ["VIS"]},
           "population": {"synthetic_field_count": 200},
           "population_with_training": {"synthetic_field_count": 6600}}
    path.write_text(json.dumps(old))
    payload = client.get("/api/population-comparison?include_training=1").get_json()
    assert payload["comparison"] is None
    assert payload["previous"]["version"] == VERSION - 1
    assert payload["previous"]["population"]["synthetic_field_count"] == 6600
    assert "population_with_training" not in payload["previous"]
    path.write_text(json.dumps({"version": VERSION - 1}))
    assert client.get("/api/population-comparison").get_json()["previous"] is None
    path.write_text(json.dumps({**old, "version": VERSION}))
    current = client.get("/api/population-comparison").get_json()
    assert current["comparison"]["version"] == VERSION
    assert current["previous"] is None


def test_availability_counts_the_compared_real_fields(monkeypatch):
    monkeypatch.setattr(comparison, "archive_collection_state", lambda: {
        "available": True, "valid": True, "ready": True, "complete": True, "current": True,
        "sample_count": 220, "comparison_sample_count": 176, "parent_count": 44,
        "collection_fingerprint": "c" * 64,
    })
    real = comparison.availability()["real"]
    assert (real["fields"], real["compared_fields"], real["independent_parents"]) == (220, 176, 44)


def test_field_statistics_has_no_population_query_or_fit_routes():
    client = create_app().test_client()
    obsolete = (
        "/api/population-comparison/query-euclid",
        "/api/population-comparison/query-euclid-multi",
        "/api/population-comparison/fit-euclid",
        "/api/population-comparison/query-gaia-stars",
        "/api/population-comparison/activate-joint-galaxy",
        "/api/population-comparison/activate-star-prior",
        "/api/population-comparison/sync-vis-noise-samples",
        "/api/population-comparison/fit-vis-noise",
        "/api/population-comparison/activate-vis-noise",
    )
    assert all(client.post(endpoint).status_code == 404 for endpoint in obsolete)


def test_population_comparison_status_selects_training_variant(monkeypatch):
    cached = {
        "version": VERSION,
        "population": {
            "synthetic_field_count": 200,
        },
        "population_with_training": {
            "synthetic_field_count": 6600,
        },
    }
    monkeypatch.setattr(routes, "availability", lambda: {})
    monkeypatch.setattr(routes, "read_comparison", lambda: cached)
    monkeypatch.setattr(
        routes.euclid_session, "is_authenticated", lambda: False
    )
    client = create_app().test_client()

    current = client.get("/api/population-comparison").get_json()
    with_training = client.get(
        "/api/population-comparison?include_training=1"
    ).get_json()

    assert current["comparison"]["population"]["synthetic_field_count"] == 200
    assert (
        with_training["comparison"]["population"]["synthetic_field_count"]
        == 6600
    )
    assert "cosmos_euclid_fit" not in current["comparison"]["population"]
    assert "tng_prior" not in current["comparison"]["population"]
    assert "population_with_training" not in with_training["comparison"]


def test_source_field_counts_are_memoised_per_file_state(tmp_path, monkeypatch):
    path = tmp_path / "sources_validate.csv"
    path.write_text("field_index,x\n0,1\n0,2\n3,4\n", encoding="utf-8")
    reads: list[object] = []
    real_reader = synthetic_census.csv.DictReader
    monkeypatch.setattr(synthetic_census.csv, "DictReader",
                        lambda *a, **k: reads.append(1) or real_reader(*a, **k))
    assert synthetic_census.source_field_count([path]) == 2
    assert synthetic_census.source_field_count([path]) == 2
    assert len(reads) == 1
    path.write_text("field_index,x\n0,1\n5,2\n3,4\n", encoding="utf-8")
    assert synthetic_census.source_field_count([path]) == 3
    assert len(reads) == 2


def test_build_measures_only_the_fields_that_may_be_compared(tmp_path, monkeypatch):
    """The collection stores more fields than the comparison uses: the star-avoiding centers stay out."""
    rng = np.random.default_rng(3)
    records = tmp_path / "records"
    records.mkdir()
    scenes = [Image(rng.normal(100.0, 5.0, (256, 256, 4)).astype(np.float32), 0.1,
                    Config.LR_INPUT_BAND_NAMES, False) for _ in range(2)]
    write_images(scenes, "dirty_test", records_dir=str(records))
    (records / "sources_test.csv").write_text(
        "field_index,type,render,subhalo_id,x_pix,y_pix,mag_vis\n"
        "0,galaxy,tng,,50,60,21\n1,star,,,70,80,19\n")
    monkeypatch.setattr(comparison_inputs, "_sky_records_local_dir", lambda: str(records))
    stored = [
        archive_manifest.ArchiveField(
            sample_id=index, source_sample_id=0, parent_id="parent-0", field="EDF-N", ra=17.2, dec=66.1,
            source_release="Q1", source_plan_fingerprint="p" * 64, position_index=index,
            position_name=name, path=Path(f"field_{index}.fits"), bundle_sha256="b" * 64)
        for index, name in enumerate(("center", "northeast", "southwest"))
    ]
    collection = SimpleNamespace(
        comparison_fields=tuple(stored[1:]),
        load=lambda field: rng.normal(90.0, 5.0, (256, 256, 4)).astype(np.float32))
    monkeypatch.setattr(comparison.archive_fields, "load_collection", lambda: collection)
    monkeypatch.setattr(comparison.archive_fields, "availability", lambda: {
        "valid": True, "ready": True, "complete": True, "current": True,
        "sample_count": 3, "comparison_sample_count": 2, "collection_fingerprint": "c" * 64,
    })
    cache = tmp_path / "comparison.json"
    monkeypatch.setattr(comparison, "comparison_path", lambda: cache)
    steps = []

    payload = comparison.build_comparison(progress=lambda *step: steps.append(step))

    assert json.loads(cache.read_text()) == payload
    assert payload["samples"]["synthetic"]["fields"] == 2
    assert payload["samples"]["real"]["parent_sample_counts"] == {"parent-0": 2}
    assert [sample["sample_id"] for sample in payload["samples"]["real"]["samples"]] == [1, 2]
    assert payload["fields"]["source_detection"]["synthetic"]["truth_galaxies"] == [1, 0]
    assert [step[:2] for step in steps] == [(1, 4), (2, 4), (3, 4), (4, 4)]
