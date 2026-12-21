"""Focused contracts for the multipoint archive-field provider and viewer."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish_lab.eval.real_tiles import archive_fields, archive_manifest, listing, tile_entry
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.helpers import sky_atlas, viewer_data


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_bundle(path: Path, *, bad_band_shape: bool = False) -> None:
    primary = fits.PrimaryHDU()
    primary.header["SAMPLEID"] = 0
    primary.header["FIELD_ID"] = 0
    primary.header["SRC_ID"] = 0
    primary.header["PARENT"] = "parent-000"
    primary.header["Q1FIELD"] = "EDF-N"
    primary.header["RA"] = 17.5
    primary.header["DEC"] = 66.25
    primary.header["RELEASE"] = "Q1_R1"
    primary.header["SRCPLAN"] = "a" * 64
    hdus: list[fits.hdu.base.ExtensionHDU | fits.PrimaryHDU] = [primary]
    for index, band_name in enumerate(Config.LR_INPUT_BAND_NAMES):
        side = 255 if bad_band_shape and band_name == "H_E" else 256
        hdu = fits.ImageHDU(
            np.full((side, side), index + 1, dtype=np.float32),
            name=band_name,
        )
        hdu.header["MAGZERO"] = 24.6
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(path)


def _write_collection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    bad_band_shape: bool = False,
    position_name: str = "center",
) -> tuple[Path, Path]:
    # Keep the fixture tiny while exercising the same strict cardinality rule
    # as the production 44 x 5 collection.
    monkeypatch.setattr(archive_manifest, "SOURCE_SAMPLE_COUNT", 1)
    monkeypatch.setattr(archive_manifest, "POSITIONS_PER_PARENT", 1)
    monkeypatch.setattr(archive_manifest, "SAMPLE_COUNT", 1)
    sky = tmp_path / "euclid_sky"
    source_path = sky / "vis_noise_samples" / "vis_noise_sampling_manifest.json"
    source_path.parent.mkdir(parents=True)
    remote_source = {
        "kind": "euclid_vis_noise_sampling",
        "version": 1,
        "source_release": "Q1_R1",
        "plan_fingerprint": "a" * 64,
        "samples": [],
    }
    remote_source_bytes = _json_bytes(remote_source)
    remote_source_sha = hashlib.sha256(remote_source_bytes).hexdigest()
    # A local sync rewrites paths/status and adds sync provenance, so its byte
    # digest is intentionally not the immutable remote digest.
    local_source = {
        **remote_source,
        "sync": {"remote_manifest_sha256": remote_source_sha},
    }
    source_path.write_bytes(_json_bytes(local_source))

    root = sky / "archive_fields"
    cutouts = root / "cutouts"
    cutouts.mkdir(parents=True)
    bundle_path = cutouts / "field_0000.fits"
    _write_bundle(bundle_path, bad_band_shape=bad_band_shape)

    plan = {
        "source_manifest_sha256": remote_source_sha,
        "source_plan_fingerprint": "a" * 64,
        "source_release": "Q1_R1",
        "source_sample_count": 1,
        "positions_per_parent": 1,
        "cutout_size_vis_pixels": 256,
        "bands": list(Config.LR_INPUT_BAND_NAMES),
        "offset_pattern_arcsec": [
            {"name": position_name, "east": 0.0, "north": 0.0},
        ],
        "registration_method": "celestial WCS common-grid crop",
    }
    plan_fingerprint = archive_manifest.compute_plan_fingerprint(plan)
    with fits.open(bundle_path, mode="update", memmap=False) as hdul:
        hdul[0].header["PLANHASH"] = plan_fingerprint
        hdul.flush()
    sample = {
        "sample_id": 0,
        "field_id": 0,
        "source_sample_id": 0,
        "anchor_id": 0,
        "parent_id": "parent-000",
        "field": "EDF-N",
        "position_index": 0,
        "position_name": position_name,
        "east_offset_arcsec": 0.0,
        "north_offset_arcsec": 0.0,
        "ra": 17.5,
        "dec": 66.25,
        "source_ra": 17.5,
        "source_dec": 66.25,
        "source_plan_fingerprint": "a" * 64,
        "plan_fingerprint": plan_fingerprint,
        "source_release": "Q1_R1",
        "status": "written",
        "error": None,
        "output_path": "/remote/data/euclid_sky/archive_fields/cutouts/field_0000.fits",
        "bundle_sha256": _sha256(bundle_path),
        "bands": {
            name: {"shape": [256, 256], "source_shape": [300, 300], "header": {"MAGZERO": 24.6}}
            for name in Config.LR_INPUT_BAND_NAMES
        },
    }
    manifest = {
        "version": 1,
        "kind": "euclid_archive_fields",
        "created_at": "2026-09-04T12:00:00Z",
        "source_release": "Q1_R1",
        "source": {
            "manifest_kind": "euclid_vis_noise_sampling",
            "manifest_version": 1,
            "manifest_sha256": remote_source_sha,
            "plan_fingerprint": "a" * 64,
        },
        "plan": plan,
        "plan_fingerprint": plan_fingerprint,
        "samples": [sample],
    }
    manifest["collection_fingerprint"] = archive_manifest.compute_collection_fingerprint(
        manifest,
    )
    manifest_path = root / "archive_fields_manifest.json"
    manifest_path.write_bytes(_json_bytes(manifest))
    monkeypatch.setattr(Config, "EUCLID_SKY_DIR", str(sky))
    return manifest_path, source_path


def test_archive_provider_accepts_synced_source_and_converts_four_bands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path, source_path = _write_collection(tmp_path, monkeypatch)
    status = archive_fields.availability()
    assert status["valid"] is True
    assert status["complete"] is True
    assert status["current"] is True
    assert status["ready"] is True
    assert status["sample_count"] == 1
    assert status["parent_count"] == 1
    assert status["fields"] == {"EDF-N": 1}
    # The centre tile avoids bright stars by construction: it is synchronized
    # but not offered as a real-vs-synthetic reference.
    assert status["comparison_sample_count"] == 0
    assert status["comparison_fields"] == {}
    assert status["comparison_excluded_positions"] == ["center"]
    collection = archive_fields.load_collection()
    assert collection.comparison_fields == ()
    assert status["manifest_fingerprint"] == _sha256(manifest_path)
    assert status["source_manifest_sha256"] != _sha256(source_path)

    (field,) = collection.fields
    assert field.sample_id == 0
    assert field.source_sample_id == 0
    assert field.parent_id == "parent-000"
    assert field.path == manifest_path.parent / "cutouts" / "field_0000.fits"
    cube = collection.load(field)
    assert cube.shape == (256, 256, 4)
    assert cube.dtype == np.float32
    for index, band_name in enumerate(Config.LR_INPUT_BAND_NAMES):
        expected = (index + 1) * adu_per_s_to_electrons_factor(
            24.6, Config.get_band(band_name),
        )
        np.testing.assert_allclose(cube[..., index], expected, rtol=1e-6)


def test_archive_provider_rejects_stale_source_and_bad_bundle_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, source_path = _write_collection(
        tmp_path, monkeypatch, bad_band_shape=True,
    )
    collection = archive_fields.load_collection()
    with pytest.raises(archive_manifest.ArchiveFieldError, match="H_E shape"):
        collection.load(collection.field(0))

    source = json.loads(source_path.read_text())
    source["plan_fingerprint"] = "b" * 64
    source_path.write_bytes(_json_bytes(source))
    status = archive_fields.availability()
    assert status["valid"] is True
    assert status["complete"] is True
    assert status["current"] is False
    assert status["ready"] is False
    assert "source VIS-pointing plan has changed" in status["reasons"]


def test_archive_manifest_fingerprint_detects_metadata_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = _write_collection(tmp_path, monkeypatch)
    manifest = json.loads(path.read_text())
    manifest["samples"][0]["ra"] = 17.6
    path.write_bytes(_json_bytes(manifest))
    with pytest.raises(archive_manifest.ArchiveFieldError, match="collection_fingerprint"):
        archive_fields.load_collection()


def test_archive_field_labels_are_derived_from_the_position(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stored EDF-F/EDF-S labels were swapped by the old cutout script: the
    counts use the Q1 field containing each sample (``stored_fields`` keeps
    the manifest strings)."""
    _write_collection(tmp_path, monkeypatch, position_name="northeast")
    (field,) = archive_fields.load_collection().fields
    assert archive_fields.position_field(field) == "EDF-N"      # outside Q1 cones
    swapped = dataclasses.replace(field, field="EDF-S", ra=52.93, dec=-28.09)
    assert archive_fields.position_field(swapped) == "EDF-F"
    monkeypatch.setattr(archive_fields, "q1_field_for", lambda _ra, _dec: "EDF-S")
    status = archive_fields.availability()
    assert status["fields"] == {"EDF-S": 1}
    assert status["comparison_fields"] == {"EDF-S": 1}
    assert status["stored_fields"] == {"EDF-N": 1}


def test_archive_fields_viewer_exposes_provenance_and_raw_cube(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_collection(tmp_path, monkeypatch, position_name="northeast")
    meta = viewer_data.get_meta("archive-fields", {})
    assert meta["count"] == 1
    assert meta["archive"]["comparison_sample_count"] == 1
    assert meta["default_tier"] == "lr"
    assert meta["band_names"] == ["VIS", "Y_E", "J_E", "H_E"]
    assert meta["archive"]["parent_count"] == 1
    assert meta["objects"][0] == {
        "id": "0",
        "label": "EDF-N · pointing 1 · northeast · sample 1",
        "tiers": ["lr"],
        "sample_id": 0,
        "source_sample_id": 0,
        "parent_id": "parent-000",
        # Outside every Q1 cone the stored label is kept as the field.
        "field": "EDF-N",
        "stored_field": "EDF-N",
        "ra": 17.5,
        "dec": 66.25,
        "position_name": "northeast",
    }
    cube, info = viewer_data.get_cube("archive-fields", 0, "lr", {})
    assert cube.shape == (256, 256, 4)
    assert info["bands"] == ["VIS", "Y_E", "J_E", "H_E"]
    with pytest.raises(viewer_data.ViewerError) as error:
        viewer_data.get_cube("archive-fields", 0, "sr", {})
    assert error.value.code == 400


def test_archive_fields_viewer_leaves_out_star_avoiding_centre_tiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_collection(tmp_path, monkeypatch, position_name="center")
    meta = viewer_data.get_meta("archive-fields", {})
    assert meta["archive"]["ready"] is True
    assert meta["archive"]["sample_count"] == 1
    assert meta["count"] == 0
    assert meta["objects"] == []
    with pytest.raises(viewer_data.ViewerError) as error:
        viewer_data.get_cube("archive-fields", 0, "lr", {})
    assert error.value.code == 404


def test_archive_fields_http_surface_serves_the_manifest_backed_collection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_collection(tmp_path, monkeypatch, position_name="northeast")
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        status = client.get("/api/archive-fields")
        assert status.status_code == 200
        assert status.get_json()["ready"] is True

        meta = client.get("/viewer/meta/archive-fields")
        assert meta.status_code == 200
        assert meta.get_json()["count"] == 1

        cube = client.get("/viewer/cube/archive-fields/0?tier=lr")
        assert cube.status_code == 200
        assert cube.headers["X-Cube-Shape"] == "256,256,4"
        assert cube.headers["X-Cube-Bands"] == "VIS,Y_E,J_E,H_E"
        assert len(cube.data) == 256 * 256 * 4 * 4


def test_availability_is_memoised_on_the_collection_stamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every realism request asks for the archive availability, which reads
    the whole manifest: unchanged files answer from the memo,
    a rewritten source manifest or a deleted bundle is seen at once."""
    _, source_path = _write_collection(tmp_path, monkeypatch)
    loads: list[object] = []
    real_load = archive_fields.load_collection
    monkeypatch.setattr(archive_fields, "load_collection",
                        lambda *a, **k: loads.append(a) or real_load(*a, **k))
    first = archive_fields.availability()
    first["fields"]["mutated"] = 99                  # callers get their own copy
    second = archive_fields.availability()
    assert len(loads) == 1 and second["ready"] is True
    assert "mutated" not in second["fields"]
    source = json.loads(source_path.read_text())
    source["plan_fingerprint"] = "b" * 64
    source_path.write_bytes(_json_bytes(source))
    assert archive_fields.availability()["current"] is False
    assert len(loads) == 2
    real_load().fields[0].path.unlink()
    assert archive_fields.availability()["complete"] is False


def test_a_damaged_manifest_is_an_error_and_not_an_empty_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = _write_collection(tmp_path, monkeypatch)
    assert [entry.id for entry in listing.list_entries("archive")] == ["000"]
    manifest = json.loads(path.read_text())
    manifest["samples"][0]["ra"] = 17.6
    path.write_bytes(_json_bytes(manifest))
    listing.invalidate()
    reason = "collection_fingerprint does not match the manifest"
    with pytest.raises(tile_entry.RealTileError, match=reason):
        listing.list_entries("archive")

    assert sky_atlas.at(17.5, 66.25)["unreadable_sources"] == {"archive": f"RealTileError: {reason}"}
    with create_app().test_client() as client:
        answer = client.get("/api/real/archive")
        assert answer.status_code == 500
        assert answer.get_json()["error"] == reason
        (row,) = [item for item in client.get("/api/real/sources").get_json()["sources"]
                  if item["id"] == "archive"]
        assert row["count"] == 0 and row["reason"] == f"RealTileError: {reason}"


def test_one_answer_reads_the_manifest_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_collection(tmp_path, monkeypatch)
    (entry,) = listing.list_entries("archive")
    reads: list[Path] = []
    real_read = archive_manifest.read_manifest
    monkeypatch.setattr(archive_manifest, "read_manifest",
                        lambda path: reads.append(path) or real_read(path))
    assert listing.get_tile("archive", "000", entry=entry).lr_e.shape == (256, 256, 4)
    assert len(reads) == 1
