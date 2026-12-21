"""Focused offline tests for matched multipoint archive acquisition."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.catalog.sky_fields import parent_cutout, vis_samples
from euclid_polish_lab.eval.real_tiles import (
    archive_bundle,
    archive_download,
    archive_fields,
    archive_manifest,
    archive_plan,
)
from euclid_polish_lab.eval.real_tiles.archive_crops import BandImage, aligned_crops, read_band_image


def _parent(band: str, source_id: int) -> dict:
    return {
        "parent_id": f"{band.lower()}-{source_id:02d}",
        "mosaic_product_oid": f"{band}-oid-{source_id:02d}",
        "release_name": "Q1_R1",
        "product_type": "DpdMerBksMosaic",
        "tile_index": str(1000 + source_id),
        "file_path": f"/archive/{band}/{source_id}.fits",
        "file_name": f"{source_id}.fits",
        "instrument_name": "VIS" if band == "VIS" else "NISP",
        "filter_name": band,
        "technique": "IMAGE",
        "fov": "POLYGON ICRS 9 19 11 19 11 21 9 21",
        "coverage_clearance_deg": 0.2,
    }


def _source_manifest() -> dict:
    plan = {
        "source_release": "Q1_R1",
        "cutout_size_vis_pixels": 2560,
        "seed": 42,
    }
    samples = []
    fields = ("EDF-N", "EDF-F", "EDF-S")
    for source_id in range(44):
        samples.append({
            "sample_id": source_id,
            "anchor_id": f"{fields[source_id % 3]}-{source_id:03d}",
            "slot": 0,
            "field": fields[source_id % 3],
            "parent_id": f"vis-{source_id:02d}",
            "parent": _parent("VIS", source_id),
            "ra": 10.0 + source_id * 0.1,
            "dec": 20.0,
            "status": "written",
            "output_path": f"/remote/cutouts/sky_{source_id:04d}.fits",
        })
    return {
        "version": 1,
        "kind": "euclid_vis_noise_sampling",
        "source_release": "Q1_R1",
        "plan": plan,
        "plan_fingerprint": vis_samples.plan_fingerprint(plan),
        "samples": samples,
    }


def _new_manifest(folder: Path) -> dict:
    """The manifest of the archive fields around :func:`_source_manifest`."""
    path = folder / "vis_noise_sampling_manifest.json"
    path.write_text(json.dumps(_source_manifest()), encoding="utf-8")
    return archive_plan.new_manifest(archive_plan.read_vis_sampling(path))


def _header(*, shift_x: float = 0.0, shift_y: float = 0.0) -> fits.Header:
    header = fits.Header()
    header["RADESYS"] = "ICRS"
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CRVAL1"] = 10.0
    header["CRVAL2"] = 20.0
    header["CRPIX1"] = 301.0 + shift_x
    header["CRPIX2"] = 301.0 + shift_y
    header["CD1_1"] = -1.0 / 36000.0
    header["CD1_2"] = 0.0
    header["CD2_1"] = 0.0
    header["CD2_2"] = 1.0 / 36000.0
    header["MAGZERO"] = 25.0
    header["BUNIT"] = "adu/s"
    return header


def _raw_bands() -> dict[str, BandImage]:
    return {
        "VIS": BandImage(np.full((600, 600), 1.0, dtype=np.float32), _header()),
        "Y_E": BandImage(
            np.full((630, 630), 2.0, dtype=np.float32),
            _header(shift_x=10.0, shift_y=12.0),
        ),
        "J_E": BandImage(
            np.full((640, 640), 3.0, dtype=np.float32),
            _header(shift_x=17.0, shift_y=9.0),
        ),
        "H_E": BandImage(
            np.full((620, 620), 4.0, dtype=np.float32),
            _header(shift_x=8.0, shift_y=8.0),
        ),
    }


def test_plan_is_44_by_5_deterministic_and_does_not_change_source(tmp_path):
    source_path = tmp_path / "vis_noise_sampling_manifest.json"
    source_path.write_text(json.dumps(_source_manifest()), encoding="utf-8")
    before = source_path.read_bytes()

    sampling = archive_plan.read_vis_sampling(source_path)
    first = archive_plan.new_manifest(sampling)
    second = archive_plan.new_manifest(sampling)

    assert source_path.read_bytes() == before
    assert len(first["samples"]) == 220
    assert first["samples"] == second["samples"]
    assert [sample["position_name"] for sample in first["samples"][:5]] == [
        "center", "southwest", "southeast", "northwest", "northeast",
    ]
    assert first["samples"][219]["source_sample_id"] == 43
    assert first["samples"][219]["sample_id"] == 219
    assert first["plan"]["minimum_parent_download_size_vis_pixels"] == 1856
    assert first["plan"]["parent_download_size_vis_pixels"] == 1920
    manifest_path = tmp_path / "archive_fields_manifest.json"
    manifest_path.write_text(json.dumps(first), encoding="utf-8")
    loaded = archive_manifest.read_manifest(manifest_path)
    assert loaded.fields == ()                                  # planned, nothing downloaded
    assert loaded.collection_fingerprint == first["collection_fingerprint"]


def test_forced_redownload_is_persisted_and_ordinary_resume_does_not_reuse(
    tmp_path, monkeypatch,
):
    manifest = _new_manifest(tmp_path)
    sample = manifest["samples"][0]
    sample.update({
        "status": "cached",
        "output_path": str(tmp_path / "cutouts" / "field_0000.fits"),
        "bundle_sha256": "a" * 64,
        "bands": {"old": True},
    })
    validations = []

    def validate(target, candidate):
        validations.append((target, candidate["sample_id"]))
        return {"bundle_sha256": "b" * 64, "bands": {"new": True}}

    monkeypatch.setattr(archive_download, "check_field_bundle", validate)

    archive_download.prepare_samples(
        [sample],
        output_dir=str(tmp_path),
        plan_fingerprint=manifest["plan_fingerprint"],
        force_redownload=True,
    )
    assert validations == []
    assert sample["status"] == "planned"
    assert sample["redownload_required"] is True
    assert "bundle_sha256" not in sample
    assert sample["bands"] == {}

    # This is the next invocation after an interrupted force run.  The normal
    # resume path must honor the persisted marker and not reclaim the old file.
    archive_download.prepare_samples(
        [sample],
        output_dir=str(tmp_path),
        plan_fingerprint=manifest["plan_fingerprint"],
        force_redownload=False,
    )
    assert validations == []
    assert sample["status"] == "planned"
    assert sample["redownload_required"] is True

    # Successful atomic replacement clears the marker in the acquisition
    # loop; future ordinary runs can then validate and reuse that new bundle.
    sample.pop("redownload_required")
    archive_download.prepare_samples(
        [sample],
        output_dir=str(tmp_path),
        plan_fingerprint=manifest["plan_fingerprint"],
        force_redownload=False,
    )
    assert len(validations) == 1
    assert sample["status"] == "cached"
    assert sample["bundle_sha256"] == "b" * 64
    assert sample["bands"] == {"new": True}


def test_crop_requires_exact_common_pixel_grid():
    raw = _raw_bands()
    centre = WCS(raw["VIS"].header).celestial.pixel_to_world(300.0, 300.0)

    crops = aligned_crops(
        raw, ra=float(centre.ra.deg), dec=float(centre.dec.deg),
    )

    assert [float(crops[name].data[0, 0]) for name in crops] == [1.0, 2.0, 3.0, 4.0]
    reference_world = WCS(crops["VIS"].header).celestial.pixel_to_world(0.0, 255.0)
    for crop in crops.values():
        assert crop.data.shape == (256, 256)
        x, y = WCS(crop.header).celestial.world_to_pixel(reference_world)
        assert x == pytest.approx(0.0, abs=1e-6)
        assert y == pytest.approx(255.0, abs=1e-6)

    bad = _raw_bands()
    bad["H_E"].header["CD1_1"] *= 1.01
    with pytest.raises(ValueError, match="not on the VIS pixel grid"):
        aligned_crops(
            bad, ra=float(centre.ra.deg), dec=float(centre.dec.deg),
        )


def test_parent_cutout_covers_all_five_offset_tiles(tmp_path):
    side = archive_plan.PARENT_DOWNLOAD_VIS_PIXELS
    assert side == 1920
    header = _header(shift_x=660.0, shift_y=660.0)
    pixels = np.broadcast_to(np.float32(1.0), (side, side))
    images = {band: BandImage(pixels, header.copy()) for band in archive_manifest.BAND_NAMES}
    for sample in _new_manifest(tmp_path)["samples"][:5]:
        for crop in aligned_crops(images, ra=sample["ra"], dec=sample["dec"]).values():
            assert crop.data.shape == (256, 256)
            assert 0 <= int(crop.header["CROPX0"]) <= 1664
            assert 0 <= int(crop.header["CROPY0"]) <= 1664


def test_atomic_bundle_round_trips_through_shared_provider(tmp_path):
    manifest = _new_manifest(tmp_path)
    sample = manifest["samples"][0]
    sample["archive_parents"] = {
        band: _parent(band, 0) for band in archive_manifest.BAND_NAMES
    }
    centre = WCS(_raw_bands()["VIS"].header).celestial.pixel_to_world(300.0, 300.0)
    sample["ra"] = float(centre.ra.deg)
    sample["dec"] = float(centre.dec.deg)
    crops = aligned_crops(
        _raw_bands(), ra=sample["ra"], dec=sample["dec"],
    )
    root = tmp_path / "archive_fields"
    target = root / "cutouts" / "field_0000.fits"

    metadata = archive_bundle.write_field_bundle(target, sample, crops)

    sample.update(metadata)
    sample["status"] = "written"
    sample["output_path"] = str(target)
    manifest["collection_fingerprint"] = archive_manifest.compute_collection_fingerprint(
        manifest
    )
    manifest_path = root / "archive_fields_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    collection = archive_fields.load_collection(manifest_path)
    cube = collection.load(collection.field(0))
    assert cube.shape == (256, 256, 4)
    assert np.all(np.isfinite(cube))
    assert metadata["bundle_sha256"] == file_sha256(target)
    assert list(target.parent.iterdir()) == [target]


def test_parent_download_retries_bounded_and_validates(monkeypatch, tmp_path):
    calls = []

    def download(_ra, _dec, _config, _radius, output_file, _parent):
        calls.append(output_file)
        if len(calls) < 3:
            return False
        fits.PrimaryHDU(
            data=np.ones((300, 300), dtype=np.float32), header=_header(),
        ).writeto(output_file)
        return True

    monkeypatch.setattr(parent_cutout, "download_one_cutout", download)
    monkeypatch.setattr(parent_cutout, "RETRY_DELAYS_SECONDS", (0.0, 0.0))
    target = tmp_path / "Y_E.fits"

    image = parent_cutout.download_parent_cutout(
        10.0, 20.0, "Y_E", 1920, _parent("Y_E", 0), str(target), lambda path: read_band_image(Path(path), "Y_E"))

    assert len(calls) == 3
    assert image.data.shape == (300, 300)


def test_raw_archive_reader_accepts_numeric_extname_before_normalization(tmp_path):
    target = tmp_path / "Y_E.fits"
    header = _header()
    header["EXTNAME"] = 7
    fits.HDUList([
        fits.PrimaryHDU(
            data=np.ones((300, 300), dtype=np.float32),
            header=header,
        ),
    ]).writeto(target, output_verify="ignore")

    image = read_band_image(target, "Y_E")

    assert image.data.shape == (300, 300)
    assert image.header["EXTNAME"] == 7
