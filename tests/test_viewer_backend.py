"""Viewer backend contract C6: JSON errors, object ids/positions, tier units,
per-tier celestial WCS (``X-Cube-WCS``) and multi-channel cubes.

Every real collection publishes the FITS WCS of *the served tier's* pixel grid
(FITS 1-based convention, axis 1 = column); SR grids are the LR WCS magnified
×2 (``CD/2``, ``CRPIX → 2·CRPIX − 0.5``). The round-trip checks evaluate the
served keywords at pixel (0, 0) and compare with the source FITS WCS at the
matching source pixel (1e-9 deg).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish import photometry
from euclid_polish.config import Config
from euclid_polish_lab.catalog.catalog_object import CatalogObject
from euclid_polish_lab.eval.real_tiles import archive_fields, archive_manifest, cached_fields
from euclid_polish_lab.image import wcs_keywords
from euclid_polish_lab.web import app as web_app
from euclid_polish_lab.web.helpers import sky_records, star_mirror
from euclid_polish_lab.web.helpers import viewer_data as vd
from euclid_polish_lab.web.viewer import (
    display,
    evaluation,
    field_tiles,
    headers,
    jwst_pairs,
    nexus_tiles,
    psf_clusters,
    star_cutouts,
    synthetic_records,
)

TOL_DEG = 1e-9


def _header(*, crval=(150.1, 2.2), crpix=(4.5, 4.5), scale=0.1 / 3600,
            pc=False, bunit="electron") -> fits.Header:
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = crval
    header["CRPIX1"], header["CRPIX2"] = crpix
    if pc:
        header["PC1_1"], header["PC2_2"] = -1.0, 1.0
        header["CDELT1"], header["CDELT2"] = scale, scale
    else:
        header["CD1_1"], header["CD1_2"] = -scale, 0.0
        header["CD2_1"], header["CD2_2"] = 0.0, scale
    if bunit:
        header["BUNIT"] = bunit
    return header


def _write(path: Path, data: np.ndarray, header: fits.Header | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, np.float32), header=header).writeto(path)


def _served_wcs(response) -> WCS:
    return WCS(fits.Header(json.loads(response.headers["X-Cube-WCS"])))


def _world(wcs: WCS, x: float, y: float) -> tuple[float, float]:
    ra, dec = wcs.celestial.pixel_to_world_values(x, y)
    return float(ra), float(dec)


def _assert_same_sky(a: tuple[float, float], b: tuple[float, float]) -> None:
    assert abs(a[0] - b[0]) < TOL_DEG and abs(a[1] - b[1]) < TOL_DEG, (a, b)


@pytest.fixture
def client():
    app = web_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# WCS keyword helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pc", [False, True])
def test_wcs_keywords_round_trip_cd_and_pc(pc):
    header = _header(pc=pc)
    keywords = wcs_keywords.celestial_wcs_keywords(header)
    assert set(keywords) == {"CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1",
                             "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"}
    for x, y in ((0, 0), (7, 3)):
        _assert_same_sky(_world(WCS(fits.Header(keywords)), x, y),
                         _world(WCS(header), x, y))


def test_wcs_keywords_of_a_cube_header_and_missing_wcs():
    header = _header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"], header["NAXIS3"] = 3, 8, 8, 4
    assert wcs_keywords.celestial_wcs_keywords(header)["CTYPE1"] == "RA---TAN"
    assert wcs_keywords.celestial_wcs_keywords(fits.Header()) is None
    assert wcs_keywords.celestial_wcs_keywords(None) is None


def test_shifted_and_scaled_wcs_keywords():
    source = WCS(_header())
    keywords = wcs_keywords.celestial_wcs_keywords(_header())
    shifted = WCS(fits.Header(wcs_keywords.shifted_wcs_keywords(keywords, dx=3, dy=5)))
    _assert_same_sky(_world(shifted, 0, 0), _world(source, 3, 5))
    scaled = WCS(fits.Header(wcs_keywords.scaled_wcs_keywords(keywords, 2)))
    # SR pixels (0,0),(1,0),(0,1),(1,1) subdivide LR pixel (0,0).
    corners = [_world(scaled, x, y) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
    mean = (float(np.mean([c[0] for c in corners])), float(np.mean([c[1] for c in corners])))
    _assert_same_sky(mean, _world(source, 0, 0))
    assert wcs_keywords.scaled_wcs_keywords(None, 2) is None


def test_unit_from_bunit():
    assert headers.unit_from_header(fits.Header({"BUNIT": "electron"})) == "e-"
    assert headers.unit_from_header(fits.Header({"BUNIT": "MJy/sr"})) == "MJy/sr"
    assert headers.unit_from_header(fits.Header({"BUNIT": "ADU/s"})) == "ADU/s"
    assert headers.unit_from_header(fits.Header(), default="e-") == "e-"


# ---------------------------------------------------------------------------
# JSON errors
# ---------------------------------------------------------------------------

def test_viewer_errors_are_json(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "empty"))
    meta = client.get("/viewer/meta/nope")
    assert meta.status_code == 404
    assert meta.get_json() == {"error": "unknown collection"}
    cube = client.get("/viewer/cube/evaluation/3?tier=LR")
    assert cube.status_code == 404
    assert cube.get_json() == {"error": "index out of range"}
    bad = client.get("/viewer/meta/sky?subset=bogus")
    assert bad.status_code == 400
    assert "subset" in bad.get_json()["error"]
    unrouted = client.get("/viewer/cube/sky/not-a-number")
    assert unrouted.status_code == 404
    assert "error" in unrouted.get_json()


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

@pytest.fixture
def eval_store(tmp_path, monkeypatch):
    root = tmp_path / "eval"
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(root))
    obj = root / "lensA"
    lr_header = _header(crval=(58.68, -51.28), crpix=(4.5, 4.5))
    _write(obj / "original_stack.fits", np.ones((4, 8, 8)), lr_header)
    _write(obj / "SR.fits", np.ones((4, 16, 16)), fits.Header({"BUNIT": "electron"}))
    _write(root / "synth" / "original_stack.fits", np.ones((4, 8, 8)))
    _write(root / "synth" / "SR.fits", np.ones((4, 16, 16)))
    _write(root / "synth" / "HR.fits", np.ones((4, 16, 16)))
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "ra", "dec", "grade", "ok", "error", "out_subdir"])
        writer.writerow(["lensA", "58.68", "-51.28", "A", "True", "", "lensA"])
        writer.writerow(["s1", "", "", "syn-lens", "True", "", "synth"])
    return root, lr_header


def test_eval_meta_objects_carry_ids_positions_and_tier_units(client, eval_store):
    meta = client.get("/viewer/meta/evaluation").get_json()
    lens, synth = meta["objects"]
    assert lens["id"] == "lensA" and synth["id"] == "synth"
    assert (lens["ra"], lens["dec"]) == (58.68, -51.28)
    assert "ra" not in synth and "dec" not in synth
    units = {tier["key"]: tier.get("unit") for tier in meta["tiers"]}
    assert units["LR"] == units["SR"] == units["HR"] == "e-"


def test_objects_resolve_by_id(client, eval_store):
    """``?id=`` addresses an object by its stable meta id (spec §9.4)."""
    by_id = client.get("/viewer/cube/evaluation?id=synth&tier=HR")
    assert by_id.status_code == 200, by_id.get_json()
    by_index = client.get("/viewer/cube/evaluation/1?tier=HR")
    assert by_id.data == by_index.data
    assert by_id.headers["X-Cube-Index"] == by_index.headers["X-Cube-Index"] == "1"
    assert "X-Cube-Index" in by_id.headers["Access-Control-Expose-Headers"].split(",")
    lens = client.get("/viewer/cube/evaluation?id=lensA&tier=LR")
    assert lens.headers["X-Cube-Index"] == "0" and "X-Cube-WCS" in lens.headers

    assert client.get("/viewer/meta/evaluation?id=synth").get_json()["index"] == 1
    assert "index" not in client.get("/viewer/meta/evaluation").get_json()
    for url in ("/viewer/cube/evaluation?id=nope&tier=LR",
                "/viewer/meta/evaluation?id=nope"):
        missing = client.get(url)
        assert missing.status_code == 404
        assert missing.get_json() == {"error": "unknown object id: nope"}
    no_id = client.get("/viewer/cube/evaluation?tier=LR")
    assert no_id.status_code == 400 and "id" in no_id.get_json()["error"]


def test_eval_cube_wcs_matches_the_fits_and_sr_is_magnified(client, eval_store):
    _root, lr_header = eval_store
    lr = client.get("/viewer/cube/evaluation/0?tier=LR")
    assert lr.status_code == 200
    assert lr.headers["X-Cube-Unit"] == "e-"
    exposed = lr.headers["Access-Control-Expose-Headers"].split(",")
    assert {"X-Cube-WCS", "X-Cube-Unit"} <= set(exposed)
    _assert_same_sky(_world(_served_wcs(lr), 0, 0), _world(WCS(lr_header), 0, 0))

    sr = client.get("/viewer/cube/evaluation/0?tier=SR")
    served = _served_wcs(sr)
    corners = [_world(served, x, y) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
    _assert_same_sky(
        (float(np.mean([c[0] for c in corners])), float(np.mean([c[1] for c in corners]))),
        _world(WCS(lr_header), 0, 0))
    # A synthetic object has no sky position.
    assert "X-Cube-WCS" not in client.get("/viewer/cube/evaluation/1?tier=HR").headers


# ---------------------------------------------------------------------------
# archive-fields
# ---------------------------------------------------------------------------

def test_archive_field_cube_serves_the_vis_hdu_wcs(client, tmp_path, monkeypatch):
    path = tmp_path / "field_0001.fits"
    vis_header = _header(crval=(61.2, -48.4), crpix=(128.5, 128.5))
    hdus = [fits.PrimaryHDU()]
    for band in vd.BAND_NAMES:
        hdus.append(fits.ImageHDU(np.zeros((4, 4), np.float32), header=vis_header, name=band))
    fits.HDUList(hdus).writeto(path)
    field = archive_manifest.ArchiveField(
        sample_id=7, source_sample_id=1, parent_id="p1", field="EDF-F",
        ra=61.2, dec=-48.4, source_release="Q1_R1", source_plan_fingerprint="x",
        position_index=0, position_name="north", path=path, bundle_sha256="")
    monkeypatch.setattr(archive_fields, "availability", lambda: {"ready": True})
    monkeypatch.setattr(archive_fields, "load_collection", lambda: SimpleNamespace(
        comparison_fields=(field,), load=lambda _field: np.zeros((256, 256, 4), np.float32)))

    meta = client.get("/viewer/meta/archive-fields").get_json()
    assert meta["objects"][0]["id"] == "7"
    assert meta["tiers"][0]["unit"] == "e-"
    cube = client.get("/viewer/cube/archive-fields/0?tier=lr")
    assert cube.headers["X-Cube-Unit"] == "e-"
    _assert_same_sky(_world(_served_wcs(cube), 0, 0), _world(WCS(vis_header), 0, 0))


def test_archive_field_labels_come_from_the_position(client, tmp_path, monkeypatch):
    """EDF-F/EDF-S were swapped in the stored label; the payload exposes the
    position-derived ``field`` and keeps ``stored_field``."""
    field = archive_manifest.ArchiveField(
        sample_id=3, source_sample_id=0, parent_id="p", field="EDF-S",
        ra=52.93, dec=-28.09, source_release="Q1_R1", source_plan_fingerprint="x",
        position_index=0, position_name="c", path=tmp_path / "x.fits",
        bundle_sha256="")
    monkeypatch.setattr(archive_fields, "availability", lambda: {"ready": True})
    monkeypatch.setattr(archive_fields, "load_collection",
                        lambda: SimpleNamespace(comparison_fields=(field,)))
    obj = client.get("/viewer/meta/archive-fields").get_json()["objects"][0]
    assert obj["field"] == "EDF-F"
    assert obj["stored_field"] == "EDF-S"


# ---------------------------------------------------------------------------
# real-field
# ---------------------------------------------------------------------------

def test_real_field_tiles_carry_offset_wcs_and_positions(client, tmp_path, monkeypatch):
    field_header = _header(crval=(267.42, 64.89), crpix=(10.5, 10.5))
    _write(tmp_path / "original_stack.fits", np.zeros((4, 20, 20)), field_header)
    cubes = tmp_path / "cubes"
    for tile in range(4):
        cubes.mkdir(exist_ok=True)
        np.save(cubes / f"lr_{tile:03d}.npy", np.zeros((10, 10, 4), np.float32))
        np.save(cubes / f"sr_{tile:03d}.npy", np.zeros((20, 20, 4), np.float32))
    manifest = {"field_id": "f1", "count": 4, "grid_side": 2, "tile_size": 10,
                "member_labels": [], "combiner_kinds": [], "pca_n": 0}
    monkeypatch.setattr(field_tiles, "_manifest", lambda _params: manifest)
    monkeypatch.setattr(cached_fields, "field_dir", lambda _identifier: tmp_path)

    meta = client.get("/viewer/meta/real-field").get_json()
    tile3 = meta["objects"][3]
    assert tile3["id"] == "f1/003"
    center = _world(WCS(field_header), 14.5, 14.5)      # tile (1,1) centre
    _assert_same_sky((tile3["ra"], tile3["dec"]), center)

    lr = client.get("/viewer/cube/real-field/3?tier=lr")
    _assert_same_sky(_world(_served_wcs(lr), 0, 0), _world(WCS(field_header), 10, 10))
    sr = client.get("/viewer/cube/real-field/3?tier=sr")
    served = _served_wcs(sr)
    corners = [_world(served, x, y) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
    _assert_same_sky(
        (float(np.mean([c[0] for c in corners])), float(np.mean([c[1] for c in corners]))),
        _world(WCS(field_header), 10, 10))
    assert sr.headers["X-Cube-Unit"] == "e-"


def test_the_saved_planes_of_a_real_field_still_open(tmp_path, monkeypatch):
    """A field saved with several networks: their average, the gate's image and each network."""
    _write(tmp_path / "original_stack.fits", np.zeros((4, 10, 10)), _header())
    cubes = tmp_path / "cubes"
    cubes.mkdir()
    for value, tier in enumerate(("sr", "comb_spatial_gate", "member0", "member2")):
        np.save(cubes / f"{tier}_000.npy", np.full((20, 20, 4), value, np.float32))
    manifest = {"field_id": "f1", "count": 1, "grid_side": 1, "tile_size": 10,
                "member_labels": ["170·psnr", "171·psnr", "172·psnr"]}
    monkeypatch.setattr(field_tiles, "_manifest", lambda _params: manifest)
    monkeypatch.setattr(cached_fields, "field_dir", lambda _identifier: tmp_path)

    meta = field_tiles._meta({})
    assert meta["default_tier"] == "sr" and meta["member_labels"] == manifest["member_labels"]
    assert {tier["key"] for tier in meta["tiers"]} == {"sr", "comb_spatial_gate", "member0", "member2"}
    for value, tier in enumerate(("sr", "comb_spatial_gate", "member0", "member2")):
        cube, info = field_tiles._cube(0, tier, {})
        assert np.all(cube == value) and info["label"]
    assert field_tiles._cube(0, "member2", {})[1]["label"].startswith("SR 172·psnr")


# ---------------------------------------------------------------------------
# nexus-field and jwst-euclid
# ---------------------------------------------------------------------------

def test_nexus_tiles_serve_lr_sr_and_jwst_wcs(client, tmp_path, monkeypatch):
    lr_header = _header(crval=(268.28, 65.1), crpix=(1768.0, -3629.0), pc=True,
                        bunit="")
    jwst_header = _header(crval=(268.46, 65.1), crpix=(-3035.5, 11806.5),
                          scale=0.03 / 3600, pc=True, bunit="MJy/sr")
    _write(tmp_path / "tiles" / "lr.fits", np.zeros((4, 5, 5)), lr_header)
    _write(tmp_path / "tiles" / "sr.fits", np.zeros((4, 10, 10)), lr_header)
    _write(tmp_path / "tiles" / "jwst.fits", np.zeros((17, 17)), jwst_header)
    manifest = {"field_id": "nx", "filter": "F200W", "tiles": [{
        "index": 0, "ra_deg": 268.3, "dec_deg": 65.1,
        "lr_file": "tiles/lr.fits", "jwst_file": "tiles/jwst.fits",
        "inference": {"files": {"starfull": "tiles/sr.fits"},
                      "pixel_scale_arcsec": 0.05},
        "jwst_metadata": {"pixel_scale_arcsec": [0.03, 0.03]},
    }]}
    monkeypatch.setattr(nexus_tiles, "_field_manifest", lambda _params: (manifest, str(tmp_path)))

    meta = client.get("/viewer/meta/nexus-field?field=nx").get_json()
    obj = meta["objects"][0]
    assert (obj["id"], obj["ra"], obj["dec"]) == ("nx/0000", 268.3, 65.1)
    units = {tier["key"]: tier.get("unit") for tier in meta["tiers"]}
    assert units == {"lr": "e-", "sr": "e-", "jwst": "MJy/sr", "jwst_blur": "MJy/sr"}

    lr = client.get("/viewer/cube/nexus-field/0?tier=lr&field=nx")
    _assert_same_sky(_world(_served_wcs(lr), 0, 0), _world(WCS(lr_header), 0, 0))
    jwst = client.get("/viewer/cube/nexus-field/0?tier=jwst&field=nx")
    assert jwst.headers["X-Cube-Unit"] == "MJy/sr"
    _assert_same_sky(_world(_served_wcs(jwst), 0, 0), _world(WCS(jwst_header), 0, 0))
    blur = client.get("/viewer/cube/nexus-field/0?tier=jwst_blur&field=nx")
    _assert_same_sky(_world(_served_wcs(blur), 0, 0), _world(WCS(jwst_header), 0, 0))
    sr = client.get("/viewer/cube/nexus-field/0?tier=sr&field=nx")
    served = _served_wcs(sr)
    corners = [_world(served, x, y) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
    _assert_same_sky(
        (float(np.mean([c[0] for c in corners])), float(np.mean([c[1] for c in corners]))),
        _world(WCS(lr_header), 0, 0))


def test_jwst_euclid_pair_serves_lr_and_native_jwst_wcs(client, tmp_path, monkeypatch):
    lr_header = _header(crval=(53.16, -27.78), crpix=(3.0, 3.0))
    jwst_header = _header(crval=(53.16, -27.78), crpix=(8.0, 8.0),
                          scale=0.03 / 3600, bunit="MJy/sr")
    _write(tmp_path / "lr.fits", np.zeros((4, 6, 6)), lr_header)
    _write(tmp_path / "jwst.fits", np.zeros((16, 16)), jwst_header)
    manifest = {
        "field_id": "pair1", "target_name": "JADES", "ra_deg": 53.16,
        "dec_deg": -27.78, "size_arcsec": 0.6,
        "files": {"euclid": "lr.fits"},
        "jwst_bands": [{"key": "jwst0", "filter": "F200W", "file": "jwst.fits",
                        "native_is_field_cutout": True,
                        "metadata": {"pixel_scale_arcsec": [0.03, 0.03]}}],
    }
    monkeypatch.setattr(jwst_pairs, "_saved_pairs",
                        lambda: [(manifest, str(tmp_path))])

    meta = client.get("/viewer/meta/jwst-euclid").get_json()
    obj = meta["objects"][0]
    assert (obj["id"], obj["ra"], obj["dec"]) == ("pair1", 53.16, -27.78)
    lr = client.get("/viewer/cube/jwst-euclid/0?tier=lr")
    _assert_same_sky(_world(_served_wcs(lr), 0, 0), _world(WCS(lr_header), 0, 0))
    jwst = client.get("/viewer/cube/jwst-euclid/0?tier=jwst&jwst_band=F200W")
    assert jwst.headers["X-Cube-Unit"] == "MJy/sr"
    _assert_same_sky(_world(_served_wcs(jwst), 0, 0), _world(WCS(jwst_header), 0, 0))


@pytest.mark.parametrize("jwst_band", ["F200W", "colour"])
def test_a_jwst_image_without_a_recorded_pixel_scale_uses_that_of_its_wcs(client, tmp_path, monkeypatch, jwst_band):
    header = _header(crval=(53.16, -27.78), crpix=(8.0, 8.0), scale=0.03 / 3600, bunit="MJy/sr")
    _write(tmp_path / "jwst.fits", np.ones((16, 16)), header)
    manifest = {"field_id": "pair1", "jwst_bands": [
        {"filter": "F200W", "file": "jwst.fits", "native_is_field_cutout": True}]}
    monkeypatch.setattr(jwst_pairs, "_saved_pairs", lambda: [(manifest, str(tmp_path))])
    response = client.get(f"/viewer/cube/jwst-euclid/0?tier=jwst&jwst_band={jwst_band}")
    assert response.status_code == 200
    assert float(response.headers["X-Cube-Pixscale"]) == pytest.approx(0.03)


def test_a_nexus_image_without_a_recorded_pixel_scale_uses_that_of_its_wcs(client, tmp_path, monkeypatch):
    _write(tmp_path / "jwst.fits", np.ones((16, 16)), _header(scale=0.03 / 3600))
    manifest = {"field_id": "n", "filter": "F200W", "tiles": [{"index": 0, "jwst_file": "jwst.fits"}]}
    monkeypatch.setattr(nexus_tiles, "_field_manifest", lambda _params: (manifest, str(tmp_path)))
    response = client.get("/viewer/cube/nexus-field/0?field=n&tier=jwst")
    assert response.status_code == 200
    assert float(response.headers["X-Cube-Pixscale"]) == pytest.approx(0.03)


def test_a_cube_without_any_pixel_scale_is_refused(client, tmp_path, monkeypatch):
    _write(tmp_path / "jwst.fits", np.ones((16, 16)), fits.Header())
    manifest = {"field_id": "n", "filter": "F200W", "tiles": [{"index": 0, "jwst_file": "jwst.fits"}]}
    monkeypatch.setattr(nexus_tiles, "_field_manifest", lambda _params: (manifest, str(tmp_path)))
    for tier in ("jwst", "jwst_blur"):
        response = client.get(f"/viewer/cube/nexus-field/0?field=n&tier={tier}")
        assert response.status_code == 415
        assert "no pixel scale" in response.get_json()["error"]


# ---------------------------------------------------------------------------
# multi-channel cubes and ids
# ---------------------------------------------------------------------------

def test_channel_first_cubes_with_many_channels_are_not_misread():
    assert display.as_hwc(np.zeros((24, 64, 64))).shape == (64, 64, 24)
    assert display.as_hwc(np.zeros((4, 53, 53))).shape == (53, 53, 4)
    assert display.as_hwc(np.zeros((64, 64, 24))).shape == (64, 64, 24)
    assert display.as_hwc(np.zeros((53, 53, 4))).shape == (53, 53, 4)
    # FITS cubes are channel-first by convention, even when tiny.
    assert display.as_hwc(np.zeros((24, 16, 16)), layout="chw").shape == (16, 16, 24)
    assert display.as_hwc(np.zeros((16, 16, 24)), layout="hwc").shape == (16, 16, 24)


def test_a_24_channel_fits_cube_is_served_channel_last(tmp_path, monkeypatch):
    root = tmp_path / "eval"
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(root))
    _write(root / "o" / "original_stack.fits", np.zeros((4, 8, 8)))
    _write(root / "o" / "SR.fits", np.zeros((24, 16, 16)))
    (root / "manifest.csv").write_text("id,ok,out_subdir\no,True,o\n")
    cube, _info = evaluation._cube(0, "SR", {})
    assert cube.shape == (16, 16, 24)


def test_route_serves_a_24_channel_cube(client, monkeypatch):
    monkeypatch.setattr(
        vd, "get_cube",
        lambda *_args: (np.zeros((16, 16, 24), np.float32),
                        {"label": "multi", "pixscale": 0.05, "unit": "arb"}))
    response = client.get("/viewer/cube/ensemble/0?tier=member0")
    assert response.status_code == 200, response.get_json()
    assert response.headers["X-Cube-Shape"] == "16,16,24"
    assert len(response.headers["X-Cube-Bands"].split(",")) == 24
    assert len(response.data) == 16 * 16 * 24 * 4


def test_cutouts_objects_carry_their_catalogue_positions(tmp_path, monkeypatch):
    """C6: real Euclid star cutouts publish ``ra``/``dec`` from ``stars.csv``
    (skipped when not finite); ids stay the sorted star ids."""
    stars = []
    for sid, ra, dec in ((12, 52.5, -28.25), (3, 61.0, -48.5), (7, float("nan"), 1.0),
                         (9, 10.0, 20.0)):
        star = CatalogObject(ra=ra, dec=dec, id=sid)
        for band in vd.BAND_NAMES:
            star.set_valid(64, band=band)
        stars.append(star)
    stars[-1].flags["valid"].pop("H_E", None)          # not valid in all 4 bands
    CatalogObject.write(stars, str(tmp_path / Config.CATALOG_FILE))
    # The navigator reads the synchronised mirror only (no SSH, offline-safe).
    monkeypatch.setattr(star_mirror, "cached_catalog_dir", lambda: str(tmp_path))

    meta = vd.get_meta("cutouts", {})

    assert [obj["id"] for obj in meta["objects"]] == ["3", "7", "12"]
    by_id = {obj["id"]: obj for obj in meta["objects"]}
    assert (by_id["3"]["ra"], by_id["3"]["dec"]) == (61.0, -48.5)
    assert (by_id["12"]["ra"], by_id["12"]["dec"]) == (52.5, -28.25)
    assert "ra" not in by_id["7"] and "dec" not in by_id["7"]
    assert meta["count"] == 3
    assert star_mirror.four_band_stars() == (64, [3, 7, 12])


def _cutout_files(tmp_path, monkeypatch, magzero):
    """One star (id 3) whose four band cutouts are 1 ADU/s everywhere, with
    ``magzero[band]`` as its MAGZERO card (None: no card)."""
    paths = {}
    for band in vd.BAND_NAMES:
        header = _header(bunit="")
        if magzero.get(band) is not None:
            header["MAGZERO"] = magzero[band]
        path = tmp_path / band / "star_0003_8.fits"
        _write(path, np.ones((8, 8)), header)
        paths[band] = str(path)
    monkeypatch.setattr(star_cutouts, "four_band_stars", lambda: (8, [3]))
    monkeypatch.setattr(star_cutouts, "local_star_cutout", lambda band, _sid, _size: paths[band])


def test_a_cutout_whose_copy_broke_off_is_named_and_not_kept(tmp_path, monkeypatch, client):
    monkeypatch.setattr(Config, "DEFAULT_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(star_cutouts, "four_band_stars", lambda: (8, [3]))

    class _SSH:
        def is_connected(self):
            return True

        def rsync_pull(self, _remote, local_dir, timeout=0):
            os.makedirs(local_dir, exist_ok=True)
            with open(os.path.join(local_dir, "star_0003_8.fits"), "wb") as part:
                part.write(b"half a file")
            return 12, "", "rsync: connection unexpectedly closed"

    monkeypatch.setattr(star_mirror.STATE, "ssh", _SSH())
    answer = client.get("/viewer/cube/cutouts/0?tier=real")
    assert answer.status_code == 404
    assert "code 12: rsync: connection unexpectedly closed" in answer.get_json()["error"]
    assert not list(tmp_path.rglob("star_0003_8.fits"))
    monkeypatch.setattr(star_mirror.STATE, "ssh", None)
    assert "FASRC is not connected" in client.get("/viewer/cube/cutouts/0?tier=real").get_json()["error"]


def test_cutouts_are_served_in_electrons_via_magzero(tmp_path, monkeypatch):
    """The archive cutouts are ADU/s; each band is served in electrons over its
    stack (its MAGZERO), so the console's absolute e⁻ knee shows them (no
    page-side auto stretch)."""
    zeropoints = {"VIS": 24.6, "Y_E": 29.8, "J_E": 30.0, "H_E": 29.9}
    _cutout_files(tmp_path, monkeypatch, zeropoints)
    cube, info = vd.get_cube("cutouts", 0, "real", {})
    assert info["unit"] == "e-" and "display_scale" not in info
    for k, band in enumerate(vd.BAND_NAMES):
        factor = photometry.adu_per_s_to_electrons_factor(zeropoints[band], Config.get_band(band))
        assert float(cube[0, 0, k]) == pytest.approx(factor, rel=1e-5)
    assert "e- via MAGZERO" in info["label"]
    monkeypatch.setattr(star_cutouts, "four_band_star_objects", lambda: (8, []))
    assert vd.get_meta("cutouts", {})["tiers"] == [{"key": "real", "label": "Euclid", "unit": "e-"}]


def test_cutouts_without_magzero_stay_native_with_a_display_scale(tmp_path, monkeypatch):
    _cutout_files(tmp_path, monkeypatch, {"VIS": 24.6, "Y_E": None, "J_E": 30.0, "H_E": 29.9})
    cube, info = vd.get_cube("cutouts", 0, "real", {})
    assert info["unit"] == "ADU/s" and float(cube[0, 0, 0]) == 1.0
    assert info["display_scale"] == pytest.approx(3000.0)       # robust bright end → white


def test_cutouts_cube_unit_is_the_authority_over_the_meta_tier_unit(tmp_path, monkeypatch, client):
    """The meta names the collection's usual unit (e⁻) without opening every
    cutout; a cutout without MAGZERO says ADU/s in its own X-Cube-Unit, which
    the viewer reads first (controller: X-Cube-Unit, else the tier's unit)."""
    _cutout_files(tmp_path, monkeypatch, {"VIS": 24.6, "Y_E": None, "J_E": 30.0, "H_E": 29.9})
    monkeypatch.setattr(star_cutouts, "four_band_star_objects", lambda: (8, []))
    meta = client.get("/viewer/meta/cutouts").get_json()
    assert meta["tiers"][0]["unit"] == "e-"
    cube = client.get("/viewer/cube/cutouts/0?tier=real")
    assert cube.status_code == 200
    assert cube.headers["X-Cube-Unit"] == "ADU/s"
    assert float(cube.headers["X-Cube-Display-Scale"]) == pytest.approx(3000.0)


def test_sky_and_psf_objects_have_stable_ids(tmp_path, monkeypatch):
    for kind in ("dirty", "hr"):
        (tmp_path / f"{kind}_test.tfrecord").touch()
    monkeypatch.setattr(synthetic_records, "records_local_dir", lambda: str(tmp_path))
    monkeypatch.setattr(synthetic_records, "record_count", lambda *_args: 2)
    monkeypatch.setattr(sky_records, "sr_count", lambda _subset: 0)
    sky = vd.get_meta("sky", {})
    assert [obj["id"] for obj in sky["objects"]] == ["test:0", "test:1"]
    assert all(tier.get("unit") == "e-" for tier in sky["tiers"])

    path = tmp_path / "psf.fits"
    hdus = [fits.PrimaryHDU(np.zeros((3, 3), np.float32))]
    hdus += [fits.ImageHDU(np.zeros((3, 3), np.float32)) for _ in range(2)]
    fits.HDUList(hdus).writeto(path)
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps({"clusters": [
        {"ra": 1.0, "dec": 2.0, "n_stars": 5}, {"ra": 3.0, "dec": 4.0, "n_stars": 6}]}))
    monkeypatch.setattr(psf_clusters, "_band_files", lambda: {"VIS": str(path)})
    monkeypatch.setattr(psf_clusters, "cached_psf_clusters_json", lambda: str(clusters))
    psfs = vd.get_meta("psfs", {})
    assert [obj["id"] for obj in psfs["objects"]] == ["cluster-001", "cluster-002"]
    assert (psfs["objects"][1]["ra"], psfs["objects"][1]["dec"]) == (3.0, 4.0)
    assert psfs["tiers"][0]["unit"] == "arb"
