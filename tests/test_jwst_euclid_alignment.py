from __future__ import annotations

import gzip
import json
import shutil
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from euclid_polish.catalog import downloaded_fits, jwst_downloads, jwst_overlap, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import (
    inference,
    locations,
    nexus_field,
    nexus_mosaics,
    nexus_tiles,
    pair_download,
    registration,
)
from euclid_polish.eval.real_tiles import fits_images, nexus, pairs
from euclid_polish.eval.stored_models import model_list, output_store, prediction
from euclid_polish.io import fits_plane
from euclid_polish.web.helpers import viewer_data
from tests import _real_fixtures as fx


def test_field_id_is_stable_and_path_safe():
    identifier = locations.field_id("ESA", "123/456", "jw-obs:1", 30.0)
    assert identifier == "ESA-123-456-jw-obs-1-s30"
    assert "/" not in identifier
    assert " " not in identifier


def test_nexus_pair_id_and_public_product_options_are_stable():
    identifier = nexus_mosaics.nexus_pair_id(268.4625, 65.19917, "f444w", 30.0)
    assert identifier == "nexus-qdr-ep05-F444W-location-ra268.4625000-dec65.1991700-s30"
    assert "/" not in identifier
    options = {item["filter"]: item for item in nexus_mosaics.nexus_product_options()}
    assert options["F200W"]["pixel_scale_mas"] == 30
    assert options["F444W"]["pixel_scale_mas"] == 60


def _nexus_wcs(scale_arcsec: float = 0.03) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [1.0, 1.0]
    wcs.wcs.crval = [268.4625, 65.19917]
    wcs.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _gzip_mosaic(tmp_path: Path, data: np.ndarray, wcs: WCS) -> Path:
    """A gzip-compressed single-HDU mosaic like the NEXUS quick release."""
    plain = tmp_path / "nexus_mosaic.fits"
    header = wcs.to_header()
    header["BUNIT"] = "MJy/sr"
    fits.PrimaryHDU(data, header=header).writeto(plain)
    packed = tmp_path / "nexus_mosaic.fits.gz"
    with plain.open("rb") as source, gzip.open(packed, "wb") as target:
        shutil.copyfileobj(source, target)
    plain.unlink()
    return packed


def _no_whole_mosaic_reads(monkeypatch, mosaic: Path) -> None:
    """Fail if the mosaic is ever read whole through ``_find_image``."""
    whole = fits_images.find_image

    def guarded(path):
        assert Path(path) != mosaic, "the NEXUS mosaic must never be read whole"
        return whole(path)

    monkeypatch.setattr(fits_images, "find_image", guarded)


def test_nexus_source_tiles_use_exact_255_pixel_euclid_footprints(tmp_path, monkeypatch):
    data = np.ones((1700, 1700), dtype=">f4")
    data[850:, 850:] = np.nan                     # an empty cell is skipped
    mosaic = _gzip_mosaic(tmp_path, data, _nexus_wcs())
    _no_whole_mosaic_reads(monkeypatch, mosaic)
    plane, header, wcs, tiles = nexus_mosaics.source_tiles(mosaic, filter_name="F200W")
    try:
        assert tiles == [(0, 0, 850, 850), (850, 0, 1700, 850), (0, 850, 850, 1700)]
        assert plane.shape == (1700, 1700) and header["BUNIT"] == "MJy/sr"
        assert wcs.has_celestial
        np.testing.assert_array_equal(plane[0:850, 850:1700], np.ones((850, 850), np.float32))
    finally:
        plane.close()


@pytest.mark.parametrize("pixel", [(1200, 1000), (3, 1995)])   # interior, partial edge
def test_nexus_cutout_is_cropped_from_the_plane_not_the_whole_mosaic(tmp_path, monkeypatch, pixel):
    rng = np.random.default_rng(7)
    data = rng.normal(10.0, 1.0, size=(2000, 2400)).astype(">f4")      # 19 MB
    # Scale the reader's buffers to the test plane (the real ones are 32 MB
    # chunks / 256 MB strips for a 4.46 GB mosaic).
    monkeypatch.setattr(fits_plane, "CHUNK_BYTES", 1 << 20)
    monkeypatch.setattr(fits_plane, "STRIP_CACHE_BYTES", 1 << 20)
    wcs = _nexus_wcs()
    mosaic = _gzip_mosaic(tmp_path, data, wcs)
    header_wcs = WCS(fits.getheader(mosaic)).celestial
    centre = header_wcs.pixel_to_world(*pixel)
    reference = registration.native_sky_cutout(
        np.asarray(data, np.float32), header_wcs, centre, 6.0)
    _no_whole_mosaic_reads(monkeypatch, mosaic)
    destination = tmp_path / "cutout.fits"
    tracemalloc.start()
    try:
        cutout, cutout_header, cutout_wcs = nexus_mosaics.write_cutout(
            mosaic, ra=float(centre.ra.deg), dec=float(centre.dec.deg), size_arcsec=6.0,
            destination=destination)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(cutout, reference[0])
    assert cutout.dtype == np.float32
    assert cutout_wcs.wcs.compare(reference[1].wcs)
    assert cutout_header["BUNIT"] == "MJy/sr"
    np.testing.assert_array_equal(fits.getdata(destination), cutout)
    assert peak < data.nbytes / 4, f"peak {peak / 1e6:.1f} MB for a {data.nbytes / 1e6:.1f} MB mosaic"


def test_nexus_field_viewer_reads_saved_255_pixel_tiles(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    identifier = nexus_mosaics.nexus_field_id("F200W")
    root = nexus.nexus_field_root() / identifier / "tiles"
    root.mkdir(parents=True)
    fits.PrimaryHDU(np.ones((255, 255), dtype=np.float32)).writeto(root / "euclid.fits")
    fits.PrimaryHDU(np.ones((850, 850), dtype=np.float32)).writeto(root / "jwst.fits")
    manifest = {
        "field_id": identifier, "filter": "F200W", "count": 1,
        "tiles": [{"ra_deg": 268.4625, "dec_deg": 65.19917,
                   "euclid_file": "tiles/euclid.fits", "jwst_file": "tiles/jwst.fits",
                   "jwst_metadata": {"pixel_scale_arcsec": [0.03, 0.03]}}],
    }
    (root.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    meta = viewer_data._nexus_field_meta({"field": identifier})
    euclid, _euclid_meta = viewer_data._nexus_field_cube(0, "lr", {"field": identifier})
    jwst, jwst_meta = viewer_data._nexus_field_cube(0, "jwst", {"field": identifier})

    assert meta["count"] == 1
    assert meta["tiers"][0]["label"] == "LR · Euclid · 255 px"
    assert [tier["key"] for tier in meta["tiers"]] == [
        "lr", "sr", "jwst", "jwst_blur",
    ]
    assert meta["objects"][0]["tiers"] == ["lr", "jwst", "jwst_blur"]
    assert euclid.shape == (255, 255, 1)
    assert jwst.shape == (850, 850, 1)
    assert jwst_meta["pixscale"] == 0.03


def test_nexus_download_reuses_cached_tiles_while_filling_missing_bands(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [1.0, 1.0]
    wcs.wcs.crval = [268.4625, 65.19917]
    wcs.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    source = np.ones((850, 850), dtype=np.float32)
    calls: list[str] = []

    monkeypatch.setattr(nexus_mosaics, "download_mosaic", lambda *_args, **_kwargs: tmp_path / "nexus.fits")
    monkeypatch.setattr(nexus_mosaics, "source_tiles",
        lambda *_args, **_kwargs: (source, header, wcs, [(0, 0, 850, 850)]),
    )

    def write_jwst(_data, _header, _wcs, _bounds, destination, **_kwargs):
        fits.PrimaryHDU(source, header=header).writeto(destination, overwrite=True)
        return source, header, wcs, 268.4625, 65.19917

    def fetch_cutout_at(*, ra, dec, band_name, output_file, cutout_size_vis_pixels, **_kwargs):
        calls.append(band_name)
        data = np.ones((cutout_size_vis_pixels, cutout_size_vis_pixels), dtype=np.float32)
        cutout_header = header.copy()
        # Real archive cutouts always carry their ADU/s zeropoint and are
        # centred on the requested position.
        cutout_header["MAGZERO"] = {"VIS": 24.6, "Y_E": 29.8,
                                    "J_E": 30.0, "H_E": 29.9}[band_name]
        cutout_header["CRVAL1"], cutout_header["CRVAL2"] = ra, dec
        cutout_header["CRPIX1"] = cutout_header["CRPIX2"] = (cutout_size_vis_pixels + 1) / 2
        fits.PrimaryHDU(data, header=cutout_header).writeto(output_file, overwrite=True)
        return True, None

    monkeypatch.setattr(nexus_mosaics, "write_source_tile", write_jwst)
    monkeypatch.setattr(q1_cutouts, "fetch_q1_cutout", fetch_cutout_at)

    first = nexus_field.download_nexus_field(filter_name="F200W")
    second = nexus_field.download_nexus_field(filter_name="F200W")

    assert calls == ["VIS", "Y_E", "J_E", "H_E"]
    assert "four_band_error" not in first["tiles"][0], first["tiles"][0].get("four_band_error")
    assert first["tiles"][0]["lr_file"] == second["tiles"][0]["lr_file"]
    assert set(first["tiles"][0]["euclid_files"]) == set(Config.LR_INPUT_BAND_NAMES)


def test_nexus_download_crops_rounded_archive_vis_cutouts_to_exact_tiles(tmp_path, monkeypatch):
    """The archive rounds a 255-px request up to 256/257 px; keep the tile."""
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    source_wcs = WCS(naxis=2)
    source_wcs.wcs.crpix = [1.0, 1.0]
    source_wcs.wcs.crval = [268.4625, 65.19917]
    source_wcs.wcs.cdelt = [-0.03 / 3600.0, 0.03 / 3600.0]
    source_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    source = np.ones((850, 850), dtype=np.float32)
    vis_requests: list[int] = []

    monkeypatch.setattr(nexus_mosaics, "download_mosaic", lambda *_args, **_kwargs: tmp_path / "nexus.fits")
    monkeypatch.setattr(nexus_mosaics, "source_tiles",
        lambda *_args, **_kwargs: (source, source_wcs.to_header(), source_wcs, [(0, 0, 850, 850)]),
    )

    def write_jwst(_data, _header, _wcs, _bounds, destination, **_kwargs):
        fits.PrimaryHDU(source, header=source_wcs.to_header()).writeto(destination, overwrite=True)
        return source, source_wcs.to_header(), source_wcs, 268.4625, 65.19917

    def fetch_cutout_at(*, ra, dec, band_name, output_file, cutout_size_vis_pixels, **_kwargs):
        # Mimic the Euclid cutout service: a CD-matrix TAN grid centred on the
        # request whose side is rounded up by one or two native pixels.
        scale = 0.1 if band_name == "VIS" else 0.3
        side = int(round(cutout_size_vis_pixels * 0.1 / scale))
        if band_name == "VIS":
            vis_requests.append(cutout_size_vis_pixels)
        ny, nx = side + 2, side + 1
        header = fits.Header()
        header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
        header["CRVAL1"], header["CRVAL2"] = ra, dec
        header["CRPIX1"], header["CRPIX2"] = (nx + 1) / 2, (ny + 1) / 2
        header["CD1_1"], header["CD1_2"] = -scale / 3600.0, 0.0
        header["CD2_1"], header["CD2_2"] = 0.0, scale / 3600.0
        header["MAGZERO"] = {"VIS": 24.6, "Y_E": 29.8, "J_E": 30.0, "H_E": 29.9}[band_name]
        fits.PrimaryHDU(np.ones((ny, nx), dtype=np.float32), header=header).writeto(
            output_file, overwrite=True,
        )
        return True, None

    monkeypatch.setattr(nexus_mosaics, "write_source_tile", write_jwst)
    monkeypatch.setattr(q1_cutouts, "fetch_q1_cutout", fetch_cutout_at)

    manifest = nexus_field.download_nexus_field(filter_name="F200W")

    tile = manifest["tiles"][0]
    assert "four_band_error" not in tile, tile.get("four_band_error")
    assert vis_requests and all(side > 255 for side in vis_requests)
    root = nexus.nexus_field_root() / manifest["field_id"]
    vis, _header, vis_wcs, _name = fits_images.find_image(root / tile["euclid_files"]["VIS"])
    assert vis.shape == (255, 255)
    assert tile["euclid_metadata"]["shape"] == [255, 255]
    centre = vis_wcs.pixel_to_world(127, 127)
    target = SkyCoord(ra=tile["ra_deg"], dec=tile["dec_deg"], unit="deg")
    assert centre.separation(target).arcsec < 0.08
    with fits.open(root / tile["lr_file"]) as hdul:
        assert hdul[0].data.shape == (4, 255, 255)


def test_nexus_field_viewer_exposes_registered_lr_and_sr(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    identifier = nexus_mosaics.nexus_field_id("F444W")
    root = nexus.nexus_field_root() / identifier / "tiles"
    root.mkdir(parents=True)
    fits.PrimaryHDU(np.ones((425, 425), dtype=np.float32)).writeto(root / "jwst.fits")
    fits.PrimaryHDU(np.ones((4, 255, 255), dtype=np.float32)).writeto(root / "lr.fits")
    fits.PrimaryHDU(np.ones((4, 1020, 1020), dtype=np.float32)).writeto(root / "sr.fits")
    manifest = {
        "field_id": identifier, "filter": "F444W", "count": 2,
        "tiles": [{"ra_deg": 268.4625, "dec_deg": 65.19917,
                   "euclid_file": "tiles/lr.fits", "lr_file": "tiles/lr.fits",
                   "jwst_file": "tiles/jwst.fits",
                   "inference": {"combiner_label": "STARFULL", "pixel_scale_arcsec": 0.025,
                                 "files": {"starfull": "tiles/sr.fits"}}},
                  {"ra_deg": 268.4626, "dec_deg": 65.19918,
                   "euclid_file": "tiles/lr.fits", "lr_file": "tiles/lr.fits",
                   "jwst_file": "tiles/jwst.fits"}],
    }
    (root.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    meta = viewer_data._nexus_field_meta({"field": identifier})
    lr, lr_meta = viewer_data._nexus_field_cube(0, "lr", {"field": identifier})
    sr, sr_meta = viewer_data._nexus_field_cube(0, "sr", {"field": identifier})

    assert [tier["key"] for tier in meta["tiers"]] == [
        "lr", "sr", "jwst", "jwst_blur",
    ]
    assert meta["objects"][0]["tiers"] == ["lr", "sr", "jwst", "jwst_blur"]
    assert meta["objects"][1]["tiers"] == ["lr", "sr", "jwst", "jwst_blur"]
    assert meta["transfer_groups"] == ["euclid", "jwst"]
    assert lr.shape == (255, 255, 4)
    assert lr_meta["bands"] == list(Config.LR_INPUT_BAND_NAMES)
    assert "display_scale" not in lr_meta
    assert lr_meta["transfer_group"] == "euclid"
    assert sr.shape == (1020, 1020, 4)
    assert sr_meta["pixscale"] == 0.025
    assert "display_scale" not in sr_meta
    assert sr_meta["transfer_group"] == "euclid"


def test_saved_pair_viewer_exposes_sr_pixel_blurred_jwst(monkeypatch):
    impulse = np.zeros((21, 21, 1), dtype=np.float32)
    impulse[10, 10, 0] = 1.0
    manifest = {
        "field_id": "saved-field",
        "target_name": "Test target",
        "jwst_bands": [{"filter": "F200W"}],
        "inference": {"pixel_scale_arcsec": 0.05},
    }
    monkeypatch.setattr(
        viewer_data, "_saved_jwst_euclid_pairs", lambda: [(manifest, "/unused")],
    )
    monkeypatch.setattr(
        viewer_data,
        "_jwst_colour_cube",
        lambda *_args: (impulse, {
            "label": "JWST colour", "pixscale": 0.03, "display_scale": 3000.0,
            "bands": ["JWST"], "transfer_group": "jwst",
        }),
    )

    meta = viewer_data._jwst_euclid_meta({})
    blurred, info = viewer_data._jwst_euclid_cube(0, "jwst_blur", {})

    assert [tier["key"] for tier in meta["tiers"]] == [
        "lr", "sr", "jwst", "jwst_blur",
    ]
    assert meta["objects"][0]["tiers"] == ["lr", "sr", "jwst", "jwst_blur"]
    assert blurred[10, 10, 0] < impulse[10, 10, 0]
    assert info["pixscale"] == 0.03
    assert info["display_scale"] == 3000.0
    assert 'FWHM 0.050" (1 SR px)' in info["label"]


def test_nexus_jwst_blur_uses_one_sr_pixel_fwhm(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    identifier = nexus_mosaics.nexus_field_id("F444W")
    root = nexus.nexus_field_root() / identifier / "tiles"
    root.mkdir(parents=True)
    impulse = np.zeros((21, 21), dtype=np.float32)
    impulse[10, 10] = 1.0
    fits.PrimaryHDU(impulse).writeto(root / "jwst.fits")
    manifest = {
        "field_id": identifier, "filter": "F444W", "count": 1,
        "tiles": [{
            "ra_deg": 268.4625, "dec_deg": 65.19917,
            "euclid_file": "tiles/jwst.fits", "jwst_file": "tiles/jwst.fits",
            "jwst_metadata": {"pixel_scale_arcsec": [0.06, 0.06]},
            "inference": {"pixel_scale_arcsec": 0.025},
        }],
    }
    (root.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    native, native_meta = viewer_data._nexus_field_cube(0, "jwst", {"field": identifier})
    blurred, blurred_meta = viewer_data._nexus_field_cube(
        0, "jwst_blur", {"field": identifier},
    )

    sigma_native_pixels = 0.025 / 0.06 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    expected_peak = 1.0 / (
        1.0 + 2.0 * np.exp(-0.5 / sigma_native_pixels**2)
    ) ** 2
    assert native[10, 10, 0] == 1.0
    assert blurred[10, 10, 0] == pytest.approx(expected_peak, rel=1e-5)
    assert blurred.sum() == pytest.approx(native.sum(), rel=1e-6)
    assert blurred_meta["display_scale"] == native_meta["display_scale"]
    assert 'FWHM 0.025" (1 SR px)' in blurred_meta["label"]
    assert blurred_meta["pixscale"] == 0.06


def _fake_production(member_fingerprint: str) -> model_list.ModelSpec:
    return model_list.ModelSpec(
        "production", "production", "Production · fake", ("member",), True,
        fingerprint=f"fp|{member_fingerprint}", member_fingerprints=(member_fingerprint,))


def test_nexus_starfull_inference_reuses_current_and_replaces_stale_sr(
        tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    identifier = nexus_mosaics.nexus_field_id("F200W")
    root = nexus.nexus_field_root() / identifier / "tiles"
    root.mkdir(parents=True)
    files = {}
    for band_name in Config.LR_INPUT_BAND_NAMES:
        filename = f"{band_name}.fits"
        fits.PrimaryHDU(np.ones((255, 255), dtype=np.float32)).writeto(root / filename)
        files[band_name] = f"tiles/{filename}"
    lr_header = WCS(naxis=2)
    lr_header.wcs.crpix = [128.0, 128.0]
    lr_header.wcs.crval = [268.4625, 65.19917]
    lr_header.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    lr_header.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    fits.PrimaryHDU(np.ones((4, 255, 255), dtype=np.float32),
                    header=lr_header.to_header()).writeto(root / "lr.fits")
    manifest = {
        "field_id": identifier, "filter": "F200W", "tiles": [{
            "index": 0, "source_index": 0, "euclid_file": files["VIS"],
            "euclid_files": files, "lr_file": "tiles/lr.fits",
        }],
    }
    (root.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    state = {"member": "member-one"}
    applied: list[str] = []

    class FakeRunner:
        def predict(self, lr, label):
            assert label == "member"
            return np.kron(lr, np.ones((2, 2, 1))) / 4.0

    def fake_predict(spec, members):
        applied.append(spec.member_fingerprints[0])
        return members.get(spec.reads[0]) * (2 if spec.member_fingerprints[0] == "member-one" else 3)

    monkeypatch.setattr(model_list, "resolve_spec",
                        lambda spec, *_a: _fake_production(state["member"]))
    monkeypatch.setattr(prediction, "predict", fake_predict)
    run = lambda: inference.run_starfull_nexus_field_inference(  # noqa: E731
        identifier, runner=FakeRunner())

    result = run()
    source = result["tiles"][0]["inference"]["files"]["starfull"]
    assert (root.parent / source).is_file()
    assert result["tiles"][0]["inference"]["spec_fingerprint"] == "fp|member-one"
    assert applied == ["member-one"]
    # The SR WCS is the LR WCS magnified x2 (CRPIX -> 2*CRPIX - 0.5).
    sr_wcs = WCS(fits.getheader(root.parent / source)).celestial
    assert sr_wcs.wcs.crpix[0] == pytest.approx(2 * 128.0 - 0.5)
    assert sr_wcs.pixel_scale_matrix[1, 1] == pytest.approx(0.05 / 3600.0)

    # The same checkpoint reuses the completed SR.
    assert run()["field_id"] == identifier
    assert applied == ["member-one"]

    # Another checkpoint invalidates the cached SR. The old FITS stays in place
    # until its replacement is complete, then the manifest and image move together.
    state["member"] = "member-two"
    refreshed = run()
    assert applied == ["member-one", "member-two"]
    assert refreshed["tiles"][0]["inference"]["member_fingerprints"] == ["member-two"]
    assert refreshed["tiles"][0]["inference"]["spec_fingerprint"] == "fp|member-two"
    with fits.open(root.parent / source) as hdul:
        assert np.all(np.asarray(hdul[0].data) == 3 / 4)


def test_nexus_inference_runs_a_tile_subset_and_other_specs_to_the_store(
        tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(tmp_path / "inference"))
    identifier = nexus_mosaics.nexus_field_id("F200W")
    root = nexus.nexus_field_root() / identifier / "tiles"
    root.mkdir(parents=True)
    tiles = []
    for index in range(3):
        files = {}
        for band_name in Config.LR_INPUT_BAND_NAMES:
            filename = f"{band_name}_{index}.fits"
            fits.PrimaryHDU(np.ones((8, 8), dtype=np.float32)).writeto(root / filename)
            files[band_name] = f"tiles/{filename}"
        fits.PrimaryHDU(np.full((4, 8, 8), index + 1, dtype=np.float32)).writeto(
            root / f"lr_{index}.fits")
        tiles.append({"index": index, "source_index": index, "euclid_files": files,
                      "lr_file": f"tiles/lr_{index}.fits"})
    (root.parent / "manifest.json").write_text(
        json.dumps({"field_id": identifier, "filter": "F200W", "tiles": tiles}),
        encoding="utf-8")
    spec = model_list.ModelSpec("member:member_7", "member", "Member 7·psnr", ("7·psnr",), True,
                                fingerprint="m7", member_fingerprints=("ck7",))
    monkeypatch.setattr(model_list, "resolve_spec", lambda *_a: spec)
    calls: list[float] = []

    class FakeRunner:
        def predict(self, lr, label):
            calls.append(float(lr[0, 0, 0]))
            return np.kron(lr, np.ones((2, 2, 1)))

    inference.run_starfull_nexus_field_inference(
        identifier, tiles=["f200w-0001", 2], spec="member:member_7", runner=FakeRunner())
    assert calls == [2.0, 3.0]                     # tiles 1 and 2 only
    outputs = output_store.list_outputs("nexus", "f200w-0001")
    assert outputs["member:member_7"]["fingerprint"] == "m7"
    assert output_store.list_outputs("nexus", "f200w-0000") == {}
    # current outputs are reused
    inference.run_starfull_nexus_field_inference(
        identifier, tiles=[1, 2], spec="member:member_7", runner=FakeRunner())
    assert calls == [2.0, 3.0]
    with pytest.raises(ValueError, match="unknown NEXUS tile"):
        inference.run_starfull_nexus_field_inference(
            identifier, tiles=["f200w-0099"], spec="member:member_7", runner=FakeRunner())


def test_nexus_field_status_marks_the_sr_of_another_model_stale(
        tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    identifier = nexus_mosaics.nexus_field_id("F200W")
    directory = nexus.nexus_field_root() / identifier
    root = directory / "tiles"
    root.mkdir(parents=True)
    files = {}
    for band_name in Config.LR_INPUT_BAND_NAMES:
        filename = f"{band_name}.fits"
        fits.PrimaryHDU(np.ones((255, 255), dtype=np.float32)).writeto(
            root / filename,
        )
        files[band_name] = f"tiles/{filename}"
    fits.PrimaryHDU(np.ones((850, 850), dtype=np.float32)).writeto(
        root / "jwst.fits",
    )
    fits.PrimaryHDU(np.ones((4, 255, 255), dtype=np.float32)).writeto(
        root / "lr.fits",
    )
    fits.PrimaryHDU(np.ones((4, 1020, 1020), dtype=np.float32)).writeto(
        root / "sr.fits",
    )
    manifest = {
        "field_id": identifier, "filter": "F200W", "count": 1,
        "tiles": [{
            "euclid_file": files["VIS"], "euclid_files": files,
            "lr_file": "tiles/lr.fits", "jwst_file": "tiles/jwst.fits",
            "inference": {
                "combiner_kind": "fake",
                "combiner_fingerprint": "old-fingerprint",
                "files": {"starfull": "tiles/sr.fits"},
            },
        }],
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8",
    )
    monkeypatch.setattr(nexus_tiles, "production_identity",
        lambda: {
            "combiner_kind": "fake",
            "combiner_fingerprint": "new-fingerprint",
        },
    )

    (field,) = nexus_field.nexus_fields()
    assert (field["sr_count"], field["current_sr_count"],
            field["stale_sr_count"]) == (1, 0, 1)

    manifest["tiles"][0]["inference"][
        "combiner_fingerprint"
    ] = "new-fingerprint"
    (directory / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8",
    )
    (field,) = nexus_field.nexus_fields()
    assert (field["sr_count"], field["current_sr_count"],
            field["stale_sr_count"]) == (1, 1, 0)


def test_euclid_product_path_joins_directory_and_filename():
    assert q1_cutouts.euclid_product_path({
        "file_path": "/archive/VIS",
        "file_name": "tile.fits",
    }) == "/archive/VIS/tile.fits"


def test_field_coordinates_prefer_jwst_footprint_center():
    assert locations.field_coordinates({
        "jwst_ra_deg": "58.91",
        "jwst_dec_deg": "-46.29",
        "euclid_ra_deg": "59.02",
        "euclid_dec_deg": "-46.50",
    }) == (58.91, -46.29)


def test_aligned_header_removes_invalid_extension_cards(tmp_path):
    header = fits.Header()
    header["EXTNAME"] = 1
    header["EXTVER"] = 1
    wcs = WCS(fx.wcs_header(268.4, 65.2, 0.03, (2, 2)))
    safe = fits_images.primary_image_header(header, wcs, "jwst_i2d.fits", "JWST native-grid cutout")
    assert "EXTNAME" not in safe
    assert safe["SRCFILE"] == "jwst_i2d.fits"
    fits.PrimaryHDU(data=np.zeros((2, 2), dtype=np.float32), header=safe).writeto(
        tmp_path / "aligned.fits",
    )
    assert q1_cutouts.euclid_product_path({
        "file_path": "/archive/VIS/tile.fits",
        "file_name": "tile.fits",
    }) == "/archive/VIS/tile.fits"


def test_jwst_product_selection_prefers_resampled_image():
    rows = [
        {"filename": "jw0001_rate.fits"},
        {"filename": "jw0001_i2d.fits"},
        {"filename": "jw0001_uncal.fits"},
    ]
    assert jwst_downloads._choose_jwst_product(rows) == "jw0001_i2d.fits"


def test_jwst_colour_groups_use_every_filter_in_wavelength_order():
    entries = [
        {"filter": "F356W"},
        {"filter": "F115W"},
        {"filter": "F200W"},
        {"filter": "F444W"},
        {"filter": "F150W"},
    ]
    blue, green, red = viewer_data._jwst_colour_channel_groups(entries)
    assert blue == [1, 4]
    assert green == [2, 0]
    assert red == [3]
    assert sorted(blue + green + red) == list(range(len(entries)))


def test_jwst_temperature_uses_filter_name_as_display_only_pivot():
    name, band = viewer_data._jwst_approx_color_band({"filter": "F150W2"}) or (None, None)
    assert name == "F150W2"
    assert band["pivot_um"] == 1.5
    assert band["display_only"] is True
    assert viewer_data._jwst_approx_color_band({"filter": "CLEAR"}) is None


def test_jwst_colour_and_temperature_preserve_native_band_brightness(monkeypatch):
    entries = [{"filter": "F100W"}, {"filter": "F200W"}, {"filter": "F300M"}]
    planes = [
        np.full((2, 2), 2.0, dtype=np.float32),
        np.full((2, 2), 10.0, dtype=np.float32),
        np.full((2, 2), 50.0, dtype=np.float32),
    ]
    monkeypatch.setattr(
        viewer_data,
        "_jwst_aligned_planes",
        lambda _manifest, _directory: (entries, planes, "F100W", 0.03, None),
    )

    colour, colour_meta = viewer_data._jwst_colour_cube({}, "")
    temperature, temperature_meta = viewer_data._jwst_temperature_cube({}, "")

    np.testing.assert_array_equal(colour[0, 0], [50.0, 10.0, 2.0])
    np.testing.assert_array_equal(temperature[0, 0], [2.0, 10.0, 50.0])
    assert colour_meta["display_scale"] == 60.0
    assert temperature_meta["display_scale"] == 60.0


def test_readable_fits_rejects_empty_archive_placeholder(tmp_path):
    empty = tmp_path / "empty.fits"
    empty.touch()
    valid = tmp_path / "valid.fits"
    fits.PrimaryHDU(data=np.zeros((2, 2), dtype=np.float32)).writeto(valid)
    assert not downloaded_fits.is_readable_fits(empty)
    assert downloaded_fits.is_readable_fits(valid)


def test_readable_fits_rejects_truncated_archive_download(tmp_path):
    """A dropped transfer leaves a valid header but a short data block."""
    full = tmp_path / "full.fits"
    fits.PrimaryHDU(data=np.ones((265, 265), dtype=np.float32)).writeto(full)
    truncated = tmp_path / "truncated.fits"
    truncated.write_bytes(full.read_bytes()[:24576])
    assert downloaded_fits.is_readable_fits(full)
    assert not downloaded_fits.is_readable_fits(truncated)


def test_euclid_download_recovers_valid_file_from_placeholder(tmp_path):
    extracted = tmp_path / "extracted.fits"
    fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32)).writeto(extracted)
    destination = tmp_path / "requested.fits"

    class FakeEuclid:
        @staticmethod
        def get_cutout(**kwargs):
            destination.touch()
            return [str(extracted)]

    q1_cutouts.download_euclid_cutout(
        FakeEuclid,
        file_path="archive/file",
        tile_index="T123",
        coordinate=None,
        radius=None,
        destination=destination,
    )
    assert downloaded_fits.is_readable_fits(destination)


def test_align_to_target_preserves_an_identity_grid():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [2.0, 2.0]
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.cdelt = [-0.001, 0.001]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    data = np.arange(16, dtype=np.float32).reshape(4, 4)
    aligned = registration.align_to_target(data, wcs, wcs, data.shape)
    np.testing.assert_allclose(aligned[1:-1, 1:-1], data[1:-1, 1:-1], atol=1e-4)


def test_align_to_target_corrects_a_one_pixel_wcs_offset():
    target_wcs = WCS(naxis=2)
    target_wcs.wcs.crpix = [3.0, 3.0]
    target_wcs.wcs.crval = [10.0, 20.0]
    target_wcs.wcs.cdelt = [-0.001, 0.001]
    target_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    source_wcs = target_wcs.deepcopy()
    source_wcs.wcs.crpix[0] += 1.0
    source_data = np.tile(np.arange(7, dtype=np.float32), (7, 1))

    registered = registration.align_to_target(
        source_data, source_wcs, target_wcs, (5, 5),
    )

    # The target centre maps to source x=3 (rather than its own x=2).
    assert registered[2, 2] == 3.0


def test_native_sky_cutout_keeps_source_pixel_scale():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [51.0, 51.0]
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.cdelt = [-0.00001, 0.00001]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    source_scale = proj_plane_pixel_scales(wcs)[:2]
    cutout, cutout_wcs = registration.native_sky_cutout(
        np.ones((101, 101), dtype=np.float32),
        wcs,
        SkyCoord(ra=10.0, dec=20.0, unit="deg"),
        1.0,
    )

    assert cutout.shape == (28, 28)
    np.testing.assert_allclose(proj_plane_pixel_scales(cutout_wcs)[:2], source_scale)


def test_pixel_metadata_reports_shape_scale_and_detector():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [2.0, 2.0]
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.cdelt = [-0.001, 0.001]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = fits.Header(wcs.to_header())
    header["DETECTOR"] = "NRCA3"
    header["EXPTIME"] = 12.5
    metadata = fits_images.pixel_metadata(np.ones((4, 6), dtype=np.float32), wcs, header)

    assert metadata["shape"] == [4, 6]
    np.testing.assert_allclose(metadata["pixel_scale_arcsec"], [3.6, 3.6])
    assert metadata["detector"] == "NRCA3"
    assert metadata["exposure_s"] == 12.5


def test_overlap_rows_reads_cached_csv_and_marks_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    root = jwst_overlap.overlap_root()
    root.mkdir(parents=True)
    (root / "esa_partial.csv").write_text(
        "euclid_tile_index,euclid_ra_deg,euclid_dec_deg,jwst_archive,jwst_observation_id,jwst_target_name\n"
        "T123,10,20,esa,jwobs,Target\n",
        encoding="utf-8",
    )
    rows, status = locations.overlap_rows()
    assert status["partial"] is False
    assert rows[0]["field_id"] == locations.field_id("esa", "T123", "jwobs", 30.0)
    assert rows[0]["available"] is False

    pair = pairs.pair_root() / rows[0]["field_id"]
    pair.mkdir(parents=True)
    (pair / "manifest.json").write_text(json.dumps({"field_id": rows[0]["field_id"]}), encoding="utf-8")
    assert locations.overlap_rows()[0][0]["available"] is False


def test_location_groups_collect_filters_at_one_sky_position(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    root = jwst_overlap.overlap_root()
    root.mkdir(parents=True)
    (root / "esa_partial.csv").write_text(
        "euclid_tile_index,euclid_ra_deg,euclid_dec_deg,jwst_archive,jwst_observation_id,jwst_target_name,jwst_ra_deg,jwst_dec_deg,jwst_instrument\n"
        "T123,10,20,esa,jw0001-o001_nircam_clear-f150w,Target,10.0,20.0,NIRCAM/IMAGE\n"
        "T123,10,20,esa,jw0001-o002_nircam_clear-f150w,Target,10.0,20.0,NIRCAM/IMAGE\n"
        "T123,10,20,esa,jw0001-o003_nircam_clear-f322w2,Target,10.00001,20.0,NIRCAM/IMAGE\n"
        "T124,11,21,esa,jw0002-o001_nircam_clear-f200w,Elsewhere,11.0,21.0,NIRCAM/IMAGE\n",
        encoding="utf-8",
    )

    groups, status = locations.location_groups()

    target = next(group for group in groups if group["jwst_target_name"] == "Target")
    assert status["count"] == 2
    assert status["product_count"] == 4
    assert target["jwst_row_count"] == 3
    assert target["jwst_product_count"] == 2
    assert target["jwst_filters"] == "F150W, F322W2"


def test_download_remaining_locations_skips_saved_and_keeps_going(monkeypatch):
    rows = [
        {"field_id": "saved", "available": True},
        {"field_id": "blank", "available": False, "euclid_coverage_status": "not_covered"},
        {"field_id": "good", "available": False, "jwst_target_name": "Good field"},
        {"field_id": "bad", "available": False, "jwst_target_name": "Bad field"},
    ]
    calls = []
    ticks = []

    monkeypatch.setattr(locations, "location_groups", lambda: (rows, {}))

    def fake_download(row, *, size_arcsec, progress=None):
        calls.append((row["field_id"], size_arcsec))
        if row["field_id"] == "bad":
            raise RuntimeError("archive unavailable")
        return {"field_id": row["field_id"]}

    monkeypatch.setattr(pair_download, "download_and_align_pair", fake_download)
    result = pair_download.download_remaining_locations(
        size_arcsec=30.0,
        progress=lambda current, total, label: ticks.append((current, total, label)),
    )

    assert calls == [("good", 30.0), ("bad", 30.0)]
    assert result["already_saved_count"] == 1
    assert result["known_no_coverage_count"] == 1
    assert result["downloaded_count"] == 1
    assert result["failed_count"] == 1
    assert ticks[-1][:2] == (2, 2)


def test_readable_fits_verdict_is_memoised_on_the_file_stat(tmp_path, monkeypatch):
    path = tmp_path / "mosaic.fits"
    fits.PrimaryHDU(np.ones((64, 64), np.float32)).writeto(path)
    opens = []
    real_open = fits.open
    monkeypatch.setattr(fits, "open",
                        lambda *a, **k: opens.append(a[0]) or real_open(*a, **k))
    assert downloaded_fits.is_readable_fits(path) and downloaded_fits.is_readable_fits(path)
    assert len(opens) == 1                     # the 6-s gzip check runs once
    # A rewritten (here: truncated) file has a new stamp and is re-checked.
    payload = path.read_bytes()
    path.write_bytes(payload[:2880 * 2])
    assert downloaded_fits.is_readable_fits(path) is False
    assert len(opens) == 2


def test_the_viewer_lists_the_saved_pairs_of_the_disk(tmp_path, monkeypatch):
    fx.point_store(tmp_path, monkeypatch)
    identifier = fx.make_pair()
    meta = viewer_data.get_meta("jwst-euclid", {})
    assert [item["id"] for item in meta["objects"]] == [identifier]
    cube, _ = viewer_data.get_cube("jwst-euclid", 0, "lr", {})
    np.testing.assert_array_equal(cube[..., 0], fits.getdata(pairs.pair_root() / identifier / "euclid_vis.fits"))
