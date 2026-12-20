"""Euclid cutouts from the Q1 MER tile whose POLYGON contains the position
(never the nearest tile centre), the NEXUS manifest footprints, the pair LR
input and pair inference through a model spec (plan WP-B2 handoffs d/f)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astroquery.esa import jwst as esa_jwst

from euclid_polish.catalog import downloaded_fits, jwst_downloads, jwst_overlap, q1_cutouts
from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import (
    inference,
    nexus_field,
    nexus_mosaics,
    nexus_pair,
    pair_download,
    pair_input,
)
from euclid_polish.eval.real_tiles import listing, nexus, pairs
from euclid_polish.sky.observation import q1_mer_tiles
from euclid_polish.web.helpers import jwst_euclid
from tests import _real_fixtures as fx


@pytest.fixture(autouse=True)
def _fresh_products():
    q1_cutouts._MOSAIC_PRODUCTS.clear()
    yield
    q1_cutouts._MOSAIC_PRODUCTS.clear()


def _two_tiles():
    # ``far`` contains the point but its centre is far away; ``near`` has the
    # nearer centre but does not contain the point (the old failure mode).
    far = q1_mer_tiles.Q1Tile(tile="111", ra=10.0, dec=0.0, polygon=(
        (9.0, -1.0), (10.6, -1.0), (10.6, 1.0), (9.0, 1.0)))
    near = q1_mer_tiles.Q1Tile(tile="222", ra=10.8, dec=0.0, polygon=(
        (10.7, -0.2), (10.9, -0.2), (10.9, 0.2), (10.7, 0.2)))
    return (far, near)


def test_cutouts_come_from_the_containing_tile(monkeypatch, tmp_path):
    monkeypatch.setattr(q1_mer_tiles, "load_tiles", lambda *_a: _two_tiles())
    requested = []
    monkeypatch.setattr(q1_cutouts, "_mosaic_product",
                        lambda tile, instrument, filter_name: (
                            {"file_path": "/data/euclid", "file_name": f"MOSAIC-{tile}.fits",
                             "tile_index": tile}, ""))

    def fake_get_cutout(**kwargs):
        requested.append(kwargs)
        Path(kwargs["output_file"]).write_bytes(b"x" * 2880)

    monkeypatch.setattr(q1_cutouts, "_euclid_get_cutout", fake_get_cutout)
    ok, error = q1_cutouts.fetch_q1_cutout(ra=10.55, dec=0.0, band_name="VIS",
                                            output_file=str(tmp_path / "vis.fits"),
                                            cutout_size_vis_pixels=256)
    assert ok, error
    (call,) = requested
    assert call["id"] == 111 and call["file_path"] == "/data/euclid/MOSAIC-111.fits"
    assert call["instrument"] == "VIS"
    assert call["radius"].to_value("arcsec") == pytest.approx(12.8)


def test_cutouts_outside_q1_are_refused_before_any_query(monkeypatch, tmp_path):
    monkeypatch.setattr(q1_cutouts, "_mosaic_product", lambda *a: pytest.fail("queried"))
    ok, error = q1_cutouts.fetch_q1_cutout(ra=150.1, dec=2.2, band_name="H_E",
                                            output_file=str(tmp_path / "h.fits"),
                                            cutout_size_vis_pixels=264)
    assert not ok and "outside the Q1" in error


def test_mosaic_product_is_resolved_by_tile_index_and_cached(monkeypatch):
    queries = []

    def fake_query(query):
        queries.append(query)
        return Table(rows=[
            ("/p", "OTHER.fits", 102158584, "Q1_R1", "DpdMerFlagMosaic", "IMAGE"),
            ("/p", "BGSUB-MOSAIC-NIR-H.fits", 102158584, "Q1_R1", "DpdMerBksMosaic", "IMAGE"),
        ], names=("file_path", "file_name", "tile_index", "release_name", "product_type",
                  "technique")), ""

    monkeypatch.setattr(q1_cutouts, "query_mosaic_tiles", fake_query)
    product, error = q1_cutouts._mosaic_product("102158584", "NISP", "NIR_H")
    assert error == "" and product["file_name"] == "BGSUB-MOSAIC-NIR-H.fits"
    assert "tile_index = 102158584" in queries[0] and "filter_name = 'NIR_H'" in queries[0]
    assert "instrument_name = 'NISP'" in queries[0]
    again, _ = q1_cutouts._mosaic_product("102158584", "NISP", "NIR_H")
    assert again == product and len(queries) == 1
    assert q1_cutouts._mosaic_product("../1", "VIS", None)[0] is None
    monkeypatch.setattr(q1_cutouts, "query_mosaic_tiles", lambda q: (None, "TAP down"))
    product, error = q1_cutouts._mosaic_product("102158585", "VIS", None)
    assert product is None and "TAP down" in error


def test_nexus_download_records_polygons_tile_ids_and_footprint(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    header = fx.wcs_header(fx.NEXUS_RA, fx.NEXUS_DEC, 0.03, (850, 850))
    fits.PrimaryHDU(np.ones((850, 850), np.float32), header=header).writeto(tmp_path / "m.fits")
    monkeypatch.setattr(nexus_mosaics, "download_mosaic", lambda *a, **k: tmp_path / "m.fits")
    monkeypatch.setattr(q1_cutouts, "fetch_q1_cutout", fx.fake_cutout_writer())
    manifest = nexus_field.download_nexus_field(filter_name="F200W")
    (tile,) = manifest["tiles"]
    assert tile["euclid_tile_index"] == "102158584"
    assert len(tile["polygon"]) == 4
    assert q1_mer_tiles.point_in_polygon(tile["ra_deg"], tile["dec_deg"], tile["polygon"])
    assert len(manifest["footprint"]) == 4
    polygons = nexus.nexus_tile_polygons(manifest["field_id"])
    assert polygons[0] == tile["polygon"]


def _saved_pair(root: Path, identifier: str = "pair-1") -> str:
    directory = pairs.pair_root() / identifier
    directory.mkdir(parents=True)
    header = fx.wcs_header(fx.NEXUS_RA, fx.NEXUS_DEC, 0.1, (300, 300), bunit="ADU/s")
    header["MAGZERO"] = 24.6
    fits.PrimaryHDU(np.ones((300, 300), np.float32), header=header).writeto(
        directory / "euclid_vis.fits")
    fits.PrimaryHDU(np.ones((1000, 1000), np.float32),
                    header=fx.wcs_header(fx.NEXUS_RA, fx.NEXUS_DEC, 0.03, (1000, 1000),
                                         bunit="MJy/sr")).writeto(directory / "jwst_native.fits")
    for name in ("euclid_vis.png", "jwst_native.png"):
        (directory / name).write_bytes(b"png")
    (directory / "manifest.json").write_text(json.dumps({
        "field_id": identifier, "ra_deg": fx.NEXUS_RA, "dec_deg": fx.NEXUS_DEC,
        "size_arcsec": 25.6, "target_name": "test pair",
        "files": {"euclid": "euclid_vis.fits", "jwst_native": "jwst_native.fits",
                  "euclid_png": "euclid_vis.png", "jwst_png": "jwst_native.png"},
        "jwst_bands": [{"filter": "F200W", "file": "jwst_native.fits"}],
    }), encoding="utf-8")
    return identifier


def test_pair_lr_input_and_inference_through_a_spec(tmp_path, monkeypatch):
    fx.point_store(tmp_path, monkeypatch)
    fx.stub_models(tmp_path, monkeypatch)
    identifier = _saved_pair(tmp_path)
    (entry,) = listing.list_entries("pair")
    assert not entry.model_ready and entry.bands == ("VIS",)
    calls: list[str] = []
    monkeypatch.setattr(q1_cutouts, "fetch_q1_cutout", fx.fake_cutout_writer(calls))
    cube, header, manifest = pair_input.pair_lr_input(identifier)
    assert cube.shape == (256, 256, 4) and calls == list(Config.LR_INPUT_BAND_NAMES)
    assert manifest["lr_input"]["euclid_tile_index"] == "102158584"
    assert np.all(np.isfinite(cube))
    listing.invalidate()
    (entry,) = listing.list_entries("pair")
    assert entry.model_ready and entry.has_jwst
    # a second call reuses the cached input
    pair_input.pair_lr_input(identifier)
    assert len(calls) == 4
    result = inference.run_starfull_pair_inference(identifier, runner=fx.StubRunner())
    record = result["inference"]
    assert record["spec"] == "production" and record["combiner_label"] == "Production · Universal 50"
    sr_path = pairs.pair_root() / identifier / record["files"]["starfull"]
    sr_header = fits.getheader(sr_path)
    lr_wcs = WCS(header).celestial
    expected = lr_wcs.pixel_to_world_values(-0.25, -0.25)
    got = WCS(sr_header).celestial.pixel_to_world_values(0, 0)
    assert abs(float(got[0]) - float(expected[0])) < 1e-9
    assert abs(float(got[1]) - float(expected[1])) < 1e-9
    other = inference.run_starfull_pair_inference(identifier, spec="member:member_02",
                                                    runner=fx.StubRunner())
    assert "member:member_02" in other["model_inference"]
    with pytest.raises(RuntimeError, match="only be opened from saved results"):
        inference.run_starfull_pair_inference(identifier, spec="rbf",
                                                runner=fx.StubRunner())


def test_the_jwst_archive_client_is_imported_at_the_top_of_the_module():
    assert jwst_downloads.Jwst is esa_jwst.Jwst


def test_esa_jwst_download_uses_the_module_client(tmp_path, monkeypatch):
    product = tmp_path / "jw_i2d.fits"
    fits.PrimaryHDU(np.ones((4, 4), np.float32)).writeto(product)
    calls: list[tuple] = []

    class FakeJwst:
        def get_product_list(self, **kwargs):
            calls.append(("list", kwargs["observation_id"]))
            return Table({"filename": ["jw_uncal.fits", "jw_i2d.fits"]})

        def get_product(self, *, file_name):
            calls.append(("get", file_name))
            return str(product)

    monkeypatch.setattr(jwst_downloads, "Jwst", FakeJwst())
    destination = tmp_path / "out" / "jwst.fits"
    destination.parent.mkdir()
    assert jwst_downloads._download_jwst_esa("jw01", destination) == "jw_i2d.fits"
    assert calls == [("list", "jw01"), ("get", "jw_i2d.fits")]
    assert downloaded_fits.is_readable_fits(destination)


def test_mast_scope_query_shares_the_scripts_cache(tmp_path, monkeypatch):
    queries: list[dict] = []

    class FakeObservations:
        @staticmethod
        def query_criteria(**kwargs):
            queries.append(kwargs)
            return Table({"obs_id": ["jw1"], "s_ra": [53.1], "s_dec": [-27.8]})

    monkeypatch.setattr(jwst_overlap, "Observations", FakeObservations)
    scope = {"tile_ids": ["102044185"], "query_radius_deg": 0.55,
             "center_ra": 53.1, "center_dec": -27.8}
    rows = jwst_overlap.mast_rows_for_scope(scope, cache_dir=tmp_path, refresh=False)
    assert rows == [{"obs_id": "jw1", "s_ra": 53.1, "s_dec": -27.8}]
    assert queries[0]["obs_collection"] == "JWST" and queries[0]["dataproduct_type"] == "image"
    key = jwst_overlap.cache_key("['102044185']:0.550000")
    assert (tmp_path / "mast" / f"scope_{key}.json").is_file()
    assert jwst_overlap.mast_rows_for_scope(scope, cache_dir=tmp_path, refresh=False) == rows
    assert len(queries) == 1                                   # served from the cache
    jwst_overlap.mast_rows_for_scope(scope, cache_dir=tmp_path, refresh=True)
    assert len(queries) == 2


def _pair_world(tmp_path, monkeypatch, *, coverage_by_tile):
    """A pairing run whose Euclid VIS comes from the committed polygons:
    ``coverage_by_tile`` = fraction of the requested box each tile observes."""
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path / "data"))
    ra, dec = 53.16, -27.78
    tiles = [q1_mer_tiles.Q1Tile(tile=tile, ra=ra, dec=dec,
                                 polygon=tuple(q1_mer_tiles.square_polygon(ra, dec, 3600.0 - i)))
             for i, tile in enumerate(coverage_by_tile)]
    monkeypatch.setattr(q1_mer_tiles, "tiles_containing", lambda *_a, **_k: tiles)
    fetched: list[str] = []

    def fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels, tile=None, **_kw):
        assert band_name == "VIS" and tile is not None
        fetched.append(tile.tile)
        side = cutout_size_vis_pixels
        data = np.ones((side, side), np.float32)
        observed = int(round(coverage_by_tile[tile.tile] * side))
        data[:, observed:] = 0.0                              # unobserved columns
        header = fx.wcs_header(ra, dec, 0.1, (side, side))
        header["MAGZERO"] = 24.6
        fits.PrimaryHDU(data, header=header).writeto(output_file, overwrite=True)
        return True, None

    def jwst(_archive, _obs, destination):
        fits.PrimaryHDU(np.ones((1200, 1200), np.float32),
                        header=fx.wcs_header(ra, dec, 0.03, (1200, 1200), bunit="MJy/sr")
                        ).writeto(destination)
        return "jw_i2d.fits"

    def no_archive(*_a, **_k):
        raise AssertionError("the archive INTERSECTS search is only a fallback outside Q1")

    monkeypatch.setattr(q1_cutouts, "fetch_q1_cutout", fetch)
    monkeypatch.setattr(jwst_downloads, "download_jwst", jwst)
    monkeypatch.setattr(q1_cutouts, "euclid_tile", no_archive)
    monkeypatch.setattr(q1_cutouts, "euclid_tiles_covering", no_archive)
    row = {"euclid_tile_index": "999", "jwst_archive": "mast", "jwst_observation_id": "jw1",
           "jwst_ra_deg": ra, "jwst_dec_deg": dec, "jwst_filters": "F200W"}
    return row, fetched


def test_pair_vis_comes_from_the_containing_q1_tile_with_full_coverage(tmp_path, monkeypatch):
    # the deepest tile only half-covers the 30" box; the next one covers it fully
    row, fetched = _pair_world(tmp_path, monkeypatch,
                               coverage_by_tile={"1001": 0.5, "1002": 1.0})
    manifest = pair_download.download_and_align_pair(row, size_arcsec=30.0)
    assert fetched == ["1001", "1002"]
    assert manifest["euclid_vis_tile_index"] == "1002"
    assert manifest["euclid_selection"]["method"] == "q1_polygon"
    assert manifest["euclid_selection"]["coverage"] == pytest.approx(1.0)
    vis = fits.getdata(pairs.pair_root() / manifest["field_id"] / "euclid_vis.fits")
    assert vis.shape == (300, 300) and np.all(vis != 0)


def test_a_pair_keeps_the_filters_that_could_be_downloaded(tmp_path, monkeypatch):
    row, _fetched = _pair_world(tmp_path, monkeypatch, coverage_by_tile={"1001": 1.0})
    good = jwst_downloads.download_jwst

    def one_is_missing(archive, observation_id, destination):
        if observation_id == "jw-lost":
            raise RuntimeError("no product")
        return good(archive, observation_id, destination)

    monkeypatch.setattr(jwst_downloads, "download_jwst", one_is_missing)
    products = [{**row, "jwst_observation_id": "jw-lost", "jwst_filters": "F090W"},
                {**row, "jwst_observation_id": "jw2", "jwst_filters": "F150W"}]
    manifest = pair_download.download_and_align_pair({**row, "jwst_products": products}, size_arcsec=30.0)
    assert manifest["jwst_download_errors"] == ["F090W: no product"]
    assert [band["file"] for band in manifest["jwst_bands"]] == ["jwst_native.fits"]
    assert manifest["jwst_observation_id"] == "jw-lost" and manifest["jwst_product"] == "jw_i2d.fits"


def test_pair_download_refuses_a_partial_euclid_box(tmp_path, monkeypatch):
    row, fetched = _pair_world(tmp_path, monkeypatch,
                               coverage_by_tile={"1001": 0.6, "1002": 0.4})
    with pytest.raises(RuntimeError, match="fully cover"):
        pair_download.download_and_align_pair(row, size_arcsec=30.0)
    assert fetched == ["1001", "1002"]
    assert not any(pairs.pair_root().glob("mast-*"))       # nothing published


def test_nexus_pair_vis_also_needs_a_fully_covering_q1_tile(tmp_path, monkeypatch):
    row, fetched = _pair_world(tmp_path, monkeypatch,
                               coverage_by_tile={"1001": 0.3, "1002": 1.0})
    mosaic = tmp_path / "nexus.fits"
    fits.PrimaryHDU(np.ones((1200, 1200), np.float32),
                    header=fx.wcs_header(row["jwst_ra_deg"], row["jwst_dec_deg"], 0.03,
                                         (1200, 1200), bunit="MJy/sr")).writeto(mosaic)
    monkeypatch.setattr(nexus_mosaics, "download_mosaic", lambda *_a, **_k: mosaic)
    manifest = nexus_pair.download_nexus_pair(ra=row["jwst_ra_deg"], dec=row["jwst_dec_deg"],
                                               filter_name="F200W", size_arcsec=20.0)
    assert fetched == ["1001", "1002"]
    assert manifest["euclid_selection"]["tile"] == "1002"
    assert manifest["euclid_vis_tile_index"] == "1002"


def test_cutouts_fall_back_to_irsa_when_the_esa_archive_is_down(monkeypatch, tmp_path):
    """IRSA serves the same Q1 MER mosaics (bit-identical cutouts, same
    MAGZERO + WCS), so an ESA outage must not stop tile caching."""
    monkeypatch.setattr(q1_mer_tiles, "load_tiles", lambda *_a: _two_tiles())
    monkeypatch.setattr(q1_cutouts, "_mosaic_product",
                        lambda *a: (None, "mosaic lookup failed: TAP down"))
    monkeypatch.setattr(q1_cutouts, "_irsa_mosaic_url",
                        lambda tile, band: (f"https://irsa/MER/{tile}/{band}.fits", ""))
    calls = []

    def fake_download(url, output_file):
        calls.append(url)
        Path(output_file).write_bytes(b"x" * 2880)

    monkeypatch.setattr(q1_cutouts, "_irsa_download", fake_download)
    ok, error = q1_cutouts.fetch_q1_cutout(ra=10.55, dec=0.0, band_name="J_E",
                                            output_file=str(tmp_path / "j.fits"),
                                            cutout_size_vis_pixels=264)
    assert ok, error
    (url,) = calls
    assert url.startswith("https://irsa/MER/111/J_E.fits?")
    assert "center=10.55" in url and "size=26.4arcsec" in url


def test_irsa_failure_reports_both_archives(monkeypatch, tmp_path):
    monkeypatch.setattr(q1_mer_tiles, "load_tiles", lambda *_a: _two_tiles())
    monkeypatch.setattr(q1_cutouts, "_mosaic_product", lambda *a: (None, "ESA down"))
    monkeypatch.setattr(q1_cutouts, "_irsa_mosaic_url", lambda tile, band: (None, "IRSA down"))
    ok, error = q1_cutouts.fetch_q1_cutout(ra=10.55, dec=0.0, band_name="VIS",
                                            output_file=str(tmp_path / "v.fits"),
                                            cutout_size_vis_pixels=264)
    assert not ok and "ESA down" in error and "IRSA down" in error


def test_an_irsa_only_source_list_never_asks_esa(monkeypatch, tmp_path):
    """A batch job skips the ESA archive while it is down (each failed
    attempt costs ~10 s before the fallback)."""
    monkeypatch.setattr(q1_mer_tiles, "load_tiles", lambda *_a: _two_tiles())
    monkeypatch.setattr(q1_cutouts, "Q1_CUTOUT_SOURCES", ("irsa",))
    monkeypatch.setattr(q1_cutouts, "_mosaic_product", lambda *a: pytest.fail("asked ESA"))
    monkeypatch.setattr(q1_cutouts, "_irsa_mosaic_url", lambda tile, band: (None, "IRSA down"))
    ok, error = q1_cutouts.fetch_q1_cutout(ra=10.55, dec=0.0, band_name="VIS",
                                            output_file=str(tmp_path / "v.fits"),
                                            cutout_size_vis_pixels=264)
    assert not ok and error == "IRSA: IRSA down"


def test_irsa_mosaic_url_picks_the_background_subtracted_mosaic(monkeypatch):
    q1_cutouts._IRSA_URLS.clear()
    seen = []
    links = (
        "<TD>https://irsa.ipac.caltech.edu/ibe/cutout</TD>"
        "<TD>https://irsa.ipac.caltech.edu/ibe/data/euclid/q1/MER/102021501/NISP/"
        "EUC_MER_MOSAIC-NIR-H-RMS_TILE102021501-1_00.00.fits</TD>"
        "<TD>https://irsa.ipac.caltech.edu/ibe/data/euclid/q1/MER/102021501/NISP/"
        "EUC_MER_BGSUB-MOSAIC-NIR-H_TILE102021501-2_00.00.fits</TD>")

    def fake_text(url, params=None):
        seen.append((url, params))
        if params is not None:
            return ("obs_id,energy_bandpassname,access_url\n102021501_NISP,H,"
                    "https://irsa.ipac.caltech.edu/datalink/links?ID=x\n")
        return links

    monkeypatch.setattr(q1_cutouts, "_irsa_text", fake_text)
    url, error = q1_cutouts._irsa_mosaic_url("102021501", "H_E")
    assert error == "" and url.endswith("EUC_MER_BGSUB-MOSAIC-NIR-H_TILE102021501-2_00.00.fits")
    query = seen[0][1]["QUERY"]
    assert "obs_id = '102021501_NISP'" in query and "energy_bandpassname = 'H'" in query
    assert q1_cutouts._irsa_mosaic_url("102021501", "H_E")[0] == url and len(seen) == 2
    assert q1_cutouts._irsa_mosaic_url("1; DROP", "VIS")[0] is None
    q1_cutouts._IRSA_URLS.clear()


def test_irsa_download_decompresses_gzip_cutouts(monkeypatch, tmp_path):
    import gzip
    import io

    plain = b"SIMPLE  =                    T" + b" " * 2850

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    for body in (plain, gzip.compress(plain)):
        monkeypatch.setattr(q1_cutouts, "urlopen", lambda url, timeout=None, b=body: Response(b))
        out = tmp_path / "cut.fits"
        q1_cutouts._irsa_download("https://irsa/x.fits?center=1,2", str(out))
        assert out.read_bytes() == plain


def test_irsa_mosaic_url_moves_cloud_links_to_the_cutout_host(monkeypatch):
    """IRSA's datalink now lists its cloud copy, which rejects cutout queries (HTTP 400);
    the same path on the IBE host serves cutouts."""
    q1_cutouts._IRSA_URLS.clear()
    cloud = ("https://irsacloud.ipac.caltech.edu/ibe/data/euclid/q1/MER/102042919/VIS/"
             "EUC_MER_BGSUB-MOSAIC-VIS_TILE102042919-E2094C_00.00.fits")

    def fake_text(url, params=None):
        if params is not None:
            return ("obs_id,energy_bandpassname,access_url\n102042919_VIS,VIS,"
                    "https://irsa.ipac.caltech.edu/datalink/links?ID=y\n")
        return f"<TD>{cloud}</TD>"

    monkeypatch.setattr(q1_cutouts, "_irsa_text", fake_text)
    url, error = q1_cutouts._irsa_mosaic_url("102042919", "VIS")
    assert error == ""
    assert url == cloud.replace("https://irsacloud.ipac.caltech.edu/", "https://irsa.ipac.caltech.edu/")
    q1_cutouts._IRSA_URLS.clear()
