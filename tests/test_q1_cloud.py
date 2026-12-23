"""Star cutouts from the cloud copy of the Q1 mosaics, with a small mosaic instead of the network."""

from __future__ import annotations

import http.client
import io
import urllib.error

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish_lab.catalog import q1_cloud
from euclid_polish_lab.catalog.q1_cloud import Target, cut_stars, mosaic_url, save_cutout
from scripts import download_star_cutouts_cloud as script


@pytest.fixture
def mosaic(monkeypatch):
    """A 90 x 120 pixel mosaic behind ``_read``; returns the image, its WCS and the list of byte ranges read."""
    header = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 60.0, "CRVAL2": -48.0,
                          "CRPIX1": 45.0, "CRPIX2": 60.0, "CD1_1": -2.7777778e-5, "CD1_2": 0.0, "CD2_1": 0.0,
                          "CD2_2": 2.7777778e-5, "MAGZERO": 24.6})
    image = np.random.default_rng(0).normal(size=(120, 90)).astype(np.float32)
    raw = io.BytesIO()
    fits.PrimaryHDU(image, header).writeto(raw)
    data, reads = raw.getvalue(), []

    def read(url, first=None, last=None):
        reads.append((first, last))
        return data if first is None else data[first:(last or 0) + 1]

    monkeypatch.setattr(q1_cloud, "_read", read)
    return image, WCS(header), reads


def _target(wcs, star_id, x, y):
    ra, dec = wcs.all_pix2world(x, y, 0)
    return Target(star_id, float(ra), float(dec))


@pytest.mark.parametrize("max_rows", [4000, 12])
def test_cutouts_are_the_pixels_around_the_stars(mosaic, monkeypatch, max_rows):
    image, wcs, _ = mosaic
    monkeypatch.setattr(q1_cloud, "_MAX_ROWS", max_rows)
    places = {1: (20, 30), 2: (50, 33), 3: (70, 100), 4: (40, 38)}
    found = {s.star_id: hdu for s, hdu in cut_stars("u", [_target(wcs, n, *p) for n, p in places.items()], 11)}
    assert sorted(found) == [1, 2, 3, 4]
    for star_id, (x, y) in places.items():
        np.testing.assert_array_equal(found[star_id].data, image[y - 5:y + 6, x - 5:x + 6])
        assert found[star_id].header["MAGZERO"] == 24.6
        np.testing.assert_allclose(WCS(found[star_id].header).all_pix2world(5, 5, 0), wcs.all_pix2world(x, y, 0),
                                   rtol=0, atol=1e-9)


def test_a_star_at_the_edge_is_left_out(mosaic):
    _, wcs, _ = mosaic
    stars = [_target(wcs, 1, 3, 60), _target(wcs, 2, 45, 60)]
    assert [s.star_id for s, _ in cut_stars("u", stars, 11)] == [2]


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """The waits between the attempts, without sleeping."""
    slept: list[float] = []
    monkeypatch.setattr(q1_cloud.time, "sleep", slept.append)
    return slept


def test_a_short_answer_is_asked_again(monkeypatch):
    answers = [b"abc", b"abcde"]
    monkeypatch.setattr(q1_cloud.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(answers.pop(0)))
    assert q1_cloud._read("http://x", 0, 4) == b"abcde"


def test_an_error_that_stays_is_raised(monkeypatch):
    def fail(*args, **kwargs):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(q1_cloud.urllib.request, "urlopen", fail)
    with pytest.raises(OSError, match="down"):
        q1_cloud._read("http://x", 0, 4)


class _Dropped(io.BytesIO):
    def read(self, *args):
        raise http.client.IncompleteRead(b"ab", 3)


def test_a_dropped_body_is_asked_again_after_a_growing_wait(monkeypatch, waits):
    answers = [_Dropped(), _Dropped(), io.BytesIO(b"abcde")]
    monkeypatch.setattr(q1_cloud.urllib.request, "urlopen", lambda *a, **k: answers.pop(0))
    assert q1_cloud._read("http://x", 0, 4) == b"abcde"
    assert len(waits) == 2 and 0 < waits[0] < waits[1]


def test_a_body_that_always_drops_is_an_os_error(monkeypatch, waits):
    monkeypatch.setattr(q1_cloud.urllib.request, "urlopen", lambda *a, **k: _Dropped())
    with pytest.raises(OSError, match="IncompleteRead") as raised:
        q1_cloud._read("http://x", 0, 4)
    assert isinstance(raised.value.__cause__, http.client.IncompleteRead)
    assert len(waits) == 3


def test_a_failed_mosaic_is_counted_and_the_others_go_on(mosaic, monkeypatch, tmp_path, capsys):
    _, wcs, _ = mosaic
    inside, edge = _target(wcs, 1, 20, 30), _target(wcs, 2, 3, 60)
    tiles = {"7": [inside, edge], "8": [_target(wcs, 3, 50, 33)]}
    monkeypatch.setattr(script, "stars_by_tile", lambda csv, size: (tiles, 0))

    def url(tile, band):
        if tile == "8":
            raise ValueError("expected float32 pixels")
        return "u"

    monkeypatch.setattr(script, "mosaic_url", url)
    status = script.main(["--stars", "s.csv", "--output-dir", str(tmp_path), "--bands", "VIS,Y_E",
                          "--size", "11", "--workers", "1"])
    out = capsys.readouterr().out
    assert status == 1
    for band in ("VIS", "Y_E"):
        assert f"{band} 8: ValueError: expected float32 pixels" in out
        assert f"{band}: 1 star(s) fit into no mosaic" in out
    assert len(list(tmp_path.rglob("star_0001_11.fits"))) == 2


def test_a_missing_mosaic_is_named(monkeypatch):
    monkeypatch.setattr(q1_cloud, "_read", lambda url: b"<ListBucketResult></ListBucketResult>")
    with pytest.raises(FileNotFoundError, match="no Y_E mosaic of tile 7"):
        mosaic_url("7", "Y_E")


def test_the_script_writes_only_missing_files(mosaic, monkeypatch, tmp_path):
    image, wcs, reads = mosaic
    monkeypatch.setattr(script, "mosaic_url", lambda tile, band: "u")
    stars = [_target(wcs, 1, 20, 30), _target(wcs, 2, 50, 33)]
    assert script.download_tile("7", "VIS", stars, str(tmp_path), 11) == 2
    np.testing.assert_array_equal(fits.getdata(tmp_path / "star_0002_11.fits"), image[28:39, 45:56])
    reads.clear()
    assert script.download_tile("7", "VIS", stars, str(tmp_path), 11) == 0
    assert reads == []


def test_a_stopped_write_leaves_no_cutout(tmp_path, monkeypatch):
    hdu = fits.PrimaryHDU(np.zeros((3, 3), np.float32))
    monkeypatch.setattr(q1_cloud.os, "replace", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        save_cutout(hdu, str(tmp_path), 1, 3)
    assert not (tmp_path / "star_0001_3.fits").exists()
