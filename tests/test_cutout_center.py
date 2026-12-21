"""The position of a cutout is the sky under its middle pixel, not ``CRVAL``.

The Euclid archive writes two kinds of header. One has the reference pixel in the middle of the
cutout, with the star as ``CRVAL``. The other keeps the projection of the whole mosaic tile:
``CRVAL`` is the tile center and ``CRPIX`` lies thousands of pixels outside the cutout.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.image.wcs import FitsWCS, angular_separation_arcsec
from euclid_polish_lab.catalog.cutout_integrity import rebuild_catalog_from_cutouts
from euclid_polish_lab.catalog.downloader import scan_cutouts
from euclid_polish_lab.catalog.validator import FitsValidator
from euclid_polish_lab.eval.jwst_fields import locations
from euclid_polish_lab.web.helpers import jwst_euclid

# The projection of a delivered cutout of NGC 6505: 513 pixels a side, 10 arcmin off the tile center.
SIZE = 513
TILE = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 267.3807789, "CRVAL2": 65.4983,
        "CRPIX1": 6225.0, "CRPIX2": -939.0, "CDELT1": -0.1 / 3600, "CDELT2": 0.1 / 3600}
STAR = (267.781016, 65.530995)
STAR_CENTERED = {**TILE, "CRVAL1": STAR[0], "CRVAL2": STAR[1],
                 "CRPIX1": (SIZE + 1) / 2, "CRPIX2": (SIZE + 1) / 2}
BOTH = pytest.mark.parametrize("cards", [TILE, STAR_CENTERED], ids=["tile", "star"])


def _write(path, cards: dict) -> str:
    pixels = np.random.default_rng(0).normal(size=(SIZE, SIZE)).astype(np.float32)
    hdu = fits.PrimaryHDU(pixels)
    hdu.header.update(cards)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdu.writeto(path)
    return str(path)


@BOTH
def test_both_header_kinds_are_accepted_at_the_star_only(tmp_path, cards):
    path = _write(tmp_path / "star.fits", cards)
    validator = FitsValidator()
    assert validator.validate_cutout(path, *STAR) == (True, None)
    ok, reason = validator.validate_cutout(path, STAR[0], STAR[1] + 5 / 3600)
    assert not ok
    assert reason == "Center displaced: 5.00 arcsec from expected"


def test_the_tile_center_is_not_the_cutout_position(tmp_path):
    ok, reason = FitsValidator().validate_cutout(
        _write(tmp_path / "star.fits", TILE), TILE["CRVAL1"], TILE["CRVAL2"])
    assert not ok and "608.66" in reason


@BOTH
def test_the_scan_and_the_catalog_rebuild_recover_the_star(tmp_path, cards):
    cutouts = Config.cutout_dir_for_band("VIS", root=str(tmp_path / Config.CUTOUTS_SUBDIR))
    _write(os.path.join(cutouts, f"star_0007_{SIZE}.fits"), cards)

    positions, corrupted = scan_cutouts(cutouts)
    assert corrupted == []
    ((ra, dec, size, _path),) = positions[7]
    assert size == SIZE
    assert angular_separation_arcsec(ra, dec, *STAR) < 0.01

    summary = rebuild_catalog_from_cutouts(str(tmp_path), ["VIS"])
    assert summary["recovered"] == 1 and summary["missing_radec"] == 0
    row = np.genfromtxt(tmp_path / Config.CATALOG_FILE, delimiter=",", names=True)
    assert angular_separation_arcsec(float(row["ra"]), float(row["dec"]), *STAR) < 0.01


def test_a_cutout_without_a_projection_has_no_center(tmp_path):
    path = _write(tmp_path / "star_0001_513.fits", {"CRVAL1": STAR[0], "CRVAL2": STAR[1]})
    assert FitsValidator().get_center(path) is None
    positions, corrupted = scan_cutouts(str(tmp_path))
    assert positions == {} and corrupted == [(1, SIZE, path)]


def test_the_center_of_a_wcs_agrees_with_astropy():
    header = fits.Header(TILE)
    expected = WCS(header).pixel_to_world_values((300 - 1) / 2, (200 - 1) / 2)
    assert FitsWCS.from_header(header).center((200, 300)) == pytest.approx(
        [float(value) for value in expected], abs=1e-10)
    assert FitsWCS().center((200, 300)) is None


def test_duplicate_pointings_are_grouped_across_right_ascension_zero():
    rows = [{"jwst_ra_deg": ra, "jwst_dec_deg": 10.0}
            for ra in (359.99999, 0.00001, 0.1)]
    assert [sorted(group) for group in locations._location_components(rows)] == [[0, 1], [2]]
