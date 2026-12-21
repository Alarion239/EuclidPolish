"""The WCS of an Image: cards survive read, crop, rebin, x2 scaling and write."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.image import FitsWCS, Image, Role
from euclid_polish.image.wcs import angular_separation_arcsec, angular_separation_deg, scaled_wcs_header
from euclid_polish.training import inference as training_inference
from euclid_polish_lab.catalog.catalog_object import CatalogObject, merge_new
from euclid_polish_lab.catalog.downloader import positions_match, scan_cutouts
from euclid_polish_lab.catalog.validator import FitsValidator
from euclid_polish_lab.catalog.validator import angular_separation_arcsec as validator_separation
from euclid_polish_lab.sky.observation import q1_fields

SCALE_DEG = 0.1 / 3600.0
C30, S30 = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
BASE = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
        "CRPIX1": 9.5, "CRPIX2": -3.0, "CRVAL1": 53.1, "CRVAL2": -27.8, "RADESYS": "ICRS"}
CD = {**BASE, "CD1_1": -SCALE_DEG * C30, "CD1_2": SCALE_DEG * S30,
      "CD2_1": SCALE_DEG * S30, "CD2_2": SCALE_DEG * C30}
PC = {**BASE, "PC1_1": -C30, "PC1_2": S30, "PC2_1": S30, "PC2_2": C30,
      "CDELT1": SCALE_DEG, "CDELT2": SCALE_DEG, "LONPOLE": 170.0}
SIP = {**CD, "CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP",
       "A_ORDER": 2, "B_ORDER": 2, "A_2_0": 1e-3, "B_1_1": 2e-3, "A_0_2": -1e-3}
HEADERS = [pytest.param(CD, id="cd"), pytest.param(PC, id="pc"), pytest.param(SIP, id="sip")]


def _header(cards):
    header = fits.Header()
    for key, value in cards.items():
        header[key] = value
    return header


def _image(cards, shape=(12, 10), bands=("VIS", "Y_E")):
    data = np.arange(shape[0] * shape[1] * len(bands), dtype=np.float32).reshape(*shape, len(bands))
    return Image(data=data, pixel_scale_arcsec=0.1, band_names=bands, is_clean=False,
                 role=Role.REAL, fits_wcs=FitsWCS.from_header(_header(cards)))


def _outer_corners(wcs, shape):
    """Sky position of the four outer pixel edges."""
    h, w = shape
    return wcs.all_pix2world([-0.5, w - 0.5, -0.5, w - 0.5], [-0.5, -0.5, h - 0.5, h - 0.5], 0)


@pytest.mark.parametrize("cards", HEADERS)
def test_fits_round_trip_keeps_scale_and_corners(cards, tmp_path):
    image = _image(cards)
    expected = _outer_corners(WCS(_header(cards)), image.spatial_shape)
    path = str(tmp_path / "image.fits")
    image.save_fits(path)                    # no wcs_header: writes the image's own WCS
    back = Image.from_fits(path)
    np.testing.assert_allclose(_outer_corners(back.wcs, back.spatial_shape), expected, atol=1e-9)
    assert back.fits_wcs.pixel_scale_arcsec() == pytest.approx(0.1, rel=1e-6)


@pytest.mark.parametrize("cards", HEADERS)
@pytest.mark.parametrize("through_header", [False, True])
def test_x2_scaling_keeps_the_footprint(cards, through_header, tmp_path):
    lr = _image(cards)
    expected = _outer_corners(WCS(_header(cards)), lr.spatial_shape)
    sr = Image(data=np.zeros((24, 20, 2), np.float32), pixel_scale_arcsec=0.05,
               band_names=lr.band_names, is_clean=True, role=Role.SR,
               fits_wcs=None if through_header else lr.fits_wcs.scaled(2))
    path = str(tmp_path / "sr.fits")
    sr.save_fits(path, wcs_header=scaled_wcs_header(_header(cards), 2) if through_header else None)
    back = Image.from_fits(path)
    np.testing.assert_allclose(_outer_corners(back.wcs, back.spatial_shape), expected, atol=1e-9)
    assert back.fits_wcs.pixel_scale_arcsec() == pytest.approx(0.05, rel=1e-6)


def test_scaled_header_replaces_a_crota_rotation():
    header = _header({**BASE, "CDELT1": -SCALE_DEG, "CDELT2": SCALE_DEG, "CROTA2": 30.0, "KEEP": 7})
    scaled = scaled_wcs_header(header, 2)
    assert scaled["KEEP"] == 7 and "CROTA2" not in scaled
    np.testing.assert_allclose(_outer_corners(WCS(scaled), (24, 20)),
                               _outer_corners(WCS(header), (12, 10)), atol=1e-9)


def test_scaled_header_keeps_its_old_import_path():
    assert training_inference.scaled_wcs_header is scaled_wcs_header


@pytest.mark.parametrize("side", [4, 5, 11, 16])
def test_crop_and_pad_keep_each_pixel_on_its_sky_position(side):
    image = _image(CD)
    crop = image.centre_cropped_to(side)
    x, y = np.arange(side), np.arange(side)
    sky_x, sky_y = image.wcs.world_to_pixel(crop.wcs.pixel_to_world(x, y))
    for i in range(side):
        col, row = round(float(sky_x[i])), round(float(sky_y[i]))
        assert abs(sky_x[i] - col) < 1e-4 and abs(sky_y[i] - row) < 1e-4
        inside = 0 <= row < 12 and 0 <= col < 10
        assert crop.data[i, i, 0] == (image.data[row, col, 0] if inside else 0.0)


def test_rebin_keeps_the_footprint():
    image = _image(SIP)
    binned = image.sum_rebinned(2)
    np.testing.assert_allclose(_outer_corners(binned.wcs, (6, 5)),
                               _outer_corners(image.wcs, (12, 10)), atol=1e-9)


def test_wcs_is_none_without_cards_and_settable_from_astropy():
    bare = Image(data=np.zeros((4, 4, 1), np.float32), pixel_scale_arcsec=0.1,
                 band_names=("VIS",), is_clean=True)
    assert bare.wcs is None
    assert FitsWCS().to_wcs() is None and FitsWCS().pixel_scale_arcsec() is None
    placed = bare.with_wcs(WCS(_header(PC)))
    np.testing.assert_allclose(_outer_corners(placed.wcs, (4, 4)),
                               _outer_corners(WCS(_header(PC)), (4, 4)), atol=1e-9)
    assert placed.wcs.array_shape == (4, 4)
    assert placed.with_wcs(None).wcs is None
    with pytest.raises(ValueError, match="no celestial axes"):
        FitsWCS.from_wcs(WCS(naxis=2))


def test_the_band_axis_of_a_cube_is_not_part_of_the_wcs():
    cards = FitsWCS.from_header(_header({**CD, "WCSAXES": 3, "CTYPE3": "BAND", "CRPIX3": 1.0}))
    assert cards.to_wcs().naxis == 2


def test_non_square_pixels_have_no_single_scale():
    cards = FitsWCS.from_header(_header({**BASE, "CDELT1": -SCALE_DEG, "CDELT2": 2 * SCALE_DEG}))
    with pytest.raises(ValueError, match="non-square"):
        cards.pixel_scale_arcsec()


@pytest.mark.parametrize("a, b", [
    ((359.99999, -30.0), (0.00001, -30.0)),
    ((0.0, 89.999), (180.0, 89.999)),
    ((10.0, 5.0), (12.0, 6.0)),
    ((53.1, -27.8), (53.1, -27.8)),
])
def test_angular_separation_matches_astropy(a, b):
    expected = SkyCoord(*a, unit=u.deg).separation(SkyCoord(*b, unit=u.deg)).arcsec
    assert angular_separation_arcsec(*a, *b) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_one_separation_function_everywhere():
    assert validator_separation is angular_separation_arcsec
    assert q1_fields.angular_separation_deg is angular_separation_deg


def test_stars_across_ra_zero_are_the_same_star():
    assert positions_match(359.99999, -30.0, 0.00001, -30.0, 0.5)
    existing = [CatalogObject(ra=359.99999, dec=-30.0, id=0)]
    assert merge_new(existing, [CatalogObject(ra=0.00001, dec=-30.0)], tol_arcsec=0.5)["skipped"] == 1


def test_a_missing_position_matches_nothing():
    assert np.isnan(angular_separation_deg(np.nan, 1.0, 10.0, 1.0))
    existing = [CatalogObject(ra=float("nan"), dec=float("nan"), id=0)]
    assert merge_new(existing, [CatalogObject(ra=10.0, dec=1.0)], tol_arcsec=0.5)["added"] == 1


# --------------------------------------------------------------------------- #
# TPV: polynomials that act between the PC matrix and CDELT
# --------------------------------------------------------------------------- #

_PV = {"PV1_0": 0.002, "PV1_1": 1.01, "PV1_2": 0.003, "PV1_4": 0.02, "PV1_7": -0.05,
       "PV2_0": -0.001, "PV2_1": 0.99, "PV2_2": -0.002, "PV2_4": 0.01, "PV2_10": 0.04}
_FAR = {"CRPIX1": -9000.0, "CRPIX2": 7000.0, **_PV}        # a detector far from the optical axis
_TPV = {**_FAR, "CTYPE1": "RA---TPV", "CTYPE2": "DEC--TPV"}
TPV = [
    pytest.param({**CD, **_TPV}, id="cd"),
    pytest.param({**PC, **_TPV}, id="pc"),
    pytest.param({**BASE, **_TPV, "CDELT1": -SCALE_DEG, "CDELT2": SCALE_DEG}, id="cdelt"),
    pytest.param({**BASE, **_TPV, "CDELT1": -SCALE_DEG, "CDELT2": SCALE_DEG, "CROTA2": 30.0}, id="crota"),
    pytest.param({**PC, **_FAR}, id="tan with pv"),        # as SCAMP writes it; astropy reads it as TPV
]


def _file(path, header):
    header = header.copy()
    header["BUNIT"] = "electron"
    fits.PrimaryHDU(np.zeros((12, 12), np.float32), header=header).writeto(path)
    return Image.from_fits(str(path), pixel_scale_arcsec=FitsWCS.from_header(header).pixel_scale_arcsec())


@pytest.mark.parametrize("zoom", [2, 3, 0.5])
@pytest.mark.parametrize("source", ["file", "file by astropy", "astropy WCS"])
@pytest.mark.parametrize("cards", TPV)
def test_scaling_a_tpv_wcs_keeps_the_footprint(cards, source, zoom, tmp_path):
    header = _header(cards)
    wcs = WCS(header)
    if source == "astropy WCS":
        scale = FitsWCS.from_wcs(wcs).pixel_scale_arcsec()
        image = Image(np.zeros((12, 12, 1), np.float32), scale, ("r",), is_clean=False).with_wcs(wcs)
    else:
        image = _file(tmp_path / "lr.fits", header if source == "file" else wcs.to_header())
    side = round(12 * zoom)
    expected = _outer_corners(wcs, (12, 12))
    scaled = image.fits_wcs.scaled(zoom)
    np.testing.assert_allclose(_outer_corners(scaled.to_wcs(), (side, side)), expected, rtol=0, atol=1e-9)
    back = FitsWCS.from_header(scaled.to_header()).scaled(1 / zoom)
    np.testing.assert_allclose(_outer_corners(back.to_wcs(), (12, 12)), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("zoom", [2, 3])
@pytest.mark.parametrize("by_astropy", [False, True])
@pytest.mark.parametrize("cards", TPV)
def test_scaling_a_whole_tpv_header_keeps_the_footprint(cards, by_astropy, zoom):
    header = _header(cards)
    expected = _outer_corners(WCS(header), (12, 12))
    scaled = scaled_wcs_header(WCS(header).to_header() if by_astropy else header, zoom)
    assert "WCSNOTE" not in scaled and "CROTA2" not in scaled
    np.testing.assert_allclose(_outer_corners(WCS(scaled), (12 * zoom, 12 * zoom)), expected, rtol=0, atol=1e-9)


def test_a_wcs_without_pv_cards_keeps_its_matrix():
    scaled = FitsWCS.from_header(_header(PC)).scaled(2)
    assert scaled.cdelt1 == SCALE_DEG / 2 and scaled.extra["PC1_1"] == -C30


def _fits_with_a_damaged_card(path):
    """A cutout whose header has one unreadable card that says nothing about the sky position."""
    header = WCS(naxis=2).to_header()
    header.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 20.0,
                   "CRPIX1": 4.5, "CRPIX2": 4.5, "CDELT1": -0.1 / 3600, "CDELT2": 0.1 / 3600,
                   "FOO": "12abcdefgh"})
    fits.PrimaryHDU(np.ones((8, 8), np.float32), header).writeto(path)
    data = path.read_bytes()
    assert data.count(b"FOO     = '12abcdefgh'") == 1
    path.write_bytes(data.replace(b"FOO     = '12abcdefgh'", b"FOO     =  12abcdefgh'"))
    with pytest.raises(fits.VerifyError):
        fits.getheader(path)["FOO"]


def test_a_damaged_card_outside_the_wcs_does_not_matter(tmp_path):
    path = tmp_path / "star_0000_8.fits"
    _fits_with_a_damaged_card(path)
    wcs = FitsWCS.from_header(fits.getheader(path))
    assert (wcs.crval1, wcs.crval2) == (10.0, 20.0)
    assert FitsValidator().get_center(str(path)) == pytest.approx((10.0, 20.0))
    positions, corrupted = scan_cutouts(str(tmp_path))
    assert list(positions) == [0] and corrupted == []
