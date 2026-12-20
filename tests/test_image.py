"""Tests for the clean Image data atom (euclid_polish.image.core)."""
import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.nddata import CCDData
from astropy.wcs import WCS

from euclid_polish.image import FitsWCS, Image, Role
from euclid_polish.image.tfio import deserialize_image, serialize_image
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp


def _img(side=4, c=4, scale=0.10, role=Role.LR, clean=False):
    data = np.arange(side * side * c, dtype=np.float32).reshape(side, side, c)
    bands = ("VIS", "Y_E", "J_E", "H_E")[:c]
    return Image(data=data, pixel_scale_arcsec=scale,
                 band_names=bands, is_clean=clean, role=role)


def test_role_defaults_to_unknown():
    im = Image(data=np.zeros((4, 4, 1), np.float32), pixel_scale_arcsec=0.05,
               band_names=("VIS",), is_clean=True)
    assert im.role is Role.UNKNOWN


def test_a_mistyped_role_is_refused():
    with pytest.raises(ValueError, match="role must be one of clean, hr, lr, sr, real, unknown; got 'low-res'"):
        Image(np.zeros((4, 4, 1), np.float32), 0.1, ("VIS",), False, role="low-res")  # type: ignore[arg-type]
    assert Image(np.zeros((4, 4, 1), np.float32), 0.1, ("VIS",), False,
                 role="lr").role is Role.LR  # type: ignore[arg-type]


def test_a_role_that_only_a_newer_file_knows_reads_as_unknown(tmp_path):
    path = str(tmp_path / "image.fits")
    _img().save_fits(path)
    fits.setval(path, "IMGROLE", value="stacked")
    assert Image.from_fits(path).role is Role.UNKNOWN


def test_dropped_physics_methods_are_gone():
    im = _img()
    for gone in (
        "bands",
        "unit",
        "grid",
        "band_index",
        "plane",
        "peak",
        "mean",
        "total_flux",
        "to_tfrecord",
        "from_tfrecord",
        "convolved_with",
        "convolved_per_band",
        "with_band_noise",
    ):
        assert not hasattr(im, gone), f"{gone} should have moved to an operator"


def test_role_roundtrips_through_tfrecord():
    im = _img(role=Role.LR)
    back = deserialize_image(serialize_image(im, index=3))
    assert back.role is Role.LR
    assert back.index == 3
    np.testing.assert_array_equal(back.data, im.data)


def test_legacy_record_without_role_parses_unknown():
    im = Image(data=np.zeros((4, 4, 4), np.float32), pixel_scale_arcsec=0.10,
               band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=False)
    back = deserialize_image(serialize_image(im, index=0))
    assert back.role is Role.UNKNOWN


def test_stamp_rides_in_tfrecord():
    sid = ProvId("abcd1234")
    im = _img().with_stamp(Stamp(id=sid, schema_version=3))
    back = deserialize_image(serialize_image(im))
    assert back.stamp is not None and back.stamp.id == sid


def test_psnr_against_identical_is_inf():
    im = _img()
    assert im.psnr_against(im) == float("inf")


def test_psnr_against_different_is_finite():
    a = _img()
    b = Image(data=a.data + 5.0, pixel_scale_arcsec=a.pixel_scale_arcsec,
              band_names=a.band_names, is_clean=a.is_clean)
    assert np.isfinite(a.psnr_against(b))


def test_save_and_load_fits_roundtrip(tmp_path):
    sid = ProvId("beef0001")
    im = _img(role=Role.SR, scale=0.05).with_stamp(Stamp(id=sid, schema_version=3))
    p = str(tmp_path / "x.fits")
    im.save_fits(p)
    back = Image.from_fits(p)
    np.testing.assert_allclose(back.data, im.data, rtol=1e-6)
    assert back.band_names == im.band_names
    assert abs(back.pixel_scale_arcsec - 0.05) < 1e-9
    assert back.role is Role.SR
    assert back.stamp is not None and back.stamp.id == sid


def test_to_raw_bytes_is_little_endian_f4_c_order():
    im = _img(side=3, c=4)
    raw = im.to_raw_bytes()
    assert isinstance(raw, (bytes, bytearray))
    arr = np.frombuffer(raw, dtype="<f4").reshape(im.shape)
    np.testing.assert_array_equal(arr, im.data.astype("<f4"))


def test_from_raw_bytes_roundtrips():
    im = _img(side=3, c=4, scale=0.05, role=Role.HR)
    back = Image.from_raw_bytes(im.to_raw_bytes(), shape=im.shape,
                                band_names=im.band_names,
                                pixel_scale_arcsec=im.pixel_scale_arcsec,
                                role=Role.HR)
    np.testing.assert_array_equal(back.data, im.data)
    assert back.band_names == im.band_names
    assert back.role is Role.HR


def test_wire_meta_is_framework_free_descriptor():
    im = _img(side=5, c=4, scale=0.10)
    m = im.wire_meta()
    assert m["shape"] == (5, 5, 4)
    assert m["band_names"] == list(im.band_names)
    assert abs(m["pixel_scale_arcsec"] - 0.10) < 1e-9


def test_crop_and_rebin_preserved():
    im = _img(side=8, c=1, scale=0.05, role=Role.HR, clean=True)
    assert im.centre_cropped_to(4).shape == (4, 4, 1)
    assert im.sum_rebinned(2).pixel_scale_arcsec == pytest.approx(0.10)


def test_repr_is_short_and_shows_no_pixels():
    im = _img(side=64, scale=0.10, role=Role.LR)
    assert repr(im) == "Image(64x64, bands=VIS,Y_E,J_E,H_E, 0.1 arcsec/px, role=lr)"


def test_equality_is_identity():
    a, b = _img(), _img(side=8)
    assert a == a and a != b and len({a, b}) == 2


def test_reordered_selects_bands_by_name():
    im = _img()
    flipped = im.reordered(("H_E", "VIS"))
    assert flipped.band_names == ("H_E", "VIS")
    np.testing.assert_array_equal(flipped.data[..., 0], im.data[..., 3])
    np.testing.assert_array_equal(flipped.data[..., 1], im.data[..., 0])
    with pytest.raises(ValueError, match="no band F814W; it has VIS, Y_E, J_E, H_E"):
        im.reordered(("VIS", "F814W"))


# --------------------------------------------------------------------------- #
# CCDData
# --------------------------------------------------------------------------- #

def _wcs(scale_arcsec=0.1):
    header = fits.Header()
    header.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 2.0, "CRPIX2": 2.0,
                   "CRVAL1": 10.0, "CRVAL2": 5.0, "CDELT1": -scale_arcsec / 3600,
                   "CDELT2": scale_arcsec / 3600})
    return WCS(header)


def test_ccddata_round_trip_keeps_pixels_unit_scale_and_wcs():
    plane = np.arange(16, dtype=np.float32).reshape(4, 4)
    mask = plane == 3
    im = Image.from_ccddata({"VIS": CCDData(plane, unit="electron", wcs=_wcs(), mask=mask),
                             "Y_E": CCDData(plane / 1000, unit=1000 * u.electron, wcs=_wcs())},
                            role=Role.REAL)
    assert im.band_names == ("VIS", "Y_E") and im.role is Role.REAL
    assert im.pixel_scale_arcsec == pytest.approx(0.1)
    np.testing.assert_allclose(im.data[..., 1], plane, rtol=1e-6)
    assert np.isnan(im.data[0, 3, 0]) and np.isnan(im.data).sum() == 1
    ccd = im.to_ccddata("Y_E")
    assert ccd.unit == u.electron
    np.testing.assert_allclose(ccd.wcs.pixel_to_world_values(0, 0), _wcs().pixel_to_world_values(0, 0))
    ccd.data[:] = 0                                    # a copy, not a view
    assert im.data[..., 1].max() == pytest.approx(15)
    with pytest.raises(ValueError, match="no band J_E"):
        im.to_ccddata("J_E")


def test_ccddata_needs_electrons_and_a_scale():
    plane = np.ones((4, 4), np.float32)
    with pytest.raises(ValueError, match="band VIS.*adu / s.*read_euclid_cutouts"):
        Image.from_ccddata({"VIS": CCDData(plane, unit=u.adu / u.s, wcs=_wcs())})
    bare = {"VIS": CCDData(plane, unit="electron")}
    with pytest.raises(ValueError, match="pixel scale is unknown"):
        Image.from_ccddata(bare)
    assert Image.from_ccddata(bare, pixel_scale_arcsec=0.2).pixel_scale_arcsec == 0.2


# --------------------------------------------------------------------------- #
# FITS files written by other programs
# --------------------------------------------------------------------------- #

def _foreign(path, shape=(4, 4), **cards):
    header = fits.Header()
    header.update(cards)
    fits.PrimaryHDU(np.ones(shape, np.float32), header=header).writeto(path)
    return str(path)


def test_raw_archive_cutout_is_refused_not_mislabeled(tmp_path):
    path = _foreign(tmp_path / "raw.fits", MAGZERO=24.6, **dict(_wcs().to_header()))
    with pytest.raises(ValueError, match="no BUNIT.*read_euclid_cutouts"):
        Image.from_fits(path)
    with pytest.raises(ValueError, match="'adu / s' is not electrons"):
        Image.from_fits(path, unit="adu / s")


def test_foreign_file_takes_its_scale_from_the_wcs(tmp_path):
    path = _foreign(tmp_path / "x.fits", shape=(2, 4, 4), BUNIT="electron", PIXSCALE=9.0,
                    **dict(_wcs(0.03).to_header()))
    im = Image.from_fits(path)
    assert im.pixel_scale_arcsec == pytest.approx(0.03)
    assert im.band_names == ("b0", "b1") and im.role is Role.UNKNOWN and not im.is_clean


def test_foreign_file_without_a_scale_needs_the_argument(tmp_path):
    path = _foreign(tmp_path / "x.fits", BUNIT="electrons")
    with pytest.raises(ValueError, match="pixel scale is unknown"):
        Image.from_fits(path)
    im = Image.from_fits(path, pixel_scale_arcsec=0.2, band_names="VIS")
    assert im.pixel_scale_arcsec == 0.2 and im.band_names == ("VIS",)
    card = _foreign(tmp_path / "y.fits", BUNIT="electron", PIXSCALE=0.4)
    assert Image.from_fits(card).pixel_scale_arcsec == 0.4


def test_explicit_unit_is_converted(tmp_path):
    path = _foreign(tmp_path / "x.fits", PIXSCALE=0.1)
    assert Image.from_fits(path, unit=1000 * u.electron).data.max() == 1000.0


def test_file_with_a_role_but_no_scale_card_reads_as_before(tmp_path):
    im = Image.from_fits(_foreign(tmp_path / "x.fits", IMGROLE="hr"))
    assert im.role is Role.HR and im.is_clean
    assert im.pixel_scale_arcsec == 0.05 and im.band_names == ("VIS",)


@pytest.mark.parametrize("dtype, value", [(np.uint8, 200), (np.int16, 30000)])
def test_integer_pixels_do_not_overflow_when_rebinned(dtype, value):
    im = Image(np.full((4, 4), value, dtype), 0.1, ("VIS",), is_clean=False)
    assert im.data.dtype == np.float32
    assert (im.sum_rebinned(2).data == 4 * value).all()


# --------------------------------------------------------------------------- #
# Pixel scale against WCS, and band names
# --------------------------------------------------------------------------- #

def test_an_explicit_scale_must_agree_with_the_wcs(tmp_path):
    path = _foreign(tmp_path / "x.fits", BUNIT="electron", **dict(_wcs(0.1).to_header()))
    assert Image.from_fits(path, pixel_scale_arcsec=0.1005).pixel_scale_arcsec == 0.1005
    with pytest.raises(ValueError, match="pixel_scale_arcsec=0.5 disagrees with the WCS, which gives 0.1"):
        Image.from_fits(path, pixel_scale_arcsec=0.5)
    with pytest.raises(ValueError, match="disagrees"):
        Image.from_planes({"VIS": np.ones((4, 4))}, {"VIS": _wcs(0.1)}, pixel_scale_arcsec=0.5)
    with pytest.raises(ValueError, match="pixel_scale_arcsec=0.1 disagrees with the WCS, which gives 0.3"):
        _img().with_wcs(_wcs(0.3))


def test_a_wcs_without_one_scale_does_not_stop_an_explicit_one(tmp_path):
    cards = dict(_wcs(0.1).to_header())
    cards["CDELT2"] *= 2
    path = _foreign(tmp_path / "x.fits", BUNIT="electron", **cards)
    with pytest.raises(ValueError, match="non-square"):
        Image.from_fits(path)
    assert Image.from_fits(path, pixel_scale_arcsec=0.14).pixel_scale_arcsec == 0.14


def test_own_files_keep_an_explicit_scale(tmp_path):
    path = str(tmp_path / "own.fits")
    _img().with_wcs(_wcs(0.1)).save_fits(path)
    assert Image.from_fits(path, pixel_scale_arcsec=0.2).pixel_scale_arcsec == 0.2


def test_planes_take_an_astropy_wcs():
    plane = np.ones((4, 4), np.float32)
    im = Image.from_planes({"VIS": plane, "Y_E": plane}, {"VIS": _wcs(), "Y_E": FitsWCS.from_wcs(_wcs())})
    assert im.pixel_scale_arcsec == pytest.approx(0.1)
    np.testing.assert_allclose(im.wcs.pixel_to_world_values(0, 3), _wcs().pixel_to_world_values(0, 3))
    assert im.with_wcs(im.fits_wcs).fits_wcs is im.fits_wcs
    for place in (lambda wcs: Image.from_planes({"VIS": plane}, {"VIS": wcs}), im.with_wcs):
        with pytest.raises(TypeError, match=r"astropy\.wcs\.WCS or a FitsWCS, got dict"):
            place({"CRPIX1": 1.0})


def test_band_names_survive_a_file(tmp_path):
    plane = np.ones((4, 4), np.float32)
    with pytest.raises(ValueError, match="must not contain a comma, got .'F115W,A'"):
        Image(plane, 0.1, ("F115W,A",), is_clean=False)
    greek = Image(plane, 0.1, ("H\u03b1",), is_clean=False)              # fine in memory
    with pytest.raises(ValueError, match="printable ASCII only; rename band 'H\u03b1'"):
        greek.save_fits(str(tmp_path / "x.fits"))
    assert not list(tmp_path.iterdir())
