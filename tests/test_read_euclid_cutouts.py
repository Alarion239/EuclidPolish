"""Archive cutouts -> one Image in electrons, with errors that name the problem."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish.image.euclid import read_euclid_cutouts
from euclid_polish.photometry import adu_per_s_to_electrons

BANDS = ("VIS", "Y_E", "J_E", "H_E")
MAGZERO = {"VIS": 24.6, "Y_E": 29.8, "J_E": 30.0, "H_E": 29.9}


def _hdul(band, *, shape=(6, 8), value=None, drop=(), **cards):
    header = fits.Header()
    header.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 4.0, "CRPIX2": 3.0,
                   "CRVAL1": 267.4, "CRVAL2": 64.9, "CD1_1": -2.777777777778e-05, "CD1_2": 0.0,
                   "CD2_1": 0.0, "CD2_2": 2.777777777778e-05, "MAGZERO": MAGZERO[band], **cards})
    for key in drop:
        del header[key]
    data = np.random.default_rng(BANDS.index(band)).normal(size=shape).astype(np.float32)
    if value is not None:
        data[0, 0] = value
    return fits.HDUList([fits.PrimaryHDU(data, header=header)])


def _files(tmp_path, bands=BANDS, **kwargs):
    paths = {}
    for band in bands:
        paths[band] = tmp_path / f"{band}.fits"
        _hdul(band, **kwargs).writeto(paths[band])
    return paths


def test_stacks_the_bands_in_electrons(tmp_path):
    files = _files(tmp_path)
    image = read_euclid_cutouts(dict(reversed(files.items())))      # any order in
    assert image.band_names == BANDS and image.shape == (6, 8, 4)
    assert image.role is Role.REAL and not image.is_clean
    assert image.pixel_scale_arcsec == 0.1
    assert image.metadata["magzero"] == MAGZERO
    assert image.fits_wcs.cd1_1 == -2.777777777778e-05
    for k, band in enumerate(BANDS):
        expected = adu_per_s_to_electrons(fits.getdata(files[band]), MAGZERO[band], Config.get_band(band))
        np.testing.assert_array_equal(image.data[..., k], expected)


def test_accepts_open_files_and_a_band_selection():
    image = read_euclid_cutouts({b: _hdul(b) for b in BANDS}, bands=("H_E", "VIS"))
    assert image.band_names == ("H_E", "VIS")


def test_nan_stays_nan():
    image = read_euclid_cutouts({"VIS": _hdul("VIS", value=np.nan)})
    assert np.isnan(image.data[0, 0, 0]) and np.isnan(image.data).sum() == 1


def test_image_in_an_extension():
    inner = _hdul("VIS")[0]
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(inner.data, inner.header)])
    assert read_euclid_cutouts({"VIS": hdul}).shape == (6, 8, 1)


@pytest.mark.parametrize("files, kwargs, message", [
    (lambda: {"VIS": _hdul("VIS", drop=["MAGZERO"])}, {}, "VIS cutout.*MAGZERO"),
    (lambda: {"VIS": _hdul("VIS", BUNIT="electron")}, {}, "already in electrons"),
    (lambda: {"vis": _hdul("VIS")}, {}, "unknown band vis; Euclid has VIS, Y_E, J_E, H_E"),
    (lambda: {"VIS": _hdul("VIS")}, {"bands": BANDS}, "no file for band Y_E, J_E, H_E"),
    (lambda: {"VIS": _hdul("VIS"), "Y_E": _hdul("Y_E", shape=(5, 8))}, {}, "shapes disagree"),
    (lambda: {"VIS": _hdul("VIS"), "Y_E": _hdul("Y_E", CRPIX1=5.0)}, {}, "Y_E and VIS disagree by 1.00 pixels"),
    (lambda: {"VIS": _hdul("VIS", drop=["CTYPE1", "CTYPE2"])}, {}, "pixel scale is unknown"),
    (lambda: {"VIS": _hdul("VIS")}, {"pixel_scale_arcsec": 0.3}, "disagrees with the WCS"),
    (lambda: {"VIS": fits.HDUList([fits.PrimaryHDU(np.zeros((2, 4, 4)))])}, {}, "no 2-D image"),
    (dict, {}, "no bands given"),
])
def test_errors_name_the_problem(files, kwargs, message):
    with pytest.raises(ValueError, match=message):
        read_euclid_cutouts(files(), **kwargs)


@pytest.mark.parametrize("content", [b"", b"<html>not found</html>"])
def test_a_file_that_is_no_fits_file_is_named(tmp_path, content):
    files = _files(tmp_path)
    files["J_E"].write_bytes(content)
    with pytest.raises(ValueError, match=r"J_E cutout .*J_E\.fits is not a FITS file"):
        read_euclid_cutouts(files)


def test_a_missing_file_stays_a_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing.fits"):
        read_euclid_cutouts({"VIS": tmp_path / "nothing.fits"})


def test_result_round_trips_through_fits(tmp_path):
    image = read_euclid_cutouts(_files(tmp_path))
    path = str(tmp_path / "stack.fits")
    image.save_fits(path)
    back = Image.from_fits(path)
    np.testing.assert_array_equal(back.data, image.data)
    assert back.role is Role.REAL and back.band_names == BANDS
    assert back.fits_wcs.cd2_2 == image.fits_wcs.cd2_2
