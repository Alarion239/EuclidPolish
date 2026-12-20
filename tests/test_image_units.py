"""Pixels in electrons: what electron_array accepts, converts and refuses."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from astropy.nddata import CCDData
from astropy.utils.masked import Masked

from euclid_polish.forward.base import check_scene
from euclid_polish.image import Image
from euclid_polish.image.units import electron_array
from euclid_polish.instrument import EUCLID

PLANE = np.arange(6, dtype=np.float32).reshape(2, 3)
MASK = PLANE == 4
RATE = u.electron / u.s


@pytest.mark.parametrize("dtype", [np.float32, np.float64, ">f4"])
def test_a_float_array_comes_back_as_the_same_object(dtype):
    values = PLANE.astype(dtype)
    assert electron_array(values) is values
    cube = values[..., np.newaxis]
    assert Image(cube, 0.1, ("r",), is_clean=True).data is cube


@pytest.mark.parametrize("values", [
    PLANE.astype(np.int16), PLANE.tolist(), PLANE * u.electron, (PLANE / 1000) * (1000 * u.electron),
    CCDData(PLANE, unit="electron"), np.ma.masked_array(PLANE), PLANE.astype(np.uint8) * u.electron,
], ids=["int", "list", "quantity", "kilo", "ccddata", "unmasked", "integer quantity"])
def test_everything_else_becomes_plain_float32(values):
    pixels = electron_array(values)
    assert type(pixels) is np.ndarray and pixels.dtype == np.float32
    np.testing.assert_allclose(pixels, PLANE, rtol=1e-6)


@pytest.mark.parametrize("values", [
    np.ma.masked_array(PLANE, MASK), np.ma.masked_array(PLANE.astype(int), MASK),
    CCDData(PLANE, unit="electron", mask=MASK), Masked(PLANE * u.electron, MASK),
], ids=["masked", "masked int", "ccddata", "masked quantity"])
def test_masked_pixels_become_nan_and_the_input_stays(values):
    pixels = electron_array(values)
    np.testing.assert_array_equal(pixels, np.where(MASK, np.nan, PLANE))
    assert PLANE[1, 1] == 4


@pytest.mark.parametrize("values", [PLANE * u.adu, PLANE * RATE, CCDData(PLANE, unit="adu")])
def test_another_unit_is_refused_by_name(values):
    with pytest.raises(u.UnitConversionError, match="my pixels: the pixel unit .* is not electrons"):
        electron_array(values, what="my pixels")


@pytest.mark.parametrize("values", [PLANE * u.adu, PLANE * RATE, CCDData(PLANE, unit="adu")])
def test_images_refuse_another_unit(values):
    with pytest.raises(u.UnitConversionError, match="Image.data"):
        Image(values, 0.1, ("r",), is_clean=False)
    with pytest.raises(u.UnitConversionError, match="band r"):
        Image.from_planes({"r": values}, pixel_scale_arcsec=0.1)


def test_images_keep_masks_as_nan():
    masked = np.ma.masked_array(PLANE, MASK)
    for image in (Image(masked, 0.1, ("r",), is_clean=False),
                  Image.from_planes({"r": masked}, pixel_scale_arcsec=0.1)):
        np.testing.assert_array_equal(image.data[..., 0], np.where(MASK, np.nan, PLANE))


def test_a_star_plane_has_units_and_masks_too():
    scene = Image(np.zeros((4, 4, 4), np.float32), 0.05, EUCLID.band_names, is_clean=True)
    with pytest.raises(u.UnitConversionError, match="stars"):
        check_scene(scene, scene.data * RATE, EUCLID)
    with pytest.raises(ValueError, match="stars has 1 pixels that are not finite"):
        check_scene(scene, np.ma.masked_array(scene.data, np.arange(64).reshape(4, 4, 4) == 5), EUCLID)
