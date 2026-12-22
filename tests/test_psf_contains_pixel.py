"""Whether the values of a kernel already include the detector pixel."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.rotpool import build_rotation_pool, load_band_rotpool

SCALE = EUCLID.hr_scale_arcsec


def optics(**options) -> PSF:
    """An analytic PSF of the optics."""
    return PSF.from_function(lambda x, y: (1.0 + (x * x + y * y) / 0.02) ** -2.5, SCALE, 33, **options)


def test_the_oversampling_of_a_kernel_says_it():
    measured = PSF(optics().data, SCALE, oversampling=2)
    assert measured.contains_pixel is True
    assert PSF.gaussian(0.16, SCALE).contains_pixel is False
    assert optics().contains_pixel is None


@pytest.mark.parametrize("value", [None, True, False])
def test_an_analytic_psf_can_say_it(value):
    psf = optics(contains_pixel=value)
    assert psf.contains_pixel is value
    assert PSF.from_array(psf.data, SCALE, contains_pixel=value).contains_pixel is value
    assert psf.rotated(20.0).elastic_warp(5.0, 3.0, seed=1).contains_pixel is value


@pytest.mark.parametrize("value", [None, True, False])
def test_files_keep_it(tmp_path, value):
    psf = optics(contains_pixel=value)
    assert PSF.from_fits(psf.save(str(tmp_path), "one.fits")).contains_pixel is value
    kernels = PSFSet.from_psfs([psf, psf])
    assert kernels.contains_pixel is kernels.mean().contains_pixel is value
    read = PSFSet.from_fits(kernels.save(str(tmp_path), "set.fits"))
    assert [member.contains_pixel for member in read.psfs] == [value, value]


def test_a_set_whose_members_disagree_does_not_know():
    assert PSFSet.from_psfs([optics(contains_pixel=True), optics(contains_pixel=False)]).contains_pixel is None


@pytest.mark.parametrize(("value", "loaded"), [(True, True), (False, False), (None, True)])
def test_a_pool_holds_measured_kernels_unless_it_says_otherwise(tmp_path, value, loaded):
    """The pools in use were made of measured kernels and have no card."""
    kernels = PSFSet.from_psfs([optics(contains_pixel=value)])
    build_rotation_pool({"VIS": kernels}, psf_dir=str(tmp_path), rotations=1, seed=1)
    pool = load_band_rotpool(EUCLID["VIS"], psf_dir=str(tmp_path))
    assert [member.contains_pixel for member in pool.psfs] == [loaded, loaded]


def test_a_set_can_be_marked_as_signed():
    kernels = PSFSet.from_psfs([optics()], n_stars=[7])
    signed = kernels.as_signed()
    assert signed.signed and not kernels.signed
    assert signed.n_stars == [7]
    np.testing.assert_array_equal(signed.psfs[0].data, kernels.psfs[0].data)
    assert signed.as_signed() is signed
