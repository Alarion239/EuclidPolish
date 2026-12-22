"""The public forward model and live training can take the matched wings, and refuse pools with others."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.forward import EuclidForwardModel
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFModel, PSFSet
from euclid_polish.psf.rotpool import build_rotation_pool
from euclid_polish.psf.wings import radius_map
from euclid_polish.sky.observation.far_field import load_far_field_params
from euclid_polish.training.forward_onthefly import member_psf_sets

SCALE = 0.2
SIDE = 257


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Kernels with the halo of real stars on a flat pedestal, in the folder of the settings."""
    r = radius_map((SIDE, SIDE), SCALE)
    core = np.exp(-0.5 * (r / 0.4) ** 2)
    for band in EUCLID.bands:
        law = load_far_field_params().bands[band.name]
        data = core / core.sum() + 3.0 * law.halo_at(np.maximum(r, 3.0)) * (r >= 3.0) + 1e-6
        kernels = PSFSet.from_psfs([PSF((data / data.sum()).astype(np.float32), SCALE, oversampling=2)])
        kernels.save(str(tmp_path), band.psf_fits_filename)
    monkeypatch.setattr(Config, "EUCLID_PSF_DIR", str(tmp_path))
    return str(tmp_path)


def wing_light(psf: PSF) -> float:
    return float(psf.data[radius_map(psf.data.shape, psf.pixel_scale) > 5.5].sum())


def test_the_public_model_takes_the_matched_wings(folder):
    plain, matched = EuclidForwardModel(), EuclidForwardModel(psf_wings="halo_matched")
    for name in EUCLID.band_names:
        before, after = (model.simulator.psf.sets[name] for model in (plain, matched))
        assert not before.signed and after.signed
        assert wing_light(after.psfs[0]) < 0.6 * wing_light(before.psfs[0])
    assert "psf_wings='halo_matched'" in repr(matched)
    assert "psf_wings" not in repr(plain)


def test_the_wings_of_a_given_psf_are_its_own():
    with pytest.raises(ValueError, match="psf_wings"):
        EuclidForwardModel(PSFModel.gaussian(), psf_wings="halo_matched")
    with pytest.raises(ValueError, match="as_measured, halo_matched"):
        EuclidForwardModel(psf_wings="flat")


def pool(folder, *, signed=False, **options):
    kernels = {band.name: PSFSet.from_psfs([PSF.gaussian(band.psf_fwhm_arcsec, EUCLID.hr_scale_arcsec, 21)])
               for band in EUCLID.bands}
    if signed:
        kernels = {name: one.as_signed() for name, one in kernels.items()}
    build_rotation_pool(kernels, psf_dir=folder, rotations=1, seed=1, overwrite=True, **options)


def test_training_refuses_a_pool_with_other_wings(folder):
    pool(folder)
    member_psf_sets(seed=1, psf_dir=folder)
    with pytest.raises(ValueError, match="wings 'as_measured'.*'halo_matched'"):
        member_psf_sets(seed=1, psf_dir=folder, psf_wings="halo_matched")
    pool(folder, wings="halo_matched", signed=True)
    member_psf_sets(seed=1, psf_dir=folder, psf_wings="halo_matched")
    with pytest.raises(ValueError, match="wings 'halo_matched'.*'as_measured'"):
        member_psf_sets(seed=1, psf_dir=folder)


def test_training_refuses_a_clipped_pool_if_it_keeps_negative_pixels(folder):
    pool(folder)
    with pytest.raises(ValueError, match="--keep-negative-pixels"):
        member_psf_sets(seed=1, psf_dir=folder, keep_negative_pixels=True)
    pool(folder, signed=True)
    sets, _ = member_psf_sets(seed=1, psf_dir=folder, keep_negative_pixels=True)
    assert all(one.signed for one in sets.values())


def test_the_unrotated_kernels_follow_both_choices(folder):
    plain, _ = member_psf_sets(seed=1, psf_dir=folder)
    kept, _ = member_psf_sets(seed=1, psf_dir=folder, keep_negative_pixels=True)
    matched, _ = member_psf_sets(seed=1, psf_dir=folder, psf_wings="halo_matched")
    assert not plain["VIS"].signed and kept["VIS"].signed and matched["VIS"].signed
    np.testing.assert_array_equal(kept["VIS"].psfs[0].data, plain["VIS"].psfs[0].data)
    assert wing_light(matched["VIS"].psfs[0]) < 0.6 * wing_light(plain["VIS"].psfs[0])
