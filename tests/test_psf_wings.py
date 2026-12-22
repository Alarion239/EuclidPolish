"""The load-time removal of the flat pedestal under the wings of a measured kernel."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.forward.record_sets.request import ModelSetup
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.psf_library import (
    load_all_band_psf_sets,
    load_all_band_psfs,
    load_band_psf,
    load_band_psf_set,
)
from euclid_polish.psf.rotpool import build_rotation_pool, load_band_rotpool
from euclid_polish.psf.wings import flat_level, radius_map
from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig
from euclid_polish.sky.observation.far_field import FarFieldBand, load_far_field_params
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from euclid_polish.sky.observation.psf_wings import expected_light_beyond, psf_wing_laws

SCALE = 0.2
SIDE = 257
VIS, Y_E = EUCLID.bands[:2]


def _vis_law() -> FarFieldBand:
    return load_far_field_params().bands["VIS"]


def _light_beyond(psf: PSF, radius: float) -> float:
    data = psf.data.astype(np.float64)
    return data[radius_map(data.shape, psf.pixel_scale) > radius].sum() / data.sum()


def _star(noise: float = 0.0, scale: float = 0.75, seed: int = 0) -> np.ndarray:
    """A kernel of unit sum whose wings are ``scale`` times the measured halo of VIS."""
    r = radius_map((SIDE, SIDE), SCALE)
    law = _vis_law()
    wings = scale * law.halo_at(np.maximum(r, 3.0)) * (SCALE / 0.1) ** 2 * (r >= 3.0)
    core = np.exp(-0.5 * (r / 0.4) ** 2) * (r < 3.0)
    data = core / core.sum() * (1.0 - wings.sum()) + wings
    return data + np.random.default_rng(seed).normal(0.0, noise, data.shape)


def _measured(level: float = 1e-6, **star) -> PSF:
    data = _star(**star) + level
    return PSF(data=(data / data.sum()).astype(np.float32), pixel_scale=SCALE)


def test_the_level_and_the_halo_are_told_apart():
    law = _vis_law()
    found = flat_level(_star() + 1e-6, SCALE, law, usable_arcsec=21.0)
    assert found.level == pytest.approx(1e-6, rel=0.01)
    assert found.halo_scale == pytest.approx(0.75 * (SCALE / 0.1) ** 2, rel=0.01)


def test_the_corrected_kernel_has_the_wings_of_the_star():
    """6.6% of the light of the kernel is pedestal; the star itself has 0.8% beyond 5.5 arcsec."""
    law = _vis_law()
    star, before = PSF(data=_star(), pixel_scale=SCALE), _measured()
    after = before.halo_matched(law)
    assert _light_beyond(before, 5.5) > 7 * _light_beyond(star, 5.5)
    for radius in (3.5, 5.5, 10.0):
        assert _light_beyond(after, radius) == pytest.approx(_light_beyond(star, radius), rel=0.03)
    assert after.data.sum() == pytest.approx(1.0, abs=1e-5)


def test_the_correction_keeps_the_light_that_the_flat_cut_removed():
    """The old cut set everything below the 90th percentile to zero, and with it the far halo of the star."""
    law = _vis_law()
    star = PSF(data=_star(), pixel_scale=SCALE)
    before = _measured()
    cut = before.background_cleaned(floor_percentile=90.0, taper_inner_frac=0.0, taper_outer_frac=0.0)
    assert _light_beyond(cut, 10.0) == 0.0
    assert _light_beyond(before.halo_matched(law), 10.0) == pytest.approx(_light_beyond(star, 10.0), rel=0.05)


def test_rolls_and_warps_keep_the_noise_of_a_signed_kernel():
    """Clipping the wings keeps only the positive half of their noise: the false halo comes back."""
    law = _vis_law()
    signed = _measured(noise=1e-6).halo_matched(law)
    beyond = _light_beyond(signed, 5.5)
    assert signed.signed
    assert _light_beyond(signed.rotated(33.0), 5.5) == pytest.approx(beyond, abs=2e-3)
    assert _light_beyond(signed.rotated(33.0, clip_negative=True), 5.5) > beyond + 0.01
    warped = signed.elastic_warp(5.0, 3.0, seed=1)
    assert _light_beyond(warped, 5.5) == pytest.approx(beyond, abs=2e-3)
    assert signed.rotated(33.0).signed and warped.signed


def test_a_kernel_that_is_too_small_or_has_no_halo_is_refused():
    law = _vis_law()
    with pytest.raises(ValueError, match="must reach 10 arcsec"):
        PSF(data=_star()[90:167, 90:167], pixel_scale=SCALE).halo_matched(law)
    r = radius_map((SIDE, SIDE), SCALE)
    with pytest.raises(ValueError, match="do not contain the halo"):
        PSF(data=1.0 + 0.01 * r, pixel_scale=SCALE).halo_matched(law)


@pytest.fixture
def folder(tmp_path):
    for band in EUCLID.bands:
        psfs = [_measured(level=level, noise=2e-7, seed=i) for i, level in enumerate((1e-6, 1.5e-6))]
        PSFSet.from_psfs(psfs).save(str(tmp_path), filename=band.psf_fits_filename)
    return str(tmp_path)


def test_loading_as_measured_is_unchanged(folder):
    options = {"psf_dir": folder, "target_pixel_scale": SCALE}
    old = PSFSet.from_fits(f"{folder}/{VIS.psf_fits_filename}").background_cleaned().resampled_to(SCALE)
    new = load_band_psf_set(VIS, wing_laws=psf_wing_laws("as_measured"), **options)
    assert [p.data.tobytes() for p in new.psfs] == [p.data.tobytes() for p in old.psfs]
    assert not new.signed


def test_every_loader_takes_the_correction(folder):
    options = {"psf_dir": folder, "target_pixel_scale": SCALE, "wing_laws": psf_wing_laws("halo_matched")}
    sets, singles = load_all_band_psf_sets(**options), load_all_band_psfs(**options)
    assert list(sets) == [band.name for band in EUCLID.bands]
    assert all(kernels.signed for kernels in sets.values()) and all(kernel.signed for kernel in singles.values())
    # Each kernel has its own pedestal, and both go.
    raw = PSFSet.from_fits(f"{folder}/{VIS.psf_fits_filename}")
    assert min(_light_beyond(psf, 5.5) for psf in raw.psfs) > 0.05
    assert max(_light_beyond(psf, 5.5) for psf in sets["VIS"].psfs) < 0.015
    assert _light_beyond(load_band_psf(VIS, **options), 5.5) < 0.015
    with pytest.raises(ValueError, match="no halo law for band Y_E"):
        load_band_psf(Y_E, psf_dir=folder, wing_laws={"VIS": _vis_law()})


def test_files_and_pools_remember_that_a_kernel_is_signed(folder, tmp_path):
    out = tmp_path / "pools"
    out.mkdir()
    for wings, signed in (("as_measured", False), ("halo_matched", True)):
        kernels = load_band_psf_set(VIS, psf_dir=folder, target_pixel_scale=SCALE, wing_laws=psf_wing_laws(wings))
        kernels.save(str(out), filename="set.fits")
        kernels.psfs[0].save(str(out), "one.fits")
        assert PSFSet.from_fits(str(out / "set.fits")).signed is signed
        assert PSF.from_fits(str(out / "one.fits")).signed is signed
        build_rotation_pool({"VIS": kernels}, psf_dir=str(out), rotations=2, seed=1, workers=1, wings=wings,
                            overwrite=True)
        pool = load_band_rotpool(VIS, psf_dir=str(out), target_pixel_scale=SCALE)
        assert all(psf.signed is signed for psf in pool.psfs)
        assert bool(min(psf.data.min() for psf in pool.psfs[1:3]) < 0) is signed


def test_the_choices():
    assert psf_wing_laws("as_measured") is None
    assert list(psf_wing_laws("halo_matched") or {}) == ["VIS", "Y_E", "J_E", "H_E"]
    with pytest.raises(ValueError, match="as_measured, halo_matched"):
        psf_wing_laws("flat")


def test_the_expected_light_of_a_star():
    beyond = [expected_light_beyond(band.name, 5.5, 25.575) for band in EUCLID.bands]
    np.testing.assert_allclose(beyond, [0.0126, 0.0220, 0.0254, 0.0279], atol=1e-4)
    with pytest.raises(ValueError, match="radius must be"):
        expected_light_beyond("VIS", 2.0, 25.575)


def test_a_run_loads_its_kernels_with_the_chosen_wings(folder):
    def setup(**choice) -> ModelSetup:
        return ModelSetup(scenes=SkySimulatorConfig(), observation=ObservationSimulatorConfig(), population=None,
                          psf_dir=folder, **choice)
    assert setup().psf_wings == "as_measured"
    assert not setup().psf_sets()["H_E"].signed
    assert setup(psf_wings="halo_matched").psf_sets()["H_E"].signed
    with pytest.raises(ValueError, match="psf_wings must be"):
        setup(psf_wings="flat")
