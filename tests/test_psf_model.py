"""PSF models: one draw per scene, one kernel per band."""

from __future__ import annotations

import os

import numpy as np
import pytest

from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.psf import (
    PSF,
    CallablePSF,
    ElasticWarp,
    EnsemblePSF,
    PSFModel,
    PSFSet,
    as_psf_model,
)

BANDS = EUCLID.band_names


def _band(name: str, fwhm: float = 0.6, scale: float = 0.2) -> Band:
    return Band.simple(name, scale, psf_fwhm_arcsec=fwhm, zeropoint_ab=28.0, exposure_time_s=100.0)


TWO_BANDS = Instrument("cam", (_band("g"), _band("r", 0.8)), lr_scale_arcsec=0.2, hr_scale_arcsec=0.1)
ONE_BAND = TWO_BANDS.replace(bands=(_band("g"),))


def _spiked(seed: int, side: int = 21) -> PSF:
    """A kernel without symmetry, so rotations and warps show."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((side, side)) - side // 2
    return PSF.from_array(np.exp(-(x**2 + y**2) / 8.0) * (1.0 + 0.3 * rng.random((side, side))), 0.05)


def _euclid_sets() -> dict[str, PSFSet]:
    """VIS has fewer kernels and another stamp size than NISP, as in the measured sets."""
    sets = {"VIS": PSFSet.from_psfs([_spiked(i, 17) for i in range(2)])}
    for k, name in enumerate(BANDS[1:]):
        sets[name] = PSFSet.from_psfs([_spiked(10 * k + i) for i in range(5)], n_stars=[1, 2, 3, 4, 5])
    return sets


# ---------------------------------------------------------------------------
# EnsemblePSF
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("unrotated_prob, warp", [
    (1.0, None),
    (0.0, None),
    (0.5, ElasticWarp(prob=0.5, alpha_max=4.0, sigma=2.0)),
])
def test_ensemble_repeats_the_draws_of_the_largest_set(unrotated_prob, warp):
    """Same kernels, bit for bit, and the same number of random draws as using the sets directly."""
    sets = _euclid_sets()
    model = EnsemblePSF(sets, unrotated_prob=unrotated_prob, warp=warp)
    rng, reference = np.random.default_rng(7), np.random.default_rng(7)
    settings = {} if warp is None else {
        "warp_prob": warp.prob, "warp_alpha_max": warp.alpha_max, "warp_sigma": warp.sigma}
    for _ in range(12):
        sample = model.sample(rng)
        expected = sets["Y_E"].draw_sample(reference, use_unrotated_prob=unrotated_prob, **settings)
        assert vars(sample).items() >= vars(expected).items()
        assert rng.bit_generator.state == reference.bit_generator.state
        for name in BANDS:
            assert (model.kernel(name, sample).data.tobytes()
                    == sets[name].apply_sample(expected).data.tobytes())


def test_bands_with_the_same_stamp_share_one_displacement_field(monkeypatch):
    made = []
    original = PSF.elastic_displacement

    def counting(shape, *args, **kwargs):
        made.append(shape)
        return original(shape, *args, **kwargs)

    monkeypatch.setattr(PSF, "elastic_displacement", staticmethod(counting))
    model = EnsemblePSF(_euclid_sets(), warp=ElasticWarp(1.0, 4.0))
    sample = model.sample(np.random.default_rng(0))
    for name in BANDS:
        model.kernel(name, sample)
    assert made == [(17, 17), (21, 21)]


def test_no_sample_gives_the_mean_kernel():
    sets = _euclid_sets()
    kernel = EnsemblePSF(sets).kernel("J_E", None)
    np.testing.assert_array_equal(kernel.data, sets["J_E"].mean().data)


def test_kernels_already_on_the_grid_are_not_touched():
    """Sums off by single-precision rounding are kept: the convolution divides them out."""
    psf = _spiked(0)
    off = PSF(data=psf.data * np.float32(1 + 2e-6), pixel_scale=0.05)
    pset = PSFSet(psfs=[off], pixel_scale=0.05)
    model = EnsemblePSF(dict.fromkeys(BANDS, pset))
    assert model.sets["VIS"] is pset


def test_kernels_are_put_on_the_hr_grid():
    """Another pixel scale, an even side and a sum of 3 in one set."""
    fwhm, scale = 1.0, 0.2
    coarse = PSF.gaussian(fwhm, scale, 33)
    even = PSF(data=3.0 * coarse.data[:, 1:], pixel_scale=scale)
    sets = {"g": PSFSet([even], scale, n_stars=[4]), "r": PSFSet.from_psfs([PSF.gaussian(fwhm, 0.1)])}
    model = EnsemblePSF(sets, instrument=TWO_BANDS)
    kernel = model.kernel("g", model.sample(np.random.default_rng(0)))
    assert kernel.pixel_scale == 0.1
    assert kernel.shape == (65, 63)
    assert kernel.data.sum(dtype=np.float64) == pytest.approx(1.0, abs=1e-6)
    assert model.sets["g"].pixel_scale == 0.1
    assert model.sets["g"].n_stars == [4]


def test_an_even_kernel_on_the_right_scale_is_centered():
    offset = np.arange(32) - 15.5
    profile = np.exp(-offset**2 / 18.0)
    model = as_psf_model(PSF.from_array(np.outer(profile, profile), 0.05))
    image = np.zeros((65, 65), np.float32)
    image[32, 32] = 1.0
    kernel = model.kernel("VIS", model.sample(np.random.default_rng(0)))
    blurred = PSF(data=kernel.convolved_with(image), pixel_scale=0.05)
    assert blurred.flux_centroid() == pytest.approx((32.0, 32.0), abs=1e-3)


@pytest.mark.parametrize("data, message", [
    (np.zeros((5, 5)), "the PSF must have a positive sum"),
    (np.full((5, 5), np.nan), "the PSF has 25 non-finite pixels"),
    (np.ones(5), r"band 'VIS' must be 2-D, got shape \(5,\)"),
])
def test_unusable_kernels_are_refused(data, message):
    with pytest.raises(ValueError, match=message):
        as_psf_model(PSF(data=data, pixel_scale=0.05))


def test_settings_are_validated():
    with pytest.raises(ValueError, match=r"unrotated_prob must be in \[0, 1\], got 1.5"):
        EnsemblePSF(_euclid_sets(), unrotated_prob=1.5)
    for bad, message in [((2.0, 1.0), "prob"), ((1.0, -1.0), "alpha_max"), ((1.0, 1.0, 0.0), "sigma")]:
        with pytest.raises(ValueError, match=message):
            ElasticWarp(*bad)


def test_unknown_band_names_the_valid_ones():
    model = PSFModel.gaussian()
    for candidate in (model, CallablePSF(lambda rng: {})):
        with pytest.raises(ValueError, match="unknown band 'vis'; Euclid has VIS, Y_E, J_E, H_E"):
            candidate.kernel("vis", None)


# ---------------------------------------------------------------------------
# Gaussian
# ---------------------------------------------------------------------------

def test_gaussian_uses_the_width_of_each_band():
    model = PSFModel.gaussian(TWO_BANDS)
    assert isinstance(model, EnsemblePSF)
    sample = model.sample(np.random.default_rng(0))
    for band in TWO_BANDS.bands:
        expected = PSF.gaussian(band.psf_fwhm_arcsec, 0.1)
        assert model.kernel(band.name, sample).data.tobytes() == expected.with_unit_sum().data.tobytes()
    assert EnsemblePSF.gaussian().band_names == BANDS


# ---------------------------------------------------------------------------
# CallablePSF
# ---------------------------------------------------------------------------

def test_callable_is_called_once_per_scene_and_put_on_the_grid():
    calls = []

    def optics(rng):
        fwhm = rng.uniform(0.8, 1.2)
        calls.append(fwhm)
        return {"g": PSF.gaussian(fwhm, 0.2), "r": PSF.gaussian(2 * fwhm, 0.1)}

    model = as_psf_model(optics, TWO_BANDS)
    assert isinstance(model, CallablePSF)
    sample = model.sample(np.random.default_rng(3))
    kernels = [model.kernel(name, sample) for name in TWO_BANDS.band_names]
    assert calls == [np.random.default_rng(3).uniform(0.8, 1.2)]
    assert [k.pixel_scale for k in kernels] == [0.1, 0.1]
    assert kernels[0].fwhm_arcsec == calls[0]


def test_callable_with_wrong_output_is_refused():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"missing: \['r'\], unknown: \['R'\]"):
        as_psf_model(lambda rng: {"g": _spiked(0), "R": _spiked(0)}, TWO_BANDS).sample(rng)
    with pytest.raises(TypeError, match="must return a dict of band name to PSF, got PSF"):
        as_psf_model(lambda rng: _spiked(0), TWO_BANDS).sample(rng)
    with pytest.raises(TypeError, match="band 'g' must be a PSF, got ndarray"):
        as_psf_model(lambda rng: {"g": np.ones((3, 3))}, ONE_BAND).sample(rng)


# ---------------------------------------------------------------------------
# as_psf_model
# ---------------------------------------------------------------------------

def test_a_single_psf_is_scaled_to_unit_sum_once():
    """A float32 kernel can miss a sum of 1 by one rounding step after the division. A second division would
    change its last bits."""
    for seed in range(60):
        pixels = np.random.default_rng(seed).random((21, 21)).astype(np.float32)
        psf = PSF(data=pixels, pixel_scale=0.1)
        model = as_psf_model(psf, ONE_BAND)
        kernel = model.kernel("g", model.sample(np.random.default_rng(0)))
        assert kernel.data.tobytes() == (pixels / float(pixels.sum())).astype(np.float32).tobytes()


def test_dict_may_mix_psfs_sets_and_paths(tmp_path):
    saved = PSFSet.from_psfs([_spiked(1), _spiked(2), _spiked(3)])
    path = saved.save(str(tmp_path), "nisp.fits")
    model = as_psf_model({
        "VIS": _spiked(0), "Y_E": saved, "J_E": path, "H_E": tmp_path / "nisp.fits"})
    assert isinstance(model, EnsemblePSF)
    assert [model.sets[name].n for name in BANDS] == [1, 3, 3, 3]
    assert model.sets["Y_E"] is saved
    np.testing.assert_allclose(model.sets["H_E"].psfs[2].data, saved.psfs[2].data, rtol=1e-6)


def test_one_object_serves_every_band(tmp_path):
    psf = _spiked(0)
    path = psf.save(str(tmp_path), "psf.fits")
    for source in (psf, PSFSet.from_psfs([psf]), path, tmp_path / "psf.fits"):
        model = as_psf_model(source)
        sample = model.sample(np.random.default_rng(0))
        for name in BANDS:
            np.testing.assert_allclose(model.kernel(name, sample).data, psf.data, rtol=1e-6)


def test_missing_and_unknown_bands_are_both_listed():
    with pytest.raises(ValueError, match=(
            r"Euclid \['VIS', 'Y_E', 'J_E', 'H_E'\]; missing: \['VIS', 'H_E'\], unknown: \['vis'\]")):
        as_psf_model({"vis": _spiked(0), "Y_E": _spiked(0), "J_E": _spiked(0)})


def test_model_is_returned_unless_made_for_another_instrument():
    model = PSFModel.gaussian(TWO_BANDS)
    assert as_psf_model(model, TWO_BANDS) is model
    for other in (EUCLID, TWO_BANDS.replace(hr_scale_arcsec=0.2)):
        with pytest.raises(ValueError, match="was made for Instrument\\('cam'"):
            as_psf_model(model, other)


def test_unsupported_sources_are_refused():
    with pytest.raises(TypeError, match="the PSF must be one of: .*a PSFModel; got float"):
        as_psf_model(0.2)
    with pytest.raises(TypeError, match="band 'g' must be one of: .*; got ndarray"):
        as_psf_model({"g": np.ones((3, 3))}, ONE_BAND)
    with pytest.raises(TypeError, match="band 'g' must be a PSFSet, got PSF"):
        EnsemblePSF({"g": _spiked(0)}, instrument=ONE_BAND)  # type: ignore[dict-item]


def test_missing_file_is_an_error():
    with pytest.raises(FileNotFoundError):
        as_psf_model(os.path.join("no", "such", "psf.fits"))


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

def test_ensemble_fingerprint_follows_kernels_and_settings():
    base = EnsemblePSF(_euclid_sets()).fingerprint()
    assert len(base) == 12
    assert EnsemblePSF(_euclid_sets()).fingerprint() == base
    changed = _euclid_sets()
    changed["J_E"].psfs[4].data[3, 3] += 1e-5
    reweighted = {name: PSFSet(s.psfs, s.pixel_scale, n_stars=[1] * s.n)
                  for name, s in _euclid_sets().items()}
    others = [
        EnsemblePSF(changed),
        EnsemblePSF(reweighted),
        EnsemblePSF(_euclid_sets(), unrotated_prob=0.5),
        EnsemblePSF(_euclid_sets(), warp=ElasticWarp(1.0, 4.0)),
    ]
    assert len({base, *(model.fingerprint() for model in others)}) == 5


def test_callable_fingerprint_is_that_of_a_fixed_draw():
    def optics(scale):
        return CallablePSF(lambda rng: {"g": PSF.gaussian(scale * rng.uniform(0.8, 1.2), 0.1)}, ONE_BAND)

    assert optics(1.0).fingerprint() == optics(1.0).fingerprint()
    assert optics(1.0).fingerprint() != optics(1.1).fingerprint()


def test_a_custom_model_needs_only_two_methods():
    class Focus(PSFModel):
        instrument = ONE_BAND

        def sample(self, rng):
            return rng.uniform(0.5, 1.5)

        def kernel(self, band, sample):
            return PSF.gaussian(sample, self.instrument.hr_scale_arcsec)

    model = as_psf_model(Focus(), ONE_BAND)
    assert model.band_names == ("g",)
    assert len(model.fingerprint()) == 12


def test_bands_with_different_numbers_of_psfs_are_named_once_made(caplog):
    EnsemblePSF(_euclid_sets())
    assert "VIS 2, Y_E 5, J_E 5, H_E 5" in caplog.text
    caplog.clear()
    sets = _euclid_sets()
    EnsemblePSF({**sets, "VIS": PSFSet.from_psfs([_spiked(1)])})      # one PSF serves the whole field
    EnsemblePSF({**sets, "VIS": sets["Y_E"]})
    assert caplog.text == ""
