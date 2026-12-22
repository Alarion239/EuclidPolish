"""Warps that leave the sources in place, and kernels that keep their negative pixels."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.forward.euclid import EuclidForwardModel
from euclid_polish.image import Image
from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.records import ConfigSnapshot
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.model import ElasticWarp, EnsemblePSF, PSFModel
from euclid_polish.sky.observation.bright_star_light import tapered_at
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator
from euclid_polish.sky.observation.steady_psf import SteadyEnsemblePSF, core_centroid

SCALE = EUCLID.hr_scale_arcsec
MAS = 1e3 * SCALE
WARP = ElasticWarp(prob=1.0, alpha_max=20.0)


def kernels(*, side=101, noise=0.0):
    """Gaussian kernels of the nominal widths, with wing noise of both signs."""
    rng = np.random.default_rng(1)
    sets = {}
    for band in EUCLID.bands:
        data = PSF.gaussian(band.psf_fwhm_arcsec, SCALE, size=side).data.astype(np.float64)
        data += noise * rng.standard_normal(data.shape)
        sets[band.name] = PSFSet.from_psfs([PSF((data / data.sum()).astype(np.float32), SCALE)])
    return sets


def shifts(model, band, *, seeds=40):
    """Shift of the core of ``band`` by the warp in mas, one ``(y, x)`` per seed."""
    still = np.array(core_centroid(model.sets[band].psfs[0].data))
    return MAS * np.array([
        np.array(core_centroid(model.kernel(band, model.sample(np.random.default_rng(seed))).data)) - still
        for seed in range(seeds)])


def test_a_centered_warp_leaves_the_vis_core_in_place():
    free = shifts(EnsemblePSF(kernels(), warp=WARP), "VIS")
    core = shifts(SteadyEnsemblePSF(kernels(), warp=WARP, center="core"), "VIS")
    assert np.sqrt((free ** 2).mean()) > 5.0
    assert np.abs(core).max() < 0.1


def test_all_bands_move_together():
    free = EnsemblePSF(kernels(), warp=WARP)
    core = SteadyEnsemblePSF(kernels(), warp=WARP, center="core")
    sample, same = (model.sample(np.random.default_rng(3)) for model in (free, core))
    core.kernel("H_E", same)                                    # the first band asked for need not be VIS
    for name in EUCLID.band_names:
        free.kernel(name, sample)
    (dy, dx), = sample.displacements.values()
    (dy_core, dx_core), = same.displacements.values()
    for before, after in ((dy, dy_core), (dx, dx_core)):
        moved = after - before
        assert abs(moved.mean()) > 1e-3
        np.testing.assert_allclose(moved, moved.mean(), atol=1e-5)


def test_a_centered_warp_still_deforms_the_kernel():
    model = SteadyEnsemblePSF(kernels(), warp=WARP, center="core")
    still = model.sets["VIS"].psfs[0].data
    changes = []
    for seed in range(20):
        warped = model.kernel("VIS", model.sample(np.random.default_rng(seed))).data
        assert warped.sum() == pytest.approx(1.0, abs=1e-5)
        changes.append(np.abs(warped - still).max() / still.max())
    assert np.median(changes) > 0.05


def test_bands_with_other_stamps_keep_the_vis_core_too():
    sets = kernels()
    sets["H_E"] = PSFSet.from_psfs([PSF.gaussian(EUCLID["H_E"].psf_fwhm_arcsec, SCALE, size=61)])
    model = SteadyEnsemblePSF(sets, warp=WARP, center="core")
    sample = model.sample(np.random.default_rng(2))
    model.kernel("H_E", sample)
    dy, dx = sample.displacements[61, 61]
    small = SteadyEnsemblePSF({**kernels(side=61)}, warp=WARP, center="core")
    vis = small.sets["VIS"].psfs[0]
    warped = vis.elastic_warp(sample.warp_alpha, sample.warp_sigma, displacement=(dy, dx))
    np.testing.assert_allclose(core_centroid(warped.data), core_centroid(vis.data), atol=2e-3)


def wing_share(kernel, *, radius=30):
    """Share of the light farther than ``radius`` pixels from the middle."""
    y, x = np.indices(kernel.shape) - kernel.shape[0] // 2
    return float(kernel[np.hypot(y, x) > radius].sum() / kernel.sum())


def test_clipping_makes_a_halo_and_keeping_does_not():
    sets = kernels(noise=2e-5)
    settings = {"warp": ElasticWarp(1.0, 5.0), "unrotated_prob": 0.0}
    before = wing_share(sets["H_E"].psfs[0].data)
    clip, keep = (
        model.kernel("H_E", model.sample(np.random.default_rng(6))).data
        for model in (EnsemblePSF(sets, **settings), SteadyEnsemblePSF(sets, negative="keep", **settings)))
    assert wing_share(clip) > before + 0.015
    assert abs(wing_share(keep) - before) < 0.005
    assert clip.min() == 0.0
    assert keep.min() < 0.0
    assert keep.sum() == pytest.approx(1.0, abs=1e-5)


def test_the_same_draws_and_the_same_kernels_without_corrections():
    settings = {"warp": WARP, "unrotated_prob": 0.3}
    plain, steady = EnsemblePSF(kernels(noise=1e-5), **settings), SteadyEnsemblePSF(kernels(noise=1e-5), **settings)
    for seed in range(4):
        streams = [np.random.default_rng(seed) for _ in range(2)]
        a, b = plain.sample(streams[0]), steady.sample(streams[1])
        assert streams[0].bit_generator.state == streams[1].bit_generator.state
        for name in EUCLID.band_names:
            np.testing.assert_array_equal(plain.kernel(name, a).data, steady.kernel(name, b).data)
    np.testing.assert_array_equal(plain.kernel("VIS", None).data, steady.kernel("VIS", None).data)


def simulator(**settings):
    return ObservationSimulator(psf_sets_by_band=kernels(noise=1e-6), config=ObservationSimulatorConfig(
        psf_warp_prob=1.0, psf_warp_alpha_max=20.0, psf_unrotated_prob=0.0, **settings))


def observe(model):
    scene = np.zeros((96, 96, 4), np.float32)
    scene[40, 40] = 5e4
    rng = np.random.default_rng(4)
    lr, _ = model.process(Image(scene, SCALE, EUCLID.band_names, is_clean=True), rng)
    return np.asarray(lr.data), rng.bit_generator.state


def test_the_simulator_uses_the_plain_draw_by_default():
    default = simulator()
    assert type(default.psf) is EnsemblePSF
    pixels, state = observe(default)
    same, same_state = observe(simulator(psf_warp_center="free", psf_negative_pixels="clip"))
    np.testing.assert_array_equal(pixels, same)
    assert state == same_state


def test_the_settings_reach_the_kernels_and_the_records():
    _, state = observe(simulator())
    for settings in ({"psf_warp_center": "core"}, {"psf_negative_pixels": "keep"}):
        model = simulator(**settings)
        assert isinstance(model.psf, SteadyEnsemblePSF)
        assert not np.array_equal(observe(model)[0], observe(simulator())[0])
        assert observe(model)[1] == state
        stored = repr(ConfigSnapshot.from_dataclass(model.config))
        assert next(iter(settings.values())) in stored


def test_a_taper_keeps_the_corrections():
    model = SteadyEnsemblePSF(kernels(), warp=WARP, center="core", negative="keep")
    tapered = tapered_at(model, {"H_E": (1.0, 2.0)})
    assert isinstance(tapered, SteadyEnsemblePSF)
    assert (tapered.center, tapered.negative, tapered.warp) == ("core", "keep", WARP)


def test_the_settings_say_what_a_given_model_does():
    given = SteadyEnsemblePSF(kernels(), warp=WARP, center="core", negative="keep")
    config = ObservationSimulator(psf=given).config
    assert (config.psf_warp_center, config.psf_negative_pixels) == ("core", "keep")
    asked = ObservationSimulatorConfig(psf_warp_center="core", psf_negative_pixels="keep")
    config = ObservationSimulator(psf=PSFModel.gaussian(), config=asked).config
    assert (config.psf_warp_center, config.psf_negative_pixels) == ("free", "clip")
    with pytest.raises(ValueError, match="psf_warp_center"):
        EuclidForwardModel(PSFModel.gaussian(), psf_warp_center="core")


def test_the_fingerprint_tells_the_corrections_apart():
    sets = kernels()
    prints = {SteadyEnsemblePSF(sets, center=center, negative=negative).fingerprint()
              for center in ("free", "core") for negative in ("clip", "keep")}
    assert len(prints | {EnsemblePSF(sets).fingerprint()}) == 5


def test_wrong_settings_are_refused():
    with pytest.raises(ValueError, match="psf_warp_center must be one of free, core"):
        ObservationSimulatorConfig(psf_warp_center="vis")
    with pytest.raises(ValueError, match="psf_negative_pixels must be one of clip, keep"):
        ObservationSimulatorConfig(psf_negative_pixels="zero")
