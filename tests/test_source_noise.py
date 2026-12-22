"""Noise that the light of sources adds: photon noise, or the larger one that the mosaics show."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from euclid_polish.image import Image
from euclid_polish.instrument import EUCLID, SOURCE_NOISE_SLOPES
from euclid_polish.provenance.records import ConfigSnapshot
from euclid_polish.psf.model import PSFModel
from euclid_polish.sky.observation.noise import (
    SOURCE_NOISE,
    MosaicNoise,
    MosaicNoiseState,
    apply_archive_noise,
    source_variance_slope,
)
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig, mosaic_noise
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator

BANDS = EUCLID.bands
MEASURED = tuple(SOURCE_NOISE_SLOPES)


def excess_variance(band, source_noise, *, sky_rms_e, signal_e):
    """Variance that uniform light adds to the noise, in units of its electrons.

    Dark and lit image share the noise field, so the ratio of their scatters has no sampling error.
    """
    shape = (64, 64)
    dark, lit = (
        apply_archive_noise(np.full(shape, level, np.float32), band, np.random.default_rng(3),
                            sky_rms_e=sky_rms_e, source_noise=source_noise).astype(np.float64)
        for level in (0.0, signal_e))
    return sky_rms_e ** 2 * (lit.var() / dark.var() - 1.0) / signal_e


@pytest.mark.parametrize("band", BANDS, ids=[band.name for band in BANDS])
@pytest.mark.parametrize("source_noise", MEASURED)
def test_source_light_adds_the_measured_variance(band, source_noise):
    slope = SOURCE_NOISE_SLOPES[source_noise][band.name]
    signal = 5.0 * band.mer_rms_e ** 2
    at_median = {"sky_rms_e": band.mer_rms_e, "signal_e": signal}
    assert excess_variance(band, "photon", **at_median) == pytest.approx(1.0, rel=2e-3)
    assert excess_variance(band, source_noise, **at_median) == pytest.approx(slope, rel=2e-3)
    # Half the exposures have twice the variance, for the sky and for the light.
    shallow = {"sky_rms_e": band.mer_rms_e * np.sqrt(2.0), "signal_e": signal}
    assert excess_variance(band, "photon", **shallow) == pytest.approx(1.0, rel=2e-3)
    assert excess_variance(band, source_noise, **shallow) == pytest.approx(2.0 * slope, rel=2e-3)


@pytest.mark.parametrize("source_noise", SOURCE_NOISE)
def test_blank_sky_does_not_depend_on_the_source_noise(source_noise):
    band = EUCLID["H_E"]
    blank = np.zeros((32, 32), np.float32)
    plain = apply_archive_noise(blank, band, np.random.default_rng(1), sky_rms_e=12.0)
    np.testing.assert_array_equal(plain, apply_archive_noise(
        blank, band, np.random.default_rng(1), sky_rms_e=12.0, source_noise=source_noise))


def observed(**settings):
    """One noisy field with a bright gradient, and the final state of the generator."""
    config = ObservationSimulatorConfig(**settings)
    scene = np.linspace(0.0, 4000.0, 64 * 64 * 4, dtype=np.float32).reshape(64, 64, 4)
    rng = np.random.default_rng(11)
    lr, _ = ObservationSimulator(psf=PSFModel.gaussian(), config=config).process(
        Image(scene, EUCLID.hr_scale_arcsec, EUCLID.band_names, is_clean=True), rng)
    return np.asarray(lr.data), rng.bit_generator.state


def test_the_default_is_photon_noise_bit_for_bit():
    default, state = observed()
    photon, photon_state = observed(source_noise="photon")
    np.testing.assert_array_equal(default, photon)
    assert state == photon_state


def test_the_switch_changes_the_level_and_no_draw():
    default, state = observed()
    measured, measured_state = observed(source_noise="mer_rms")
    assert state == measured_state
    assert not np.array_equal(default, measured)


def test_the_noise_model_of_the_library_has_the_same_switch():
    band = EUCLID["VIS"]
    signal = np.full((32, 32), 2000.0, np.float32)
    for source_noise in SOURCE_NOISE:
        model = MosaicNoise(measured_levels=False, variation=None, source_noise=source_noise)
        np.testing.assert_array_equal(
            model.apply(signal, band, MosaicNoiseState(), np.random.default_rng(2)),
            apply_archive_noise(signal, band, np.random.default_rng(2), source_noise=source_noise))
    assert mosaic_noise(ObservationSimulatorConfig(source_noise="smooth_light")).source_noise == "smooth_light"


def test_every_measured_slope_covers_the_euclid_bands():
    for slopes in SOURCE_NOISE_SLOPES.values():
        assert tuple(slopes) == EUCLID.band_names
        assert all(slope > 1.0 for slope in slopes.values())


def test_records_store_the_source_noise():
    stored = ConfigSnapshot.from_dataclass(ObservationSimulatorConfig(source_noise="smooth_light"))
    assert "smooth_light" in repr(stored)


def test_wrong_settings_are_refused():
    with pytest.raises(ValueError, match="source_noise must be one of photon, mer_rms, smooth_light"):
        ObservationSimulatorConfig(source_noise="maps")
    with pytest.raises(ValueError, match="source_noise must be one of"):
        MosaicNoise(source_noise="maps")
    other = replace(EUCLID["VIS"], name="F090W")
    assert source_variance_slope(other, 30.0) == 1.0
    with pytest.raises(ValueError, match="not for F090W"):
        source_variance_slope(other, 30.0, "mer_rms")
