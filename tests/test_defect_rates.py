"""Detector defects at the rates of real mosaics."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.records import ConfigSnapshot
from euclid_polish.sky.observation.artifacts import ArtifactConfig
from euclid_polish.sky.observation.defect_rates import MEASURED_DEFECTS, measured_rates
from euclid_polish.sky.observation.noise import apply_archive_noise
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig

NAMES = EUCLID.band_names
NOMINAL = ArtifactConfig()


def changed_pixels(name, defect_rates, *, exposures=4, level_e=0.0, artifact_config=None, side=768):
    """Pixels of one band that the artifacts made much brighter, and those that they made dead."""
    band = EUCLID[name]
    sky_rms_e = band.mer_rms_e * np.sqrt(band.n_exposures / exposures)
    signal = np.full((side, side), level_e, np.float32)
    kwargs = {"sky_rms_e": sky_rms_e, "artifact_config": artifact_config, "defect_rates": defect_rates}
    clean = apply_archive_noise(signal, band, np.random.default_rng(5), **kwargs)
    dirty = apply_archive_noise(signal, band, np.random.default_rng(5), add_artifacts=True, **kwargs)
    jump = dirty - clean
    return int((jump > 15.0 * sky_rms_e).sum()), int((jump < -0.5 * level_e).sum()) if level_e else 0


def test_the_vis_rates_count_the_spikes_beside_blank_pixels():
    """The blank-pixel model puts no light into VIS, so nothing else makes the spikes that real VIS has there."""
    assert MEASURED_DEFECTS["VIS"].spikes_per_mpx == (5.53, 1.64, 0.0)


def test_vis_has_almost_no_spikes_at_the_measured_rates():
    nominal, _ = changed_pixels("VIS", "nominal")
    measured, _ = changed_pixels("VIS", "measured")
    # 0.59 Mpx at 41 and at 1.6 detected spikes per Mpx; this looser count finds the fainter ones too.
    assert nominal > 10
    assert measured <= 4


def test_dead_pixels_vanish_from_vis():
    bright = 300.0 * EUCLID["VIS"].mer_rms_e
    _, nominal = changed_pixels("VIS", "nominal", level_e=bright)
    _, measured = changed_pixels("VIS", "measured", level_e=bright)
    assert 120 < nominal < 240                       # 3 per ten thousand of 0.59 Mpx: 177
    assert measured == 0


@pytest.mark.parametrize("name", NAMES)
def test_rates_scale_with_the_counts_of_the_exposure_class(name):
    counts = MEASURED_DEFECTS[name]
    for exposures, which in ((1, 0), (2, 0), (3, 1), (4, 1), (5, 2), (12, 2)):
        rates = measured_rates(NOMINAL, name, exposures)
        share = counts.spikes_per_mpx[which] / counts.nominal_spikes_per_mpx[which]
        assert rates.cr_rate_per_s_per_cm2 == pytest.approx(share * NOMINAL.cr_rate_per_s_per_cm2)
        assert rates.hot_pixel_fraction == pytest.approx(share * NOMINAL.hot_pixel_fraction)
        assert rates.dead_pixel_fraction == counts.dead_fraction[which]
        assert (rates.cr_charge_median_e, rates.streak_rate_per_kpix2, rates.add_dead_pixels) == (
            NOMINAL.cr_charge_median_e, NOMINAL.streak_rate_per_kpix2, NOMINAL.add_dead_pixels)
        assert 0.0 <= share < 1.0


def test_the_measured_table_covers_the_euclid_bands():
    assert tuple(MEASURED_DEFECTS) == NAMES
    with pytest.raises(ValueError, match="knows only VIS, Y_E, J_E, H_E, not F090W"):
        measured_rates(NOMINAL, "F090W", 4)


def test_a_disabled_defect_stays_disabled():
    off = ArtifactConfig(add_cosmic_rays=False, add_hot_pixels=False, add_dead_pixels=False, add_streaks=False)
    assert changed_pixels("Y_E", "measured", exposures=2, artifact_config=off) == (0, 0)


def test_the_default_is_the_nominal_rate_bit_for_bit():
    band = EUCLID["J_E"]
    signal = np.full((96, 96), 500.0, np.float32)
    streams = [np.random.default_rng(8) for _ in range(2)]
    default = apply_archive_noise(signal, band, streams[0], add_artifacts=True)
    nominal = apply_archive_noise(signal, band, streams[1], add_artifacts=True, defect_rates="nominal")
    np.testing.assert_array_equal(default, nominal)
    assert streams[0].bit_generator.state == streams[1].bit_generator.state


def test_the_setting_is_checked_and_stored():
    assert "measured" in repr(ConfigSnapshot.from_dataclass(ObservationSimulatorConfig(defect_rates="measured")))
    with pytest.raises(ValueError, match="defect_rates must be one of nominal, measured"):
        ObservationSimulatorConfig(defect_rates="dr1")
