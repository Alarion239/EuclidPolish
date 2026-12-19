"""Measured Q1 sky noise levels and their per-scene draw."""

from __future__ import annotations

import json

import numpy as np
import pytest

import euclid_polish.sky.observation.observation_simulator as observation_module
from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.sky.observation.mer_noise_levels import (
    TABLE_PATH,
    MERNoiseLevels,
    load_mer_noise_levels,
)
from euclid_polish.sky.observation.noise import (
    apply_archive_noise,
    coverage_exposures,
    dithered_unit_noise,
)
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)

BANDS = ("VIS", "Y_E", "J_E", "H_E")


def _is_table_row(levels: MERNoiseLevels, values: np.ndarray) -> bool:
    return bool(np.any(np.all(np.isclose(levels.levels_e, values), axis=1)))


def test_committed_table_covers_the_three_q1_fields_in_all_bands():
    levels = load_mer_noise_levels()
    assert levels.bands == BANDS
    assert len(levels.levels_e) >= 100
    assert set(levels.fields) == {"EDF-N", "EDF-S", "EDF-F"}


def test_band_constants_are_the_table_medians():
    levels = load_mer_noise_levels()
    for name in BANDS:
        assert Config.get_band(name).mer_rms_e == pytest.approx(
            levels.median(name), rel=0.01,
        )


def test_committed_rows_carry_the_within_field_sub_tile_grid():
    """Each level is the median of a scene-sized 25.6" cutout, and the 4x4 grid
    of 6.4" sub-tiles inside it records how the depth varies within one field.
    Nothing draws from it yet; it is what a regeneration must not drop."""
    table = json.loads(TABLE_PATH.read_text())
    assert table["cutout_pixels"] == 256
    assert table["sub_tile_pixels"] == 64
    for row in table["rows"]:
        for band in BANDS:
            grid = row["sub_levels_e"][band]
            assert len(grid) == 16
            measured = [value for value in grid if value is not None]
            assert measured, f"{row['tile']} {band} has no measurable sub-tile"
            assert all(value > 0.0 for value in measured)


def test_draw_returns_one_real_position_for_all_bands():
    levels = load_mer_noise_levels()
    drawn = levels.draw(np.random.default_rng(4))
    assert _is_table_row(levels, np.array([drawn[name] for name in BANDS]))


def test_table_rejects_nonpositive_levels():
    with pytest.raises(ValueError, match="positive"):
        MERNoiseLevels(
            bands=BANDS,
            levels_e=np.array([[1.0, 2.0, 0.0, 3.0]]),
            fields=("EDF-N",),
        )


def test_sky_level_override_scales_blank_sky_noise_exactly():
    """Blank sky is the level times the unit stack of the exposures that
    level implies (a shallower scene has fewer)."""
    blank = np.zeros((48, 48), dtype=np.float32)
    band = Config.BAND_Y_E
    level = 2.0 * band.mer_rms_e
    doubled = apply_archive_noise(blank, band, np.random.default_rng(6), sky_rms_e=level)
    unit = dithered_unit_noise((48, 48), band, np.random.default_rng(6),
                               n_exposures=coverage_exposures(band, level))
    np.testing.assert_allclose(doubled, level * unit, rtol=1e-5, atol=1e-5)


def _captured_sky_levels(monkeypatch, **config_kwargs) -> dict:
    seen: dict = {}

    def fake_noise(signal, band, rng, **kwargs):
        del rng
        seen[band.name] = kwargs["sky_rms_e"]
        return signal

    monkeypatch.setattr(observation_module, "apply_archive_noise", fake_noise)
    simulator = ObservationSimulator(gaussian_fallback=True, config=ObservationSimulatorConfig(
        add_artifacts=False,
        add_saturation=False,
        randomize_psf=False,
        add_distant_star_wings=False,
        **config_kwargs,
    ))
    blank = Image(
        data=np.zeros((32, 32, 4), dtype=np.float32),
        pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
        band_names=Config.LR_INPUT_BAND_NAMES,
        is_clean=True,
    )
    simulator.process(blank, rng=np.random.default_rng(11))
    return seen


def test_simulator_gives_every_band_the_same_drawn_position(monkeypatch):
    seen = _captured_sky_levels(monkeypatch)
    levels = load_mer_noise_levels()
    assert _is_table_row(levels, np.array([seen[name] for name in BANDS]))


def test_scene_scale_preserves_the_measured_spread_and_band_pairing():
    """The drawn row already carries the real field-to-field spread, so the
    per-scene scale must stay small. A wide one inflates that spread and, being
    a single factor shared by the four bands, lifts the VIS-NISP correlation
    (0.30 measured, 0.53 under a +-20% scale)."""
    config = ObservationSimulatorConfig()
    assert config.noise_global_scale_min >= 0.98
    assert config.noise_global_scale_max <= 1.02

    levels = load_mer_noise_levels()
    rng = np.random.default_rng(0)
    rows = levels.levels_e[rng.integers(len(levels.levels_e), size=20_000)]
    scale = rng.uniform(
        config.noise_global_scale_min, config.noise_global_scale_max, len(rows),
    )
    drawn = np.log(rows * scale[:, None])
    table = np.log(levels.levels_e)
    for index in range(len(BANDS)):
        assert drawn[:, index].std() == pytest.approx(
            table[:, index].std(), rel=0.05,
        )
    vis, j_e = BANDS.index("VIS"), BANDS.index("J_E")
    assert np.corrcoef(drawn[:, vis], drawn[:, j_e])[0, 1] == pytest.approx(
        np.corrcoef(table[:, vis], table[:, j_e])[0, 1], abs=0.05,
    )


def test_simulator_can_use_band_medians_instead(monkeypatch):
    seen = _captured_sky_levels(monkeypatch, draw_mer_noise_levels=False)
    assert all(seen[name] is None for name in BANDS)
