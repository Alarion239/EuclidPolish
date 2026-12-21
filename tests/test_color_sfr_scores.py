"""The scores that choose the settings of the color and star-formation forest."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish_lab.population.color_sfr_comparison import has_unusable_error
from euclid_polish_lab.population.color_sfr_rows import ColorSFRRows
from euclid_polish_lab.population.color_sfr_scores import (
    energy_score,
    neighborhood_weights,
    sample_crps,
    weighted_crps,
)
from euclid_polish_lab.population.color_sfr_tuning import ForestConfig, HeldOutGalaxies


def _rows(count: int = 9000) -> ColorSFRRows:
    """Galaxies whose flux ratios follow their magnitude; the SFR is known for most of them."""
    rng = np.random.default_rng(3)
    magnitude = rng.uniform(20.0, 26.5, count)
    valid = rng.random(count) < 0.8
    ratio = 10 ** (0.1 * (magnitude[:, None] - 22.0) + rng.normal(0.0, 0.03, (count, 3)))
    return ColorSFRRows(
        magnitude=magnitude, log_radius=rng.normal(-0.6, 0.2, count), resolved=rng.random(count) < 0.7,
        ratio=ratio, ratio_var=np.full((count, 3), 1e-4), weight=rng.uniform(0.5, 1.0, count),
        log_sfr=np.where(valid, 24.0 - magnitude, np.nan), sfr_valid=valid,
        sfr_class=np.where(valid, 1, 2).astype(np.uint8), catalog_rows=count,
        vis_snr=np.full(count, 20.0))


def test_the_crps_of_one_value_is_its_distance_and_spread_is_rewarded():
    assert weighted_crps(np.array([2.0]), np.array([5.0]), 3.5) == pytest.approx(1.5)
    assert sample_crps(np.array([2.0]), 3.5) == pytest.approx(1.5)
    # For samples 0 and 1 and the truth 0: E|x - y| - E|x - x'| / 2 = 0.5 - 0.25.
    assert sample_crps(np.array([1.0, 0.0]), 0.0) == pytest.approx(0.25)


def test_equal_weights_give_the_score_of_the_samples():
    values = np.random.default_rng(1).normal(size=50)
    assert weighted_crps(values, np.full(50, 0.3), 0.4) == pytest.approx(sample_crps(values, 0.4))


def test_the_energy_score_sees_a_wrong_correlation():
    rng = np.random.default_rng(2)
    shared = rng.normal(size=(400, 1))
    joined = np.hstack((shared, shared))
    crossed = np.hstack((shared, -shared))
    truth = np.array([1.5, 1.5])
    assert energy_score(joined, truth) < energy_score(crossed, truth)


def test_neighborhood_weights_average_the_trees_that_hold_training_rows():
    train = np.array([[1, 5], [1, 6], [2, 6]])
    test = np.array([[1, 6], [2, 9]])
    weights = neighborhood_weights(train, test, np.array([1.0, 3.0, 1.0])).toarray()
    assert weights[0] == pytest.approx([0.125, 0.75, 0.125])
    assert weights[1] == pytest.approx([0.0, 0.0, 1.0])


def test_a_forest_beats_the_prediction_that_ignores_the_magnitude():
    galaxies = HeldOutGalaxies.draw(_rows(), fold_count=3, test_per_fold=90, seed=5)
    config = ForestConfig(censor=-5.0, min_leaf=20.0, max_features=1.0, trees=10)

    result = galaxies.score(config, fold=1)

    assert config.name == "censor=-5|min_leaf=20|max_features=1|trees=10"
    assert [test.size for test in galaxies.test_rows] == [90, 90, 90]
    assert min(result["skill"]) > 0.5
    assert list(result["by_magnitude"]) == ["bright_lt23", "mid_23_25", "faint_ge25"]
    assert len(result["crps"]) == 4


def test_a_ratio_error_far_above_the_usual_one_excludes_a_row():
    rows = _rows(400)
    rows.ratio_var[7, 1] = 1.0
    assert np.flatnonzero(has_unusable_error(rows)).tolist() == [7]
