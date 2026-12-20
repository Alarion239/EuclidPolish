"""Pixel statistics of image fields: histograms, power, scale similarity and intervals."""

from __future__ import annotations

import json

import numpy as np
import pytest

from euclid_polish.population.fields.bootstrap import cluster_bootstrap_indices, grouped_scalar_interval
from euclid_polish.population.fields.comparison import field_comparison
from euclid_polish.population.fields.geometry import normalized_field
from euclid_polish.population.fields.measurements import FieldMeasurements
from euclid_polish.population.fields.scale_similarity import scale_similarity


def test_population_field_payload_is_json_safe_and_keeps_four_bands():
    rng = np.random.default_rng(17)
    synthetic = FieldMeasurements()
    real = FieldMeasurements()
    for _ in range(3):
        base = rng.normal(100.0, 8.0, (256, 256, 4)).astype(np.float32)
        base[0, 0, :] = 0.0
        synthetic.add(base)
        real.add(base * 1.2 + rng.normal(0, 0.5, base.shape))

    payload = field_comparison(synthetic, real)

    json.dumps(payload)
    assert payload["bands"] == ["VIS", "Y_E", "J_E", "H_E"]
    assert set(payload["histograms"]) == set(payload["bands"])
    assert len(payload["power"]["VIS"]["k"]) == 24
    similarity = payload["scale_similarity"]["VIS"]
    assert len(similarity["log_shape_ratio"]["median"]) == 24
    assert 0 <= similarity["overlap"]["median"] <= 1
    assert similarity["overlap"]["p16"] <= similarity["overlap"]["p84"]
    assert similarity["variance_ratio"]["median"] > 0
    vis_range = payload["histograms"]["VIS"]["range"]
    assert vis_range[0] == min(
        float(np.min(samples)) for samples in synthetic.samples[0] + real.samples[0]
    )
    assert vis_range[1] == max(
        float(np.max(samples)) for samples in synthetic.samples[0] + real.samples[0]
    )
    assert np.isclose(sum(payload["histograms"]["VIS"]["synthetic"]), 1.0)
    assert np.isclose(sum(payload["histograms"]["VIS"]["real"]), 1.0)
    assert payload["histograms"]["VIS"]["y_label"] == (
        "fraction of sampled pixels / bin"
    )
    assert payload["quantiles"]["VIS"]["q"][0] == 0.1
    assert payload["quantiles"]["VIS"]["q"][-1] == 99.9
    assert len(payload["relations"]["mean_std"]["VIS"]["synthetic"]["x"]) == 3
    assert len(payload["relations"]["median_robust_std"]["VIS"]["real"]["y"]) == 3
    assert len(payload["band_correlation"]["pairs"]) == 6
    assert payload["sampling"]["synthetic_independent_parents"] == 3
    assert payload["sampling"]["real_independent_parents"] == 3
    assert payload["power"]["VIS"]["real"]["independent_parents"] == 3
    assert "median_ci" in payload["power"]["VIS"]["real"]
    assert "median_ci" in payload["band_correlation"]["real"]
    assert "median_ci" in payload["summary"]["real"]["VIS"]["robust_std"]
    assert set(payload["summary"]["synthetic"]["VIS"]) >= {
        "mean", "median", "std", "robust_std", "zero_fraction",
        "negative_fraction",
    }
    zero_bin = payload["histograms"]["VIS"]["zero_bin"]
    assert zero_bin is not None
    centers = payload["histograms"]["VIS"]["x"]
    width = centers[1] - centers[0]
    assert centers[zero_bin] - width / 2 <= 0 <= centers[zero_bin] + width / 2


def test_scale_similarity_ignores_unrelated_fourier_phase():
    rng = np.random.default_rng(21)
    synthetic = FieldMeasurements()
    real = FieldMeasurements()
    for index in range(4):
        base = rng.normal(0.0, 1.0, (256, 256, 4)).astype(np.float32)
        synthetic.add(base)
        real.add(np.roll(base, shift=(17 + index, 29 - index), axis=(0, 1)))

    payload = field_comparison(synthetic, real)

    for band in payload["bands"]:
        similarity = payload["scale_similarity"][band]
        assert similarity["overlap"]["median"] > 0.99
        ratio = np.asarray([
            np.nan if value is None else value
            for value in similarity["log_shape_ratio"]["median"]
        ])
        assert np.nanmedian(np.abs(ratio)) < 0.03
        assert similarity["variance_ratio"]["median"] == pytest.approx(
            1.0, rel=0.02
        )


def test_scale_similarity_bootstraps_parent_clusters_not_cutouts():
    k = np.geomspace(0.1, 1.0, 6)
    synthetic = [
        np.asarray([1, 2, 3, 4, 5, 6], dtype=float),
        np.asarray([2, 3, 4, 5, 6, 7], dtype=float),
    ]
    parent_one = np.asarray([3, 4, 6, 8, 10, 12], dtype=float)
    parent_two = np.asarray([1, 3, 5, 7, 9, 11], dtype=float)
    payload = scale_similarity(
        synthetic,
        [parent_one, parent_one * 1.1, parent_two, parent_two * 0.9],
        k,
        seed=37,
        synthetic_parents=["s0", "s1"],
        real_parents=["p0", "p0", "p1", "p1"],
    )
    selected = cluster_bootstrap_indices(
        ["p0", "p0", "p1", "p1"], np.random.default_rng(37),
    )
    counts = np.bincount(selected, minlength=4)

    assert counts[0] == counts[1]
    assert counts[2] == counts[3]
    assert payload["bootstrap"] == {
        "draws": 256,
        "unit": "parent cluster",
        "synthetic_parents": 2,
        "real_parents": 2,
    }


def test_field_interval_keeps_empirical_spread_and_clusters_median_ci():
    values = [0.0, 10.0, 20.0, 30.0]
    interval = grouped_scalar_interval(
        values, ["p0", "p0", "p1", "p1"], seed=19,
    )

    assert interval["median"] == pytest.approx(np.median(values))
    assert interval["p16"] == pytest.approx(np.percentile(values, 16))
    assert interval["p84"] == pytest.approx(np.percentile(values, 84))
    assert set(interval["median_ci"]) == {"p16", "p84"}


def test_population_field_normalisation_accepts_fits_plane_order():
    cube = np.arange(4 * 256 * 256, dtype=np.float32).reshape(4, 256, 256)
    normalized = normalized_field(cube)
    assert normalized.shape == (255, 255, 4)
    np.testing.assert_array_equal(normalized[..., 2], cube[2, :255, :255])
