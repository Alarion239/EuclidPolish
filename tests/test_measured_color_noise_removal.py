"""The noise removal of the color forest that keeps rare colors: the true colors are measured colors, reweighted."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.sky.generation.priors._codec import array_sha256, encode_array
from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    ConditionalColorSFRSampler,
    log_likelihood_of_true_ratios,
)
from euclid_polish_lab.population.conditional_color_sfr_fit import fit_conditional_color_sfr_payload
from tests.test_conditional_color_sfr import fixture_radius_law, synthetic_rows, write_fixture_catalog

MAGNITUDE, RADIUS_ARCSEC = 24.5, 0.3
#: S/N of the faint Q1 rows: a red galaxy (H/VIS = 16) is measured at about 20 sigma.
RATIO_NOISE, VIS_SNR = 0.8, 12.0
RED_RATIO = 10.0
ROWS, DRAWS = 5000, 5000


def population(red_share: float, *, seed: int = 3, gaussian: bool = False) -> np.ndarray:
    """True NISP/VIS flux ratios (Y, J, H): one broad ordinary group and, if asked, a compact red one."""
    rng = np.random.default_rng(seed)
    if gaussian:
        shared = rng.standard_normal((ROWS, 1))
        return np.array([2.4, 2.7, 3.0]) + 0.6 * shared + 0.15 * rng.standard_normal((ROWS, 3))
    vis_minus_h = 1.1 + 0.35 * rng.standard_normal(ROWS)
    red = rng.random(ROWS) < red_share
    vis_minus_h[red] = 3.0 + 0.12 * rng.standard_normal(int(red.sum()))
    color = np.column_stack((0.6 * vis_minus_h, 0.8 * vis_minus_h, vis_minus_h))
    color[:, :2] += 0.05 * rng.standard_normal((ROWS, 2))
    return 10.0 ** (0.4 * color)


def fitted(folder: Path, true_ratio: np.ndarray, *, noise_removal: str, seed: int = 4, **settings):
    """The sampler and the payload of a catalog that measures these ratios with noise."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = synthetic_rows(len(true_ratio), magnitude_range=(MAGNITUDE - 0.1, MAGNITUDE + 0.1))
    for row, ratio in zip(rows, true_ratio, strict=True):
        flux = float(row["flux_vis_2fwhm_aper_uJy"])
        row["fluxerr_vis_2fwhm_aper_uJy"] = flux / VIS_SNR
        shared = 1.0 + rng.standard_normal() / VIS_SNR
        for band, value in zip("yjh", ratio, strict=True):
            row[f"flux_{band}_2fwhm_aper_uJy"] = flux * (value * shared + RATIO_NOISE * rng.standard_normal())
            row[f"fluxerr_{band}_2fwhm_aper_uJy"] = flux * RATIO_NOISE
    catalog, meta = write_fixture_catalog(folder, rows)
    options = {"tree_count": 6, "min_leaf_weight": 500.0, **settings}
    payload, _ = fit_conditional_color_sfr_payload(
        catalog, meta, radius_law=fixture_radius_law(), noise_removal=noise_removal, **options)
    return ConditionalColorSFRSampler(payload), payload


def drawn_ratios(sampler: ConditionalColorSFRSampler, *, seed: int = 5, draws: int = DRAWS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([sampler.sample(MAGNITUDE, RADIUS_ARCSEC, rng).ratios for _ in range(draws)])


def test_a_red_group_keeps_its_share(tmp_path):
    """4% of the galaxies are red. One Gaussian takes them for noise; reweighted measured colors keep them."""
    true_ratio = population(0.04)
    share = float(np.mean(true_ratio[:, 2] > RED_RATIO))
    error = np.sqrt(share * (1.0 - share) * (1.0 / DRAWS + 1.0 / ROWS))

    old, _ = fitted(tmp_path / "old", true_ratio, noise_removal="one_gaussian")
    new, _ = fitted(tmp_path / "new", true_ratio, noise_removal="measured_colors")

    assert np.mean(drawn_ratios(old)[:, 2] > RED_RATIO) < 0.4 * share
    drawn = drawn_ratios(new)
    assert np.mean(drawn[:, 2] > RED_RATIO) == pytest.approx(share, abs=3.0 * error)
    ordinary = true_ratio[true_ratio[:, 2] < RED_RATIO, 2]
    found = drawn[drawn[:, 2] < RED_RATIO, 2]
    assert np.median(found) == pytest.approx(np.median(ordinary), rel=0.05)


def test_no_red_group_appears_where_there_is_none(tmp_path):
    """A single Gaussian population comes back with its own width and no red galaxy."""
    true_ratio = population(0.0, gaussian=True)
    sampler, _ = fitted(tmp_path, true_ratio, noise_removal="measured_colors")

    drawn = drawn_ratios(sampler)

    assert np.mean(drawn[:, 2] > RED_RATIO) == 0.0
    np.testing.assert_allclose(drawn.mean(axis=0), true_ratio.mean(axis=0), atol=0.08)
    # The measured widths are 1.5 times the true ones.
    np.testing.assert_allclose(drawn.std(axis=0), true_ratio.std(axis=0), rtol=0.12)
    # Across the color sequence the noise is five times the true width, and a third of it stays: the measured
    # correlation is 0.39, the true one 0.94.
    assert np.corrcoef(drawn.T)[0, 2] > 0.75


def test_the_ordinary_group_alone_stays_free_of_red_galaxies(tmp_path):
    true_ratio = population(0.0)
    sampler, _ = fitted(tmp_path, true_ratio, noise_removal="measured_colors")
    assert np.mean(drawn_ratios(sampler)[:, 2] > RED_RATIO) < 0.002


def catalog_with_a_red_faint_end(folder: Path) -> tuple[Path, Path]:
    """Beyond VIS 25 only one galaxy in twenty passes the S/N floor, and those are the red ones."""
    rng = np.random.default_rng(6)
    rows = synthetic_rows(4000, magnitude_range=(24.0, 26.0))
    for row in rows:
        flux = float(row["flux_vis_2fwhm_aper_uJy"])
        faint = -2.5 * np.log10(flux) + 23.9 > 25.0
        odd = bool(faint and rng.random() < 0.05)
        row["morph_sersic_vis_radius_arcsec"] = RADIUS_ARCSEC * 10.0 ** (0.2 * rng.standard_normal())
        row["fluxerr_vis_2fwhm_aper_uJy"] = flux / (3.0 if faint and not odd else 12.0)
        for band, ratio in zip("yjh", (9.0, 12.0, 16.0) if odd else (2.0, 2.4, 2.8), strict=True):
            row[f"flux_{band}_2fwhm_aper_uJy"] = flux * ratio * (1.0 + 0.1 * rng.standard_normal())
            row[f"fluxerr_{band}_2fwhm_aper_uJy"] = 0.1 * ratio * flux
    return write_fixture_catalog(folder, rows)


@pytest.mark.parametrize("noise_removal", ["one_gaussian", "measured_colors"])
def test_the_faint_colors_are_chosen_apart_from_the_noise_removal(tmp_path, noise_removal):
    catalog, meta = catalog_with_a_red_faint_end(tmp_path)

    def fit(**settings) -> dict:
        return fit_conditional_color_sfr_payload(
            catalog, meta, radius_law=fixture_radius_law(), noise_removal=noise_removal, tree_count=6,
            min_leaf_weight=10.0, **settings)[0]

    def red_share(payload: dict, magnitude: float) -> float:
        sampler, rng = ConditionalColorSFRSampler(payload), np.random.default_rng(1)
        draws = [sampler.sample(magnitude, RADIUS_ARCSEC, rng) for _ in range(300)]
        return float(np.mean([draw.ratio_h > RED_RATIO for draw in draws]))

    default, deepest = fit(), fit(faint_colors="deepest_rows")
    at_limit = fit(faint_colors="at_limit")

    assert json.dumps(default) == json.dumps(deepest)
    assert "faint_limit_mag" not in deepest
    assert red_share(deepest, 27.0) > 0.5
    assert at_limit["faint_colors"] == "at_limit"
    assert at_limit["faint_limit_mag"] == pytest.approx(25.0, abs=0.11)
    assert red_share(at_limit, 27.0) < 0.03
    assert at_limit["rows"] == deepest["rows"]
    assert at_limit["calibration_fingerprint"] != deepest["calibration_fingerprint"]


def test_a_model_that_older_code_would_misread_has_version_3(tmp_path):
    """Code that knows versions 1 and 2 ignores the faint limit, so it must refuse the model."""
    catalog, meta = catalog_with_a_red_faint_end(tmp_path)
    settings = {"radius_law": fixture_radius_law(), "tree_count": 2, "min_leaf_weight": 50.0}

    def fit(noise_removal: str, faint_colors: str) -> dict:
        return fit_conditional_color_sfr_payload(
            catalog, meta, noise_removal=noise_removal, faint_colors=faint_colors, **settings)[0]

    assert fit("one_gaussian", "deepest_rows")["version"] == 2
    payload = fit("one_gaussian", "at_limit")
    assert payload["version"] == 3
    assert (payload["noise_removal"], payload["faint_colors"]) == ("one_gaussian", "at_limit")
    ConditionalColorSFRSampler(payload)
    with pytest.raises(ValueError, match="version 2"):
        ConditionalColorSFRSampler({**payload, "version": 2})
    with pytest.raises(ValueError, match="limit"):
        ConditionalColorSFRSampler({**payload, "faint_limit_mag": float("inf")})
    with pytest.raises(ValueError, match="limit"):
        ConditionalColorSFRSampler({**payload, "faint_colors": "deepest_rows"})
    with pytest.raises(ValueError, match="nearest"):
        ConditionalColorSFRSampler({**payload, "faint_colors": "nearest"})
    with pytest.raises(ValueError, match="nearest"):
        fit("one_gaussian", "nearest")


def test_one_gaussian_is_the_default(tmp_path):
    """Its draws are held by ``tests/test_color_sfr_draws_golden.py``."""
    rows = synthetic_rows(noise_sigma_ratio=0.1)
    catalog, meta = write_fixture_catalog(tmp_path, rows)
    settings = {"radius_law": fixture_radius_law(), "tree_count": 4, "min_leaf_weight": 10.0}
    default, _ = fit_conditional_color_sfr_payload(catalog, meta, **settings)
    named, _ = fit_conditional_color_sfr_payload(catalog, meta, noise_removal="one_gaussian", **settings)
    assert json.dumps(default) == json.dumps(named)
    assert default["version"] == 2
    assert "color_weight_sha256" not in default["rows"]
    assert not {"noise_removal", "faint_colors", "faint_limit_mag"} & set(default)


def test_the_payload_names_its_method_and_survives_json(tmp_path):
    sampler, payload = fitted(tmp_path, population(0.04)[:600], noise_removal="measured_colors",
                              min_leaf_weight=60.0)
    assert payload["version"] == 3
    assert payload["noise_removal"] == "measured_colors"
    assert payload["faint_colors"] == "deepest_rows"
    assert payload["color_weight_iterations"] > 0
    again = ConditionalColorSFRSampler(json.loads(json.dumps(payload)))
    np.testing.assert_array_equal(drawn_ratios(sampler, draws=20), drawn_ratios(again, draws=20))

    unknown = {**payload, "noise_removal": "other"}
    with pytest.raises(ValueError, match="other"):
        ConditionalColorSFRSampler(unknown)
    tampered = copy.deepcopy(payload)
    tampered["rows"]["color_weight_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        ConditionalColorSFRSampler(tampered)


def test_every_drawn_color_is_the_measured_color_of_a_row(tmp_path):
    sampler, payload = fitted(tmp_path, population(0.04)[:600], noise_removal="measured_colors",
                              min_leaf_weight=60.0)
    measured = {tuple(ratio) for ratio in sampler._rows.ratio}
    assert all(tuple(ratio) in measured for ratio in drawn_ratios(sampler, draws=50))


def test_rows_without_a_positive_flux_are_never_a_true_color(tmp_path):
    """They still take part: their noisy measurement says something about the colors of the others."""
    faint = np.column_stack([np.full(800, 0.5)] * 3) * np.random.default_rng(1).uniform(0.5, 1.5, (800, 1))
    sampler, payload = fitted(tmp_path, faint, noise_removal="measured_colors", min_leaf_weight=100.0)
    rows = sampler._rows
    nonpositive = np.any(rows.ratio <= 0.0, axis=1)
    assert nonpositive.mean() > 0.3
    assert rows.color_weight is not None
    assert np.all(rows.color_weight[nonpositive] == 0.0)
    assert np.all(drawn_ratios(sampler, draws=300) > 0.0)


def test_absurd_reported_errors_do_not_move_the_colors(tmp_path):
    true_ratio = population(0.04)
    clean, _ = fitted(tmp_path / "clean", true_ratio, noise_removal="measured_colors")
    rows_file = tmp_path / "clean" / "euclid_population.csv"
    lines = rows_file.read_text().splitlines()
    column = lines[0].split(",").index("fluxerr_h_2fwhm_aper_uJy")
    for index in range(1, len(lines), 20):
        cells = lines[index].split(",")
        cells[column] = "1e4"
        lines[index] = ",".join(cells)
    rows_file.write_text("\n".join(lines) + "\n")
    payload, _ = fit_conditional_color_sfr_payload(
        rows_file, tmp_path / "clean" / "euclid_population_meta.json", radius_law=fixture_radius_law(),
        noise_removal="measured_colors", tree_count=6, min_leaf_weight=500.0)
    junk = drawn_ratios(ConditionalColorSFRSampler(payload))
    reference = drawn_ratios(clean)
    assert np.mean(junk[:, 2] > RED_RATIO) == pytest.approx(np.mean(reference[:, 2] > RED_RATIO), abs=0.012)
    assert np.std(junk[junk[:, 2] < RED_RATIO, 2]) == pytest.approx(
        np.std(reference[reference[:, 2] < RED_RATIO, 2]), rel=0.1)


def test_a_missing_sfr_comes_from_a_galaxy_of_similar_color(tmp_path):
    """Red galaxies form few stars here. Half of the rows have no SFR; the borrowed one still follows the color."""
    true_ratio = population(0.5)
    red = true_ratio[:, 2] > RED_RATIO
    rows = synthetic_rows(len(true_ratio), magnitude_range=(MAGNITUDE - 0.1, MAGNITUDE + 0.1))
    for index, (row, ratio) in enumerate(zip(rows, true_ratio, strict=True)):
        flux = float(row["flux_vis_2fwhm_aper_uJy"])
        for band, value in zip("yjh", ratio, strict=True):
            row[f"flux_{band}_2fwhm_aper_uJy"] = flux * value
            row[f"fluxerr_{band}_2fwhm_aper_uJy"] = 0.05 * flux
        row["phz_pp_median_sfr"] = "" if index % 2 else (-3.0 if red[index] else 1.0)
        row["phz_pp_median_stellarmass"] = "" if index % 2 else 10.0
    catalog, meta = write_fixture_catalog(tmp_path, rows)
    payload, _ = fit_conditional_color_sfr_payload(
        catalog, meta, radius_law=fixture_radius_law(), noise_removal="measured_colors",
        tree_count=4, min_leaf_weight=500.0)
    sampler, rng = ConditionalColorSFRSampler(payload), np.random.default_rng(1)
    draws = [sampler.sample(MAGNITUDE, RADIUS_ARCSEC, rng) for _ in range(300)]
    assert sum(draw.sfr_borrowed for draw in draws) > 100
    assert all((draw.log_sfr < 0.0) == (draw.ratio_h > RED_RATIO) for draw in draws)


def test_a_set_without_a_usable_color_says_where_the_color_came_from(tmp_path):
    _, payload = fitted(tmp_path, population(0.0)[:300], noise_removal="measured_colors", min_leaf_weight=60.0)
    sampler = ConditionalColorSFRSampler(payload)
    row = np.array([0])
    weights = np.array(sampler._rows.color_weight)
    weights[0] = 0.0
    payload["rows"]["color_weight_zlib_base64"] = encode_array(weights, "<f4")
    payload["rows"]["color_weight_sha256"] = array_sha256(weights, "<f4")
    draw = ConditionalColorSFRSampler(payload)._draw(
        row, np.ones(1), np.random.default_rng(0), pooling="forest_class")
    assert draw.pooling == "forest_class+global_color_pool"
    assert min(draw.ratios) > 0.0


def test_the_likelihood_is_the_gaussian_of_the_noise_model():
    """Same as the density with the full covariance: independent NISP errors and the shared VIS error."""
    rng = np.random.default_rng(0)
    measured, variance = rng.uniform(0.5, 4.0, 3), rng.uniform(0.1, 0.5, 3) ** 2
    true, vis_snr = rng.uniform(0.5, 4.0, (6, 3)), 7.0
    expected = []
    for ratio in true:
        covariance = np.diag(variance) + np.outer(ratio, ratio) / vis_snr**2
        offset = measured - ratio
        expected.append(-0.5 * (offset @ np.linalg.solve(covariance, offset)
                                + np.linalg.slogdet(covariance)[1]))
    found = log_likelihood_of_true_ratios(measured, variance, vis_snr, true)
    np.testing.assert_allclose(found - found[0], np.array(expected) - expected[0], rtol=1e-9)
