from __future__ import annotations

import json

import numpy as np
import pytest
from flask import Flask

from euclid_polish_lab.population.distributions.contours import mass_fraction_contours
from euclid_polish_lab.population.distributions.corner import (
    CORNER_VARIABLES,
    EXPLORER_BINS,
    build_galaxy_corner,
    forward_noise_model_colors,
)
from euclid_polish_lab.web.helpers import galaxy_distributions as distributions
from euclid_polish_lab.web.helpers.galaxy_corner import orient_joint_pair, split_joint_pairs
from euclid_polish_lab.web.routes import galaxy_distributions as routes
from tests.test_conditional_color_sfr import synthetic_rows, write_fixture_catalog
from tests.test_euclid_galaxy_prior import active_payload


def test_mass_fraction_contours_enclose_the_requested_gaussian_mass():
    centers = np.linspace(-4.0, 4.0, 161)
    xx, yy = np.meshgrid(centers, centers, indexing="ij")
    density = np.exp(-0.5 * (xx**2 + yy**2))

    contours = mass_fraction_contours(
        density, density, centers, centers, (0.5,),
    )

    path = contours[0]["paths"][0]
    radius = np.hypot(path["x"], path["y"])
    assert np.median(radius) == pytest.approx(
        np.sqrt(2.0 * np.log(2.0)), rel=0.03,
    )


def test_corner_places_q1_below_and_model_draws_above_the_diagonal(tmp_path):
    rows = synthetic_rows(n_rows=400, sfr_missing_above_mag=23.0)
    catalog_path, _meta = write_fixture_catalog(tmp_path, rows)

    corner = build_galaxy_corner(catalog_path, active_payload(), model_draws=400)

    assert corner["available"] is True
    assert [variable["key"] for variable in corner["variables"]] == [
        key for key, _label, _unit in CORNER_VARIABLES
    ]
    assert corner["q1_rows"] == 400
    assert corner["model_draws"] == 400
    assert 18.9 < corner["vis_range"][0] < corner["vis_range"][1] < 25.1

    count = len(CORNER_VARIABLES)
    cells = {(cell["row"], cell["col"]): cell for cell in corner["cells"]}
    assert len(cells) == count * (count - 1)
    for (row, col), cell in cells.items():
        assert cell["source"] == ("q1" if row > col else "model")

    sfr_valid = sum(1 for row in rows if row["phz_pp_median_sfr"] != "")
    # VIS × SFR in the Q1 triangle only sees rows with a usable PHZ SFR.
    assert 0.9 * sfr_valid <= cells[(1, 0)]["rows"] <= sfr_valid

    vis_window = corner["variables"][0]["domain"]
    radius_window = corner["variables"][2]["domain"]
    q1_vis_radius = cells[(2, 0)]
    assert q1_vis_radius["contours"]
    for contour in q1_vis_radius["contours"]:
        for path in contour["paths"]:
            assert vis_window[0] <= min(path["x"]) <= max(path["x"]) <= vis_window[1]
            assert radius_window[0] <= min(path["y"]) <= max(path["y"]) <= radius_window[1]

    for diagonal in corner["diagonal"]:
        widths = np.diff(diagonal["edges"])
        for source in ("q1", "model"):
            assert np.sum(np.asarray(diagonal[source]) * widths) == (
                pytest.approx(1.0, abs=1e-3)
            )


def test_corner_requires_a_fitted_model(tmp_path):
    catalog_path, _meta = write_fixture_catalog(
        tmp_path, synthetic_rows(n_rows=80),
    )

    with pytest.raises(ValueError, match="Fit the galaxy population model"):
        build_galaxy_corner(catalog_path, None)


def test_corner_page_payload_keeps_both_triangles_and_drops_explorer_grids(tmp_path):
    """The page-sized corner block (``/api/galaxy-distributions`` ``corner``)
    carries the diagonal plus the lower/upper-triangle cells the corner card
    draws; the pair-explorer grids move to the sidecar."""
    catalog_path, _meta = write_fixture_catalog(
        tmp_path, synthetic_rows(n_rows=300),
    )
    corner = build_galaxy_corner(catalog_path, active_payload(), model_draws=200)

    slim, _sidecar = split_joint_pairs(corner)

    assert slim["available"] is True
    count = len(CORNER_VARIABLES)
    assert [variable["key"] for variable in slim["variables"]] == [
        key for key, *_rest in CORNER_VARIABLES
    ]
    assert len(slim["diagonal"]) == count
    assert slim["cells"]
    assert slim["contour_mass_fractions"]
    assert "pairs" not in slim
    assert "explorer_contour_mass_fractions" not in slim


def test_corner_sfr_window_ignores_the_unphysical_phz_tail(tmp_path):
    rows = synthetic_rows(n_rows=400)
    for row in rows[::20]:
        # The PHZ physical fit reports log SFR down to about -250.
        row["phz_pp_median_sfr"] = float(row["phz_pp_median_stellarmass"]) - 200.0
    catalog_path, _meta = write_fixture_catalog(tmp_path, rows)

    corner = build_galaxy_corner(catalog_path, active_payload(), model_draws=300)

    sfr = corner["variables"][1]
    assert sfr["key"] == "log_sfr"
    assert sfr["domain"][0] > -6.0
    assert sfr["outside_fraction"]["q1"] == pytest.approx(0.05, abs=0.02)
    vis = corner["variables"][0]
    assert vis["domain"][0] < corner["vis_range"][0]
    assert vis["domain"][1] > corner["vis_range"][1]


def test_pair_explorer_orients_and_transposes_stored_pairs(tmp_path):
    catalog_path, _meta = write_fixture_catalog(
        tmp_path, synthetic_rows(n_rows=400),
    )
    corner = build_galaxy_corner(catalog_path, active_payload(), model_draws=400)

    slim, sidecar = split_joint_pairs(corner)

    assert "pairs" not in slim
    count = len(CORNER_VARIABLES)
    assert len(sidecar["pairs"]) == count * (count - 1) // 2
    forward = orient_joint_pair(sidecar, "vis", "log_re")
    reverse = orient_joint_pair(sidecar, "log_re", "vis")
    assert forward["kind"] == reverse["kind"] == "joint"
    assert forward["x"]["key"] == reverse["y"]["key"] == "vis"
    assert forward["x_edges"] == reverse["y_edges"]
    density = np.asarray(forward["q1"]["density"])
    assert density.shape == (EXPLORER_BINS, EXPLORER_BINS)
    assert density.max() == pytest.approx(1.0)
    assert np.array_equal(density.T, np.asarray(reverse["q1"]["density"]))
    forward_path = forward["model"]["contours"][0]["paths"][0]
    reverse_path = reverse["model"]["contours"][0]["paths"][0]
    assert forward_path["x"] == reverse_path["y"]
    assert forward_path["y"] == reverse_path["x"]

    marginal = orient_joint_pair(sidecar, "j_minus_h", "j_minus_h")
    assert marginal["kind"] == "marginal"
    assert marginal["diagonal"] == corner["diagonal"][count - 1]
    with pytest.raises(ValueError, match="unknown variable"):
        orient_joint_pair(sidecar, "redshift", "vis")


def test_joint_pair_route_serves_the_sidecar(tmp_path, monkeypatch):
    catalog_path, _meta = write_fixture_catalog(
        tmp_path, synthetic_rows(n_rows=400),
    )
    corner = build_galaxy_corner(catalog_path, active_payload(), model_draws=200)
    _slim, sidecar = split_joint_pairs(corner)
    sidecar_path = tmp_path / "galaxy_joint_pairs.json"
    sidecar_path.write_text(json.dumps(sidecar))
    monkeypatch.setattr(distributions, "joint_pairs_path", lambda: sidecar_path)
    app = Flask(__name__)
    routes.register(app)
    client = app.test_client()

    view = client.get(
        "/api/galaxy-distributions/joint-pair?x=log_sfr&y=vis_minus_y"
    ).get_json()
    assert view["available"] is True
    assert view["x"]["key"] == "log_sfr"
    assert view["y"]["key"] == "vis_minus_y"
    assert client.get(
        "/api/galaxy-distributions/joint-pair?x=vis&y=nope"
    ).status_code == 400

    monkeypatch.setattr(
        distributions, "joint_pairs_path", lambda: tmp_path / "missing.json",
    )
    missing = client.get(
        "/api/galaxy-distributions/joint-pair?x=vis&y=log_re"
    ).get_json()
    assert missing["available"] is False


def test_forward_noise_widens_model_colours_by_the_q1_ratio_variance():
    count = 20_000
    magnitude = np.linspace(20.0, 24.0, 200)
    donors = type("Rows", (), {
        "magnitude": magnitude,
        "ratio_var": np.full((magnitude.size, 3), 0.01),
    })()
    model = np.zeros((count, len(CORNER_VARIABLES)))
    model[:, 0] = 22.0
    # Flat colours: every flux ratio is 1, so σ_ratio 0.1 → σ_colour ≈ 0.109.
    noised = forward_noise_model_colors(model, donors, np.random.default_rng(1))

    assert np.std(noised[:, 3]) == pytest.approx(2.5 / np.log(10) * 0.1, rel=0.05)
    # Y − J differences two noised ratios: √2 wider.
    assert np.std(noised[:, 4]) == pytest.approx(np.sqrt(2) * 2.5 / np.log(10) * 0.1, rel=0.05)
    # VIS, SFR and radius are not noised, and the input is left alone.
    assert np.all(noised[:, :3] == model[:, :3])
    assert np.all(model[:, 3:] == 0.0)


def test_forward_noise_drops_colours_of_non_positive_ratios():
    donors = type("Rows", (), {
        "magnitude": np.asarray([22.0, 22.5]),
        "ratio_var": np.full((2, 3), 4.0),                    # σ_ratio 2 ≫ 1
    })()
    model = np.zeros((4000, len(CORNER_VARIABLES)))
    model[:, 0] = 22.2

    noised = forward_noise_model_colors(model, donors, np.random.default_rng(2))

    missing = np.mean(~np.isfinite(noised[:, 3]))
    assert 0.25 < missing < 0.45                            # P(1 + 2N ≤ 0) ≈ 0.31


def test_corner_model_colours_carry_q1_measurement_noise(tmp_path):
    rows = synthetic_rows(n_rows=400, sfr_missing_above_mag=23.0)
    catalog_path, _meta = write_fixture_catalog(tmp_path, rows)

    corner = build_galaxy_corner(catalog_path, active_payload(), model_draws=400)

    assert corner["model_noise"] == {
        "applied": True, "variables": ["vis_minus_y", "y_minus_j", "j_minus_h"],
    }
