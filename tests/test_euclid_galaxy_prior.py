from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from euclid_polish.config import Config
from euclid_polish.sky.generation.cosmos_tng_prior import (
    JointGalaxyPopulationPrior,
)
from euclid_polish.sky.generation.field_geometry import FieldGeometry
from euclid_polish.sky.generation.priors._codec import array_sha256, encode_array
from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    COLOR_SFR_MODEL_KIND,
    ConditionalColorSFRSampler,
)
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import (
    BRIGHT_BRIDGE_JOIN_MAGNITUDES,
    JOINT_EUCLID_GALAXY_KIND,
    JOINT_EUCLID_GALAXY_VERSION,
    RADIUS_MODEL_VERSION,
    ConditionalRadiusLaw,
    joint_density_grid,
)
from euclid_polish.sky.generation.priors.magnitude_law import (
    ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    StraightMagnitudeLaw,
)
from euclid_polish.sky.generation.sky_simulator import (
    SkySimulator,
    SkySimulatorConfig,
)
from euclid_polish.sky.generation.tng_galaxies import TNGGalaxies
from euclid_polish.tng import (
    TNGAtlas,
    TNGGalaxy,
    TNGPropertyCatalog,
    TNGRadiusManifest,
)
from euclid_polish_lab.population.calibration.artifacts import (
    active_joint_galaxy_path,
    joint_galaxy_candidate_path,
)
from euclid_polish_lab.population.calibration.galaxy_fit import (
    euclid_joint_galaxy_payload,
    fit_euclid_joint_galaxy_candidate,
)
from euclid_polish_lab.population.calibration.galaxy_prior_fit import (
    fit_linear_conditional_radius_law_from_binned_counts,
)
from euclid_polish_lab.population.conditional_color_sfr_fit import (
    COLOR_SFR_MODEL_VERSION,
    weighted_mid_quantiles,
)
from euclid_polish_lab.web.helpers.population_calibration import activate_joint_galaxy_candidate
from tests.test_conditional_color_sfr import (
    synthetic_rows as synthetic_color_rows,
)
from tests.test_conditional_color_sfr import (
    write_fixture_catalog as write_color_fixture_catalog,
)

TEST_DENSITY_CAP_ARCMIN2_MAG = 37.0


def magnitude_law() -> StraightMagnitudeLaw:
    return StraightMagnitudeLaw(
        slope=0.2, intercept=-3.0,
        mag_bright=14.0, mag_faint=29.0,
        fit_bright=18.0, fit_faint=27.0,
        covariance=((1e-4, 0.0), (0.0, 1e-3)),
        r_squared=0.999, rms_log10_density=0.01,
        source="fixture",
    )


def current_radius_law() -> ConditionalRadiusLaw:
    return ConditionalRadiusLaw(
        version=RADIUS_MODEL_VERSION,
        pivot_mag=23.0,
        intercept_log10_arcsec=-0.4,
        slope_log10_arcsec_per_mag=-0.08,
        scatter_dex=0.18,
        log_radius_min=np.log10(0.03),
        log_radius_max=np.log10(10.0),
        fitted_rows=1000,
        clipped_rows=0,
        weighted_rows=800.0,
        residual_rms_dex=0.18,
        r_squared=0.3,
        covariance=((1e-4, 0.0), (0.0, 1e-5)),
        selection="fixture",
        fit_min_selected_per_magnitude_bin=20,
        fit_effective_weight_cap=1000.0,
        fit_faint_magnitude=25.5,
    )


def current_magnitude_law() -> ContinuousBrightBridgeFaintCappedMagnitudeLaw:
    return ContinuousBrightBridgeFaintCappedMagnitudeLaw(
        straight_law=magnitude_law(),
        bright_slopes=(0.8, 0.3, 0.5),
        bright_join_magnitudes=BRIGHT_BRIDGE_JOIN_MAGNITUDES,
        density_cap_arcmin2_mag=TEST_DENSITY_CAP_ARCMIN2_MAG,
    )


def current_color_sfr_model(n_rows: int = 12) -> dict:
    """A hand-built single-leaf forest over deterministic fixture rows."""
    ratio = np.column_stack((
        np.linspace(1.0, 1.5, n_rows),
        np.linspace(1.2, 1.7, n_rows),
        np.linspace(1.4, 1.9, n_rows),
    ))
    ratio_var = np.full((n_rows, 3), 1e-10)
    log_sfr = np.linspace(-1.0, 1.5, n_rows)
    weight = np.ones(n_rows)
    sfr_rank = weighted_mid_quantiles(log_sfr, weight)
    sfr_valid = np.ones(n_rows, dtype=np.uint8)
    sfr_class = (np.arange(n_rows) % 2).astype(np.uint8)
    rows: dict = {}
    for name, values, dtype in (
        ("ratio", ratio, "<f4"),
        ("ratio_var", ratio_var, "<f4"),
        ("log_sfr", log_sfr, "<f4"),
        ("weight", weight, "<f4"),
        ("sfr_rank", sfr_rank, "<f4"),
        ("sfr_valid", sfr_valid, "|u1"),
        ("sfr_class", sfr_class, "|u1"),
        ("vis_snr", np.full(n_rows, 50.0), "<f4"),
    ):
        rows[f"{name}_zlib_base64"] = encode_array(values, dtype)
        rows[f"{name}_sha256"] = array_sha256(values, dtype)
    tree = {
        "node_count": 1,
        "feature_zlib_base64": encode_array(np.asarray([-2]), "<i4"),
        "threshold_zlib_base64": encode_array(np.asarray([-2.0]), "<f8"),
        "children_left_zlib_base64": encode_array(np.asarray([-1]), "<i4"),
        "children_right_zlib_base64": encode_array(np.asarray([-1]), "<i4"),
        "row_order_zlib_base64": encode_array(np.arange(n_rows), "<i4"),
        "node_row_start_zlib_base64": encode_array(
            np.asarray([0, n_rows]), "<i4",
        ),
    }
    return {
        "version": COLOR_SFR_MODEL_VERSION,
        "kind": COLOR_SFR_MODEL_KIND,
        "row_count": n_rows,
        "tree_count": 1,
        "ratio_floor": 1e-4,
        "selection": "fixture colour+SFR rows",
        "weight_policy": "fixture",
        "catalog_version": 7,
        "catalog_sha256": "e" * 64,
        "sklearn_version": "fixture",
        "tree_sha256": "f" * 64,
        "calibration_fingerprint": "c" * 64,
        "re_imputation": {
            "pivot_mag": 23.0,
            "intercept_log10_arcsec": -0.4,
            "slope_log10_arcsec_per_mag": -0.08,
        },
        "rows": rows,
        "trees": [tree],
    }


def active_payload() -> dict:
    fitted_mag = magnitude_law()
    mag = current_magnitude_law()
    plot_x = [14.0, mag.break_magnitude, 29.0]
    return {
        "version": JOINT_EUCLID_GALAXY_VERSION,
        "kind": JOINT_EUCLID_GALAXY_KIND,
        "valid": True,
        "active": True,
        "fingerprint": "b" * 64,
        "fitted_magnitude_law": fitted_mag.to_payload(),
        "magnitude_law": mag.to_payload(),
        "radius_law": current_radius_law().to_payload(),
        "aperture_fwhm_distribution": {
            "version": 1,
            "magnitude_edges": [14.0, 29.0],
            "fwhm_edges_arcsec": [0.5, 1.0, 1.5, 3.0],
            "probability": [[0.0, 1.0, 0.0]],
            "source_magnitude_bin": [0],
            "selection": "fixture MER photometric FWHM",
            "out_of_support_policy": "nearest_observed_magnitude_bin",
        },
        "color_sfr_model": current_color_sfr_model(),
        "magnitude_plot": {
            "law": {"x": [14.0, 29.0], "density": [0.1, 100.0]},
            "generation_law": {
                "x": plot_x,
                "density": mag.density(plot_x).tolist(),
            },
        },
        "plots": {
            "radius": {
                "x": [-1.0, 0.0],
                "density": [1.0, 1.0],
                "q1_weighted_density": [1.0, 1.0],
                "observed_density": [1.0, 1.0],
            },
            "conditional_radius": {
                "magnitude": [14.0, 29.0],
                "model_mean_log10_arcsec": [0.32, -0.88],
            },
            "conditional_aperture_fwhm": {
                "magnitude": [14.0, 29.0],
                "model_mean_arcsec": [1.25, 1.25],
            },
            "conditional_colors": {
                "magnitude": [14.0, 29.0],
                "model_mean_vis_minus_y": [0.3, 0.5],
            },
        },
        "generation": {
            "surface_density_arcmin2": mag.integrated_density(),
            "differential_density_cap_arcmin2_mag": (
                TEST_DENSITY_CAP_ARCMIN2_MAG
            ),
            "break_magnitude": mag.break_magnitude,
            "fitted_surface_density_arcmin2": (
                fitted_mag.integrated_density()
            ),
            "vis_magnitude_min": mag.mag_bright,
            "vis_magnitude_max": mag.mag_faint,
            "fitted_vis_magnitude_max": fitted_mag.mag_faint,
            "faint_end_policy": "cap_differential_counts_after_break",
        },
    }

@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pivot_mag", float("nan")),
        ("pivot_mag", float("inf")),
        ("log_radius_min", float("-inf")),
        ("log_radius_max", float("inf")),
    ],
)
def test_radius_law_rejects_nonfinite_geometry(field, value):
    payload = current_radius_law().to_payload()
    payload[field] = value

    with pytest.raises(ValueError, match="radius law is invalid"):
        ConditionalRadiusLaw.from_payload(payload)


@pytest.mark.parametrize(
    "covariance",
    [
        ((1e-4, 0.0), (0.0, float("nan"))),
        ((1e-4, 0.0, 0.0), (0.0, 1e-5, 0.0)),
    ],
)
def test_radius_law_rejects_malformed_covariance(covariance):
    payload = current_radius_law().to_payload()
    payload["covariance"] = covariance

    with pytest.raises(ValueError, match="radius law is invalid"):
        ConditionalRadiusLaw.from_payload(payload)


def test_joint_grid_integrates_to_current_brightness_density():
    mag = current_magnitude_law()
    grid = joint_density_grid(mag, current_radius_law())

    assert np.sum(grid["density"]) == pytest.approx(
        mag.integrated_density(), rel=2e-3,
    )


def test_linear_binned_radius_fit_has_no_bright_break_or_generated_tail():
    magnitude_edges = np.linspace(14.0, 28.0, 141)
    radius_edges = np.linspace(np.log10(0.03), np.log10(10.0), 51)
    magnitude = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    expected_intercept, expected_slope, expected_scatter = -0.42, -0.09, 0.17
    mean = expected_intercept + expected_slope * (magnitude - 23.0)
    upper = (radius_edges[None, 1:] - mean[:, None]) / expected_scatter
    lower = (radius_edges[None, :-1] - mean[:, None]) / expected_scatter
    probability = ndtr(upper) - ndtr(lower)
    probability /= np.sum(probability, axis=1, keepdims=True)
    expected = 800.0 * probability
    selected = np.rint(1000.0 * probability)

    law = fit_linear_conditional_radius_law_from_binned_counts(
        magnitude_edges,
        radius_edges,
        selected,
        expected,
    )

    assert law.version == RADIUS_MODEL_VERSION
    assert law.intercept_log10_arcsec == pytest.approx(
        expected_intercept, abs=2e-3,
    )
    assert law.slope_log10_arcsec_per_mag == pytest.approx(
        expected_slope, abs=2e-3,
    )
    assert law.scatter_dex == pytest.approx(expected_scatter, abs=2e-3)
    assert law.mean([15.0, 23.0, 27.0]) == pytest.approx(
        expected_intercept
        + expected_slope * (np.asarray([15.0, 23.0, 27.0]) - 23.0),
        abs=2e-3,
    )


def test_prior_draws_radius_first_then_brightness_conditioned_on_radius():
    prior = JointGalaxyPopulationPrior(active_payload())
    rng = np.random.default_rng(14)
    geometry = prior.sample_geometry(rng)
    draw = prior.complete_draw(
        geometry,
        rng,
        color_rng=np.random.default_rng(91),
    )
    aperture_fwhm = prior.sample_aperture_fwhm(
        rng, magnitude=draw.target_vis_mag,
    )

    assert 0.03 <= geometry.re_arcsec < 10.0
    assert 14.0 <= draw.target_vis_mag < prior.magnitude_law.mag_faint
    assert draw.target_vis_flux_e > 0.0
    assert np.isnan(draw.z)
    assert draw.ratio_y > 0.0
    assert np.isfinite(
        [draw.vis_minus_y, draw.y_minus_j, draw.j_minus_h]
    ).all()
    assert 0.0 < draw.sfr_rank < 1.0
    assert draw.sfr_class in ("quenched", "star_forming")
    assert draw.re_arcsec == geometry.re_arcsec
    assert draw.physical_model_fingerprint == "c" * 64
    assert 1.0 <= aperture_fwhm < 1.5
    assert prior.morphology_mode == "balanced_random_tng_atlas"
    assert isinstance(
        prior.magnitude_law,
        ContinuousBrightBridgeFaintCappedMagnitudeLaw,
    )
    assert prior.radius_law.version == RADIUS_MODEL_VERSION
    assert prior.surface_density_arcmin2 == pytest.approx(
        current_magnitude_law().integrated_density()
    )


def test_color_draw_does_not_advance_brightness_rng():
    prior = JointGalaxyPopulationPrior(active_payload())
    actual_rng = np.random.default_rng(2026)
    expected_rng = np.random.default_rng(2026)
    actual_geometry = prior.sample_geometry(actual_rng)
    expected_geometry = prior.sample_geometry(expected_rng)

    draw = prior.complete_draw(
        actual_geometry,
        actual_rng,
        color_rng=np.random.default_rng(404),
    )
    expected_magnitude, expected_flux = prior.sample_brightness(
        expected_rng, radius_arcsec=expected_geometry.re_arcsec,
    )

    assert draw.target_vis_mag == expected_magnitude
    assert draw.target_vis_flux_e == expected_flux
    assert prior.sample_aperture_fwhm(
        actual_rng, magnitude=draw.target_vis_mag,
    ) == prior.sample_aperture_fwhm(
        expected_rng, magnitude=expected_magnitude,
    )


def test_simulator_rejects_density_above_activated_magnitude_law():
    prior = JointGalaxyPopulationPrior(active_payload())
    with pytest.raises(ValueError, match="magnitude-law population limit"):
        SkySimulator(
            prior,
            SkySimulatorConfig(
                galaxy_density_arcmin2=prior.surface_density_arcmin2 + 0.1,
                star_density_arcmin2=0.0,
                lens_density_arcmin2=0.0,
            ),
        )


def test_simulator_accepts_density_equal_to_activated_magnitude_law(
    monkeypatch,
):
    import euclid_polish.sky.generation.sky_simulator as module

    galaxy = TNGGalaxy(Path("o"), "1")
    atlas = TNGAtlas(
        root=Path("o"),
        galaxies=(galaxy,),
        properties=TNGPropertyCatalog({}, (None, 0, 0)),
        radii=TNGRadiusManifest(
            {("1", orientation): 20.0 for orientation in range(1, 6)},
            "r" * 64,
        ),
    )
    monkeypatch.setattr(
        module.TNGAtlas,
        "open",
        classmethod(lambda cls, *args, **kwargs: atlas),
    )
    prior = JointGalaxyPopulationPrior(active_payload())

    SkySimulator(
        prior,
        SkySimulatorConfig(
            galaxy_density_arcmin2=prior.surface_density_arcmin2,
            star_density_arcmin2=0.0,
            lens_density_arcmin2=0.0,
        ),
    )


def test_staged_generator_draws_colors_before_the_sfr_matched_donor():
    prior = JointGalaxyPopulationPrior(active_payload())
    events = []
    original_brightness = prior.sample_brightness

    def sample_brightness(rng, *, radius_arcsec=None):
        events.append("brightness")
        return original_brightness(rng, radius_arcsec=radius_arcsec)

    prior.sample_brightness = sample_brightness
    original_colors = prior.sample_colors_sfr

    def sample_colors_sfr(rng, *, magnitude, re_arcsec):
        events.append("colors")
        return original_colors(
            rng, magnitude=magnitude, re_arcsec=re_arcsec,
        )

    prior.sample_colors_sfr = sample_colors_sfr
    galaxy = TNGGalaxy(Path("atlas"), "42")
    view = object()

    def pick_donor(_rng, *, sfr_rank, target_re_arcsec, commit):
        assert 0.0 <= sfr_rank <= 1.0
        assert target_re_arcsec > 0.0
        assert commit
        events.append("donor")
        return SimpleNamespace(galaxy=galaxy)

    donors = SimpleNamespace(
        atlas=SimpleNamespace(eligible_views=lambda *_args, **_kwargs: (view,)),
        pick_by_sfr_rank=pick_donor,
    )

    class StopAfterBrightness(Exception):
        pass

    class Renderer:
        def render_observed_radius(self, *_args, **_kwargs):
            events.append("render")
            return object()

        def render_observed_radius_at_redshift(self, *_args, **_kwargs):
            raise AssertionError("staged fields must not draw redshifts")

        def apply_redshift_photometry(self, *_args, **_kwargs):
            raise AssertionError("staged fields must not drift bands")

        def normalize_vis_2fwhm(self, *_args, psf_fwhm_arcsec, **_kwargs):
            assert 1.0 <= psf_fwhm_arcsec < 1.5
            events.append("aperture")
            raise StopAfterBrightness

    galaxies = TNGGalaxies(prior, donors, Renderer(), FieldGeometry(side=8, pixel_scale=0.05, padding=0))
    with pytest.raises(StopAfterBrightness):
        galaxies.generate(np.random.default_rng(19))

    assert events == [
        "brightness", "colors", "donor", "render", "aperture",
    ]


def test_old_cosmos_joint_artifacts_fail_closed():
    payload = active_payload()
    payload.update({"version": 3, "kind": "joint_analytical_tng_draw"})

    with pytest.raises(ValueError, match="current version"):
        JointGalaxyPopulationPrior(payload)


def test_hard_truncation_version_six_artifacts_fail_closed():
    payload = active_payload()
    payload["version"] = 6

    with pytest.raises(ValueError, match="current version"):
        JointGalaxyPopulationPrior(payload)


def test_joint_prior_rejects_shifted_current_bright_joins():
    payload = active_payload()
    shifted = ContinuousBrightBridgeFaintCappedMagnitudeLaw(
        straight_law=magnitude_law(),
        bright_slopes=(0.8, 0.3, 0.5),
        bright_join_magnitudes=(16.5, 19.1, 20.8),
        density_cap_arcmin2_mag=TEST_DENSITY_CAP_ARCMIN2_MAG,
    )
    payload["magnitude_law"] = shifted.to_payload()
    payload["generation"]["surface_density_arcmin2"] = (
        shifted.integrated_density()
    )

    with pytest.raises(ValueError, match="brightness contract"):
        JointGalaxyPopulationPrior(payload)


def test_euclid_candidate_activates_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path))
    payload = active_payload()
    payload["active"] = False
    path = joint_galaxy_candidate_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload))
    updates = []
    monkeypatch.setattr(
        "euclid_polish_lab.web.job_config.update", lambda patch: updates.append(patch),
    )

    active = activate_joint_galaxy_candidate()

    assert active["active"] is True
    assert active_joint_galaxy_path().is_file()
    assert updates == [{
        "galaxy_density_arcmin2": pytest.approx(
            current_magnitude_law().integrated_density(),
        ),
    }]


def test_candidate_fit_adds_color_sfr_model_without_changing_vis_radius_model(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path))
    from euclid_polish_lab.population.census.files import euclid_catalog_path
    from euclid_polish_lab.population.survey.galaxy_counts import (
        q1_galaxy_counts_path,
        q1_galaxy_fit_path,
    )
    from euclid_polish_lab.population.survey.galaxy_sizes import (
        q1_galaxy_radius_statistics_path,
    )

    for path in (
        q1_galaxy_counts_path(), q1_galaxy_fit_path(),
        q1_galaxy_radius_statistics_path(),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    color_rows = synthetic_color_rows(n_rows=240)
    euclid_catalog_path().parent.mkdir(parents=True, exist_ok=True)
    catalog_path, meta_path = write_color_fixture_catalog(
        euclid_catalog_path().parent, color_rows,
    )
    assert catalog_path == euclid_catalog_path()
    meta = json.loads(meta_path.read_text())
    meta["cones"] = [{"ra": 1.0, "dec": 2.0}]
    meta_path.write_text(json.dumps(meta))
    magnitude_edges = np.linspace(14.0, 28.0, 141)
    magnitude = 0.5 * (magnitude_edges[:-1] + magnitude_edges[1:])
    radius_edges = np.geomspace(0.03, 10.0, 31)
    log_radius_edges = np.log10(radius_edges)
    mean_log10 = -0.4 - 0.06 * (magnitude - 23.0)
    upper = (log_radius_edges[None, 1:] - mean_log10[:, None]) / 0.12
    lower = (log_radius_edges[None, :-1] - mean_log10[:, None]) / 0.12
    probability = ndtr(upper) - ndtr(lower)
    probability /= np.sum(probability, axis=1, keepdims=True)
    expected_grid = 80.0 * probability
    selected_grid = np.rint(100.0 * probability)
    magnitude_bins = [
        {
            "mag_lo": float(value - 0.05), "mag_hi": float(value + 0.05),
            "selected_radii": int(np.sum(selected_grid[index])),
            "expected_radii": float(np.sum(expected_grid[index])),
        }
        for index, value in enumerate(magnitude)
    ]
    joint_bins = [
        {
            "magnitude_bin": mag_index,
            "radius_bin": radius_index,
            "selected_radii": int(selected_grid[mag_index, radius_index]),
            "expected_radii": float(expected_grid[mag_index, radius_index]),
        }
        for mag_index in range(expected_grid.shape[0])
        for radius_index in range(expected_grid.shape[1])
        if expected_grid[mag_index, radius_index] > 0.0
    ]
    radius_bins = [
        {
            "density_arcmin2_dex": float(index + 1),
            "expected_radii": float(np.sum(expected_grid[:, index])),
        }
        for index in range(30)
    ]
    fwhm_edges = np.asarray([0.5, 1.0, 1.5, 2.0, 3.0])
    magnitude_fwhm_bins = [
        {
            "magnitude_bin": mag_index,
            "fwhm_bin": 1 + (mag_index % 2),
            "selected_fwhm": 100,
            "expected_fwhm": 80.0,
        }
        for mag_index in range(magnitude.size)
    ]
    fwhm_bins = [
        {
            "fwhm_lo_arcsec": float(lo),
            "fwhm_hi_arcsec": float(hi),
            "selected_fwhm": 100,
            "expected_fwhm": 80.0,
        }
        for lo, hi in zip(fwhm_edges[:-1], fwhm_edges[1:], strict=True)
    ]
    bright_count_law = current_magnitude_law()
    bright_edges = np.linspace(14.0, 28.0, 141)
    bright_count_bins = []
    for mag_lo, mag_hi in zip(bright_edges[:-1], bright_edges[1:], strict=True):
        mass = 0.0
        for bright, faint, slope, intercept in (
            bright_count_law._line_components()
        ):
            overlap_bright = max(float(mag_lo), bright)
            overlap_faint = min(float(mag_hi), faint)
            if overlap_faint > overlap_bright:
                mass += bright_count_law._line_integral(
                    slope,
                    intercept,
                    overlap_bright,
                    overlap_faint,
                )
        flat_bright = max(
            float(mag_lo), bright_count_law.break_magnitude,
        )
        flat_faint = min(float(mag_hi), bright_count_law.mag_faint)
        if flat_faint > flat_bright:
            mass += (
                bright_count_law.density_cap_arcmin2_mag
                * (flat_faint - flat_bright)
            )
        bright_count_bins.append({
            "mag_lo": float(mag_lo),
            "mag_hi": float(mag_hi),
            "density_arcmin2_mag": float(mass / (mag_hi - mag_lo)),
            "expected_galaxies": float(100.0 * mass),
        })
    monkeypatch.setattr(
        "euclid_polish_lab.population.survey.galaxy_counts."
        "read_q1_galaxy_aperture_fit",
        lambda: {"apertures": {"f2": {
            "law": magnitude_law().to_payload(),
            "x": [14.0, 21.5, 29.0],
            "density": [0.1, 3.0, 100.0],
            "fit_bin_start": 59,
        }}},
    )
    monkeypatch.setattr(
        "euclid_polish_lab.population.survey.galaxy_counts."
        "read_q1_galaxy_aperture_counts",
        lambda: {
            "complete": True,
            "faint": 28.0,
            "footprint_area_arcmin2": 100.0,
            "apertures": {"f2": {"bins": bright_count_bins}},
        },
    )
    monkeypatch.setattr(
        "euclid_polish_lab.population.survey.galaxy_sizes."
        "read_q1_galaxy_radius_statistics",
        lambda: {
            "complete": True,
            "footprint_area_arcmin2": 100.0,
            "magnitude_edges": magnitude_edges.tolist(),
            "magnitude_bins": magnitude_bins,
            "joint_bins": joint_bins,
            "magnitude_fwhm_bins": magnitude_fwhm_bins,
            "radius_bins": radius_bins,
            "radius_edges_arcsec": radius_edges.tolist(),
            "fwhm_bins": fwhm_bins,
            "fwhm_edges_arcsec": fwhm_edges.tolist(),
            "selection": "fixture circularized morphology-quality selection",
            "fwhm_selection": "0.5 <= MER FWHM < 3 arcsec",
            "acquisition": "fixture grouped aggregate",
        },
    )

    payload = fit_euclid_joint_galaxy_candidate()
    reweighted = euclid_joint_galaxy_payload(color_noise_removal="measured_colors", faint_colors="at_limit")

    assert payload["generation"]["color_deconvolution"] == (
        "analytic_neighborhood_single_gaussian_extreme_deconvolution")
    assert reweighted["generation"]["color_deconvolution"] == (
        "measured_neighborhood_colors_with_maximum_likelihood_weights")
    assert reweighted["color_sfr_model"]["version"] == 3
    assert "take the colours at that magnitude" in reweighted["provenance"]["colors"]
    assert "at that magnitude" not in payload["provenance"]["colors"]
    assert reweighted["magnitude_law"] == payload["magnitude_law"]
    assert payload["version"] == JOINT_EUCLID_GALAXY_VERSION
    assert payload["provenance"]["cosmos_used"] is False
    assert payload["provenance"]["random_cones_used"] is True
    assert payload["provenance"]["object_catalog_used"] is True
    assert "redshift_distribution" not in payload
    color_model = payload["color_sfr_model"]
    assert color_model["version"] == COLOR_SFR_MODEL_VERSION
    assert color_model["catalog_version"] == 7
    assert len(color_model["calibration_fingerprint"]) == 64
    sampler = ConditionalColorSFRSampler(color_model)
    assert sampler.row_count == len(color_rows)
    draw = sampler.sample(22.0, 0.3, np.random.default_rng(3))
    assert draw.ratio_y > 0.0 and 0.0 < draw.sfr_rank < 1.0
    assert payload["generation"]["redshift_sampling"] == (
        "none_redshift_enters_implicitly_through_empirical_colors"
    )
    assert payload["generation"]["color_sampling"] == (
        "empirical_forest_row_resampling_given_vis_2fwhm_and_re"
    )
    assert payload["generation"]["morphology_assignment"] == (
        "sfr_rank_matched_tng_atlas"
    )
    colors_plot = payload["plots"]["conditional_colors"]
    assert len(colors_plot["magnitude"]) == len(
        colors_plot["model_mean_vis_minus_y"]
    )
    assert payload["provenance"]["color_selected_rows"] == len(color_rows)
    assert payload["provenance"]["color_sfr_valid_weight_fraction"] == (
        pytest.approx(1.0)
    )
    assert payload["provenance"]["color_calibration_fingerprint"] == (
        color_model["calibration_fingerprint"]
    )
    assert payload["radius_law"]["slope_log10_arcsec_per_mag"] == pytest.approx(
        -0.06, abs=0.01,
    )
    assert payload["radius_law"]["version"] == RADIUS_MODEL_VERSION
    assert payload["aperture_fwhm_distribution"]["version"] == 1
    assert payload["plots"]["conditional_aperture_fwhm"][
        "model_mean_arcsec"
    ]
    assert payload["plots"]["radius"]["observed_density"]
    assert payload["plots"]["radius"]["q1_weighted_density"]
    assert "circularized" in (
        payload["plots"]["radius"]["model_semantics"]
    )
    assert payload["plots"]["conditional_radius"]["model_mean_log10_arcsec"]
    assert payload["magnitude_plot"]["extrapolated_interval"] == [28.0, 29.0]
    assert payload["generation"]["differential_density_cap_arcmin2_mag"] == (
        pytest.approx(TEST_DENSITY_CAP_ARCMIN2_MAG)
    )
    assert payload["generation"]["differential_density_cap_source"] == (
        "maximum_observed_q1_vis_2fwhm_differential_density"
    )
    assert payload["magnitude_plot"]["observed_support"][
        "peak_differential_density_arcmin2_mag"
    ] == pytest.approx(TEST_DENSITY_CAP_ARCMIN2_MAG)
    assert payload["generation"]["vis_magnitude_max"] == 29.0
    assert 14.0 < payload["generation"]["break_magnitude"] < 29.0
    assert payload["magnitude_plot"]["generation_interval"] == [14.0, 29.0]
    assert payload["magnitude_plot"]["continuous_bright_interval"][0] == 14.0
    assert payload["magnitude_plot"]["continuous_bright_interval"][1] == (
        pytest.approx(BRIGHT_BRIDGE_JOIN_MAGNITUDES[-1])
    )
    fitted_bright_bins = [
        item for item in bright_count_bins
        if item["mag_lo"] < BRIGHT_BRIDGE_JOIN_MAGNITUDES[-1] - 1e-10
    ]
    assert payload["magnitude_plot"]["bright_fit_diagnostics"] == {
        "bright_fit_bin_count": len(fitted_bright_bins),
        "bright_fit_zero_bin_count": 0,
        "bright_fit_expected_galaxies": pytest.approx(sum(
            item["expected_galaxies"] for item in fitted_bright_bins
        )),
        "bright_fit_poisson_deviance": pytest.approx(0.0, abs=1e-5),
        "bright_fit_deviance_per_bin": pytest.approx(0.0, abs=1e-7),
        "bright_fit_parameter_count": 3,
        "bright_bridge_join_magnitudes": list(
            BRIGHT_BRIDGE_JOIN_MAGNITUDES
        ),
        "bright_bridge_slopes": pytest.approx(
            bright_count_law.bright_slopes, abs=1e-5,
        ),
    }
    assert payload["magnitude_law"]["kind"] == (
        "continuous_three_slope_bright_bridge_main_flat_faint_counts"
    )
    assert payload["generation"]["faint_radius_policy"] == (
        "straight_truncated_gaussian_at_all_magnitudes_no_tail"
    )
    generated_density = payload["magnitude_plot"]["generation_law"]["density"]
    assert generated_density[-1] == pytest.approx(
        TEST_DENSITY_CAP_ARCMIN2_MAG
    )
    assert generated_density[-20:] == pytest.approx(
        [TEST_DENSITY_CAP_ARCMIN2_MAG] * 20
    )
    assert "model" not in payload
    assert "color_sfr_model" in payload
