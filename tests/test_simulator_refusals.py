"""What the scene generator and the observation model refuse, and what they say."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.sky.generation.cosmos_tng_prior import JointGalaxyPopulationPrior
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from tests.golden.make_forward_golden import star_prior
from tests.golden.make_scene_branches_golden import CatalogPrior, _one_donor_without_a_mass
from tests.golden.make_scene_golden import _atlas
from tests.test_euclid_galaxy_prior import active_payload

NOTHING = {"galaxy_density_arcmin2": 0.0, "star_density_arcmin2": 0.0, "lens_density_arcmin2": 0.0}


@pytest.mark.parametrize(("settings", "message"), [
    ({"image_size": 0}, "image_size must be positive"),
    ({"pixel_scale": 0.0}, "pixel_scale must be positive"),
    ({"star_density_arcmin2": -1.0}, "densities must be non-negative"),
    ({"galaxy_off_field_padding_hr_pix": -1}, "galaxy_off_field_padding_hr_pix must be a non-negative integer"),
    ({"galaxy_off_field_padding_hr_pix": 1.5}, "galaxy_off_field_padding_hr_pix must be a non-negative integer"),
    ({"galaxy_off_field_padding_hr_pix": True}, "galaxy_off_field_padding_hr_pix must be a non-negative integer"),
    ({"galaxy_density_arcmin2": 2.0, "galaxy_thinning_max_density_arcmin2": 1.0},
     "galaxy_thinning_max_density_arcmin2 must be >= galaxy_density_arcmin2"),
    ({"lens_sigma_v_min_kms": 300.0, "lens_sigma_v_max_kms": 200.0},
     "lens_sigma_v_min_kms must be in"),
    ({"lens_theta_e_min_re_ratio": 0.0}, "lens_theta_e_min_re_ratio must be > 0"),
])
def test_settings_of_the_scene(settings, message):
    with pytest.raises(ValueError, match="Invalid generator config: ") as caught:
        SkySimulator(None, SkySimulatorConfig(**{**NOTHING, **settings}))
    assert message in str(caught.value)


def test_a_strict_scene_needs_its_populations():
    with pytest.raises(ValueError, match="requires an active empirical stellar prior"):
        SkySimulator(None, SkySimulatorConfig(
            **{**NOTHING, "star_density_arcmin2": 1.0}, strict_population_artifacts=True))
    with pytest.raises(ValueError, match="requires a galaxy population prior"):
        SkySimulator(None, SkySimulatorConfig(
            **{**NOTHING, "lens_density_arcmin2": 1.0}, strict_population_artifacts=True))


def test_stars_need_a_stellar_prior():
    simulator = SkySimulator(None, SkySimulatorConfig(**NOTHING, image_size=64))
    with pytest.raises(ValueError, match="an active empirical stellar prior is required"):
        simulator.simulate_field(np.random.default_rng(0), n_stars=1)


def test_a_vis_kernel_needs_a_width():
    flat = SimpleNamespace(fwhm_arcsec=0.0, shape=(5, 5))
    with pytest.raises(ValueError, match="VIS PSF set contains a non-positive FWHM"):
        SkySimulator(None, SkySimulatorConfig(**NOTHING), vis_psf_set=SimpleNamespace(psfs=[flat]))


def test_an_atlas_without_files_is_named():
    with pytest.raises(ValueError, match="TNG atlas is not submit-ready"):
        SkySimulator(CatalogPrior(), SkySimulatorConfig(
            **NOTHING, tng_galaxy_dir="nowhere", tng_radius_manifest_path="nowhere/manifest.json"))


def test_a_strict_atlas_needs_every_property():
    with _one_donor_without_a_mass(), pytest.raises(ValueError, match="finite mass_stars and non-negative SFR"):
        SkySimulator(CatalogPrior(), SkySimulatorConfig(
            **NOTHING, strict_population_artifacts=True, **_atlas()[1]))


@pytest.mark.parametrize(("prior", "message"), [
    (CatalogPrior, "TNG morphology quantile transport requires mass and SFR properties"),
    (lambda: JointGalaxyPopulationPrior(active_payload()),
     "SFR-matched TNG donor selection requires complete mass and SFR properties"),
])
def test_matched_donors_need_every_property(prior, message):
    with _one_donor_without_a_mass():
        simulator = SkySimulator(prior(), SkySimulatorConfig(**NOTHING, image_size=64, **_atlas()[1]))
    with pytest.raises(ValueError, match=message):
        simulator.simulate_field(np.random.default_rng(1), n_galaxies=1)


def test_an_atlas_is_opened_only_when_galaxies_or_lenses_need_it():
    assert SkySimulator(None, SkySimulatorConfig(
        **{**NOTHING, "star_density_arcmin2": 1.0}, star_prior_payload=star_prior())).tng_atlas is None


@pytest.mark.parametrize(("settings", "message"), [
    ({"nisp_resample_kernel": "box"}, "nisp_resample_kernel must be 'bilinear' or 'cubic'"),
    ({"hr_pixel_scale": 0.0}, "hr_pixel_scale must be positive"),
    ({"noise_model": "v0"}, "noise_model must be"),
    ({"saturation_mask_prob": 2.0}, r"saturation_mask_prob must be in \[0, 1\]"),
    ({"saturation_mask_prob_bright": -1.0}, r"saturation_mask_prob_bright must be in \[0, 1\]"),
    ({"saturation_mask_ramp_well_ratios": (2.0, 1.0)}, "saturation_mask_ramp_well_ratios must be"),
    ({"distant_star_wing_probability": 2.0}, "distant_star_wing_probability must be in"),
    ({"distant_star_wing_amplitude_sigma_min": 9.0}, "distant-star wing amplitudes must satisfy"),
    ({"distant_star_wing_width_min_lr_pix": 9.0}, "distant-star wing widths must satisfy"),
    ({"distant_star_wing_fade_length_min_lr_pix": 900.0}, "distant-star wing fade lengths must satisfy"),
    ({"bright_star_join_arcsec": (6.0, 5.0)}, "bright_star_join_arcsec must be"),
    ({"bright_star_min_peak_sigma": -1.0}, "bright_star_min_peak_sigma must be >= 0"),
    ({"off_field_stars": True}, "off_field_stars needs bright_star_far_field"),
    ({"off_field_min_peak_sigma": 0.0}, "off_field_min_peak_sigma must be > 0"),
    ({"bright_star_trails": True}, "bright_star_trails needs blank_pixels"),
    ({"noise_region_probability": 2.0}, "probability"),
])
def test_settings_of_the_observation(settings, message):
    with pytest.raises(ValueError, match=message):
        ObservationSimulatorConfig(**settings)
