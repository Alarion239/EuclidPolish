"""The TNG switches are TNGSettings that a scene configuration records, and the scene's data paths are read
when a configuration, catalog or prior is made."""
from __future__ import annotations

import dataclasses
import pickle

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.settings import settings_context
from euclid_polish.sky.generation import cosmos2025
from euclid_polish.sky.generation.cosmos_tng_prior import CosmosTngPrior
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig, default_radius_manifest_path
from euclid_polish.tng import TNGSettings
from euclid_polish.tng.renderer import TNGRenderer, renderer_fingerprint, rendering_name

SWITCHES = ("EUCLID_POLISH_TNG_STAR_MASK", "EUCLID_POLISH_TNG_REQUIRE_DUST_FREE")


@pytest.fixture
def no_switches(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_tng_settings_follow_the_environment_when_asked(no_switches):
    assert TNGSettings.from_environment() == TNGSettings() == TNGSettings(False, False)
    no_switches.setenv("EUCLID_POLISH_TNG_STAR_MASK", "yes")
    assert TNGSettings.from_environment() == TNGSettings(star_mask=True)
    no_switches.setenv("EUCLID_POLISH_TNG_REQUIRE_DUST_FREE", "1")
    assert TNGSettings.from_environment() == TNGSettings(star_mask=True, require_dust_free=True)
    no_switches.setenv("EUCLID_POLISH_TNG_STAR_MASK", "")
    assert TNGSettings.from_environment() == TNGSettings(require_dust_free=True)
    no_switches.setenv("EUCLID_POLISH_TNG_STAR_MASK", "maybe")
    with pytest.raises(ValueError, match="EUCLID_POLISH_TNG_STAR_MASK='maybe' is not a flag"):
        TNGSettings.from_environment()


def test_tng_settings_are_frozen_and_pickle():
    tng = TNGSettings(star_mask=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tng.star_mask = False  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(tng)) == tng


def test_the_switches_are_no_machine_settings():
    unknown = {"tng_star_mask": True}
    with pytest.raises(TypeError, match="unknown setting 'tng_star_mask'"), settings_context(**unknown):
        pass


def asdict_tng(config: SkySimulatorConfig) -> dict:
    return dataclasses.asdict(config)["tng"]


def test_the_scene_config_records_the_switches_and_the_renderer_identity(no_switches):
    assert asdict_tng(SkySimulatorConfig()) == {"star_mask": False, "require_dust_free": False}
    no_switches.setenv("EUCLID_POLISH_TNG_STAR_MASK", "1")
    config = SkySimulatorConfig()
    assert config.tng == TNGSettings(star_mask=True)
    assert asdict_tng(config) == {"star_mask": True, "require_dust_free": False}
    assert config.tng_radius_rendering == rendering_name(True) == "euclid_sersic_shrink_only_v6"
    assert config.tng_radius_renderer_fingerprint == renderer_fingerprint(True)
    whole = SkySimulatorConfig(tng=TNGSettings())                  # an explicit value beats the environment
    assert whole.tng_radius_rendering == rendering_name(False) == "euclid_sersic_shrink_only_v7"
    assert whole.tng_radius_renderer_fingerprint == renderer_fingerprint(False)
    assert pickle.loads(pickle.dumps(whole)).tng == TNGSettings()  # workers get it with the config


def test_the_renderer_takes_its_identity_from_its_settings(no_switches):
    no_switches.setenv("EUCLID_POLISH_TNG_STAR_MASK", "1")
    renderer = TNGRenderer(tng=TNGSettings())
    assert renderer.tng == TNGSettings() and renderer.sources.tng == TNGSettings()
    assert renderer.radius_rendering == rendering_name(False)
    assert renderer.radius_renderer_fingerprint == renderer_fingerprint(False)
    assert TNGRenderer().tng == TNGSettings(star_mask=True)        # none given: the environment


def test_the_scene_paths_are_read_when_the_config_is_made(tmp_path):
    with settings_context(data_dir=tmp_path):
        config = SkySimulatorConfig()
        assert default_radius_manifest_path() == str(tmp_path / "_tng_infographics" / "tng_radius_manifest.json")
    assert config.tng_galaxy_dir == str(tmp_path / "tng_skirt")
    assert config.tng_radius_manifest_path == str(tmp_path / "_tng_infographics" / "tng_radius_manifest.json")
    assert "tng" in dataclasses.asdict(config)
    assert SkySimulatorConfig().tng_galaxy_dir != config.tng_galaxy_dir
    with settings_context(tng_skirt_dir=tmp_path / "atlas"):
        assert SkySimulatorConfig().tng_galaxy_dir == str(tmp_path / "atlas")


def test_the_cosmos2025_catalog_path_is_read_at_the_call(tmp_path, monkeypatch):
    missing = tmp_path / "COSMOS2025" / "cosmos2025.fits"
    with settings_context(data_dir=tmp_path):
        for call in (lambda: cosmos2025.Cosmos2025Catalog(verbose=False), cosmos2025.open_cosmos2025,
                     cosmos2025.ensure_prefiltered_catalog):
            with pytest.raises(FileNotFoundError, match=f"not found at {missing}"):
                call()
    monkeypatch.setattr(Config, "COSMOS2025_CATALOG_PATH", str(tmp_path / "written.fits"))
    with pytest.raises(FileNotFoundError, match="written.fits"):
        cosmos2025.open_cosmos2025()


def test_the_prior_reads_its_photometric_fit_path_when_made(tmp_path, monkeypatch):
    prior = tmp_path / "prior.npz"
    np.savez(prior, catalog_id=np.arange(2), mag_hst_f814w=np.array([21.0, 23.0]), z_phot=np.array([0.3, 0.8]),
             logmass_lephare=np.array([10.5, 10.0]), logssfr_lephare=np.array([-12.0, -10.0]),
             re_combined_arcsec=np.array([0.8, 0.4]), generator_ready=np.array([True, True]))
    fit = tmp_path / "population_comparison" / "cosmos2025" / "joint_population_fit.json"
    with settings_context(data_dir=tmp_path), pytest.raises(ValueError, match=f"transfer: {fit}"):
        CosmosTngPrior(prior)
    monkeypatch.setattr(Config, "JOINT_GALAXY_POPULATION_FIT_PATH", str(tmp_path / "written.json"))
    with pytest.raises(ValueError, match="written.json"):
        CosmosTngPrior(prior)
