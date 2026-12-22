"""The TNG switches are TNGSettings that a scene configuration records, and the scene's data paths are read
when a configuration, catalog or prior is made."""
from __future__ import annotations

import dataclasses
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.settings import settings_context
from euclid_polish.sky.generation import cosmos2025
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig, default_radius_manifest_path
from euclid_polish.sky.generation.sky_simulator import SkySimulator
from euclid_polish.tng import TNGAtlas, TNGSettings, native_sources
from euclid_polish.tng._image import start_view_read
from euclid_polish.tng.radius_manifest import build_manifest
from euclid_polish.tng.renderer import TNGRenderer, renderer_fingerprint, rendering_name
from euclid_polish.tng.types import TNGView
from euclid_polish_lab.sky.generation.cosmos_f814w_prior import CosmosTngPrior
from tests._stand_ins import write_tng_frame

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
    assert asdict_tng(SkySimulatorConfig()) == {"star_mask": False, "require_dust_free": False,
                                                "halflight_radius": "from_first_ring"}
    no_switches.setenv("EUCLID_POLISH_TNG_STAR_MASK", "1")
    config = SkySimulatorConfig()
    assert config.tng == TNGSettings(star_mask=True)
    assert asdict_tng(config) == {"star_mask": True, "require_dust_free": False,
                                  "halflight_radius": "from_first_ring"}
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


# The scene's TNGSettings must reach the pixels and the atlas, not only the attributes that carry them.
REQUIRED = TNGSettings(star_mask=True, require_dust_free=True)


def write_galaxy(root: Path, gid: str, *, twins: bool) -> None:
    """Dusty frames = stars + a flat box of scattered light; the dust-free twins hold the stars alone."""
    folder = root / gid
    folder.mkdir(parents=True)
    yy, xx = np.mgrid[:64, :64]
    r = np.hypot(yy - 32, xx - 32)
    stars = np.where(r < 12, np.exp(-r / 3.0), 0.0)
    for orientation in range(1, 6):
        for b, band in enumerate(("VIS", "Y", "J", "H")):
            write_tng_frame(folder / f"TNG{gid}_O{orientation}_Euclid_{band}.fits", 0.8 * stars * (b + 1) + 1e-3)
            if twins:
                write_tng_frame(folder / f"TNG{gid}_O{orientation}_Euclid_{band}_nodust.fits", stars * (b + 1))
    (folder / Config.Tng.DONE_MARKER).write_text(Config.Tng.DUST_FREE_TAG)   # a finished FASRC download


@pytest.fixture
def atlas(tmp_path, no_switches):
    """Galaxy 42 has dust-free twins, 43 has none; the manifest is measured with REQUIRED."""
    root = tmp_path / "tng_skirt"
    write_galaxy(root, "42", twins=True)
    write_galaxy(root, "43", twins=False)
    measured = {gid: {"fractions": [0.0] * 5} for gid in ("42", "43")}
    (root / Config.Tng.BOX_LIGHT_TABLE).write_text(json.dumps({"galaxies": measured}))
    properties = tmp_path / "properties.csv"
    properties.write_text("id,sfr,mass_stars,m_halo,reff\n42,1,1e10,1e12,2\n43,1,1e10,1e12,2\n")
    manifest = tmp_path / "manifest.json"
    build_manifest(str(root), properties_path=str(properties), output_path=str(manifest), tng=REQUIRED)
    return root, properties, manifest


def test_the_renderer_loads_its_views_with_its_star_mask(tmp_path, no_switches):
    write_galaxy(tmp_path, "42", twins=True)
    asked: list[bool] = []

    def start_read(paths, pool, *, star_mask):
        asked.append(star_mask)
        return start_view_read(paths, pool, star_mask=star_mask)

    no_switches.setattr(native_sources, "start_view_read", start_read)
    view = TNGView(galaxy_dir=tmp_path / "42", subhalo_id="42", orientation=1, native_re_px=5.0)
    masked = view.load_surface_brightness(tng=TNGSettings(star_mask=True)).data
    whole = view.load_surface_brightness(tng=TNGSettings()).data
    assert not np.array_equal(masked, whole)
    for prefetch in (False, True):                       # a read started ahead and one started at the load
        sources = TNGRenderer(tng=TNGSettings(star_mask=True)).sources
        if prefetch:
            sources.prefetch(view)
        np.testing.assert_array_equal(sources.load(view).image.data, masked)
        assert sources.prefetch_hits == int(prefetch)
    assert asked == [True, True]                         # the twins are read with the frames, in the pool


def test_the_atlas_keeps_only_dust_free_galaxies_when_its_settings_require_them(atlas):
    root, properties, manifest = atlas
    opened = TNGAtlas.open(root, properties_path=properties, manifest_path=manifest, tng=REQUIRED)
    assert [galaxy.subhalo_id for galaxy in opened] == ["42"]


def test_the_simulator_hands_its_settings_to_the_renderer_and_the_atlas(atlas):
    root, properties, manifest = atlas
    config = SkySimulatorConfig(
        tng=REQUIRED, tng_galaxy_dir=str(root), tng_properties_csv=str(properties),
        tng_radius_manifest_path=str(manifest), galaxy_density_arcmin2=0.0, star_density_arcmin2=0.0,
        strict_population_artifacts=False)
    simulator = SkySimulator(None, config)
    assert simulator.tng_renderer.tng == REQUIRED and simulator.tng_renderer.sources.tng == REQUIRED
    assert simulator.tng_atlas is not None
    assert [galaxy.subhalo_id for galaxy in simulator.tng_atlas] == ["42"]
