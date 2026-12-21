"""Every shipped galaxy population renders through ``SkySimulator`` (fake TNG atlas)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.sky.generation.cosmos_tng_prior import CosmosTngDraw, JointGalaxyPopulationPrior
from euclid_polish.sky.generation.phz_galaxy_prior import (
    build_phz_galaxy_population_payload,
    population_prior_from_payload,
)
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.generation.source_catalog import _galaxy_row
from euclid_polish.tng.radius_manifest import build_manifest
from euclid_polish_lab.sky.generation.cosmos_f814w_prior import CosmosTngPrior, F814WToVisTransfer
from tests.test_cosmos_tng_prior import _write_prior
from tests.test_euclid_galaxy_prior import active_payload
from tests.test_phz_galaxy_prior import _tiny_cache
from tests.test_sky_simulator import _write_fake_tng_galaxy


def _joint_prior(_tmp_path):
    return JointGalaxyPopulationPrior(active_payload())


def _phz_prior(tmp_path):
    return population_prior_from_payload(
        build_phz_galaxy_population_payload(*_tiny_cache(tmp_path)))


def _cosmos_prior(tmp_path):
    path = tmp_path / "cosmos.npz"
    _write_prior(path)
    return CosmosTngPrior(path, photometric_transfer=F814WToVisTransfer(source="test"))


PRIORS = {"joint": _joint_prior, "phz": _phz_prior, "cosmos": _cosmos_prior}


def _simulator(tmp_path, prior) -> SkySimulator:
    tng = str(tmp_path / "tng")
    _write_fake_tng_galaxy(tng, "111")
    properties = tmp_path / "tng_properties.csv"
    properties.write_text("id,sfr,mass_stars,m_halo,reff\n111,1,1e10,1e12,2\n")
    manifest = tmp_path / "tng_radius_manifest.json"
    build_manifest(tng, properties_path=str(properties), output_path=str(manifest))
    return SkySimulator(prior, SkySimulatorConfig(
        image_size=64,
        pixel_scale=Config.DEFAULT_PIXEL_SCALE,
        galaxy_density_arcmin2=0.25,
        star_density_arcmin2=0.0,
        lens_density_arcmin2=0.0,
        tng_galaxy_dir=tng,
        tng_properties_csv=str(properties),
        tng_radius_manifest_path=str(manifest),
        strict_population_artifacts=True,
    ))


@pytest.mark.parametrize("name", PRIORS)
def test_every_prior_renders_a_galaxy(tmp_path, name):
    simulator = _simulator(tmp_path, PRIORS[name](tmp_path))

    image, meta = simulator.simulate_field(
        np.random.default_rng(5), n_galaxies=2, n_stars=0, n_lenses=0)

    assert len(meta["galaxies"]) == 2
    assert np.asarray(image.data)[..., 0].sum() > 0.0
    for record in meta["galaxies"]:
        assert all(flux > 0.0 for flux in record["flux_e_per_band"])
        # Only the joint prior draws colors; the others keep the TNG ones.
        assert math.isfinite(record["target_ratio_y"]) == (name == "joint")
        row = _galaxy_row(0, record)
        assert float(row["flux_vis_e"]) == pytest.approx(record["flux_e_per_band"][0], rel=1e-3)


def test_phz_draw_is_a_galaxy_draw_without_colors(tmp_path):
    draw = _phz_prior(tmp_path).sample(np.random.default_rng(0))

    assert isinstance(draw, CosmosTngDraw)
    assert draw.activity_class == "unconditioned"
    assert math.isnan(draw.ratio_y) and draw.sfr_class == "unknown"
