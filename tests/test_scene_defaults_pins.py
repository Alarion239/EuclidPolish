"""The scene, lens and TNG defaults, the TNG renderer's identity and the TNG switches, pinned to their values.

Each number here was recorded before these defaults moved to their homes; the same seed must give the same
scene, so none may change.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.sky.generation import lens_population
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.tng import renderer
from euclid_polish.tng.redshift import (
    band_drift_factors,
    comoving_distance_mpc,
    compactness_factor,
    rebin_factor_for_redshift,
    sigma_v_from_stellar_mass,
)
from euclid_polish.tng.renderer import TNGRenderer
from tests._homes import same

REPO = Path(__file__).resolve().parents[1]

MASKED_FINGERPRINT = "c902961f8ef2c51ef9fb8d02b689fd14e0ed7e8a50a94cb34a8852edfaeff18a"
WHOLE_FRAME_FINGERPRINT = "bed62484a5a82afb44bd6c461be938c8bf4fcf45549d16a5a5c4d8a06991ebe1"


def test_the_renderer_identity_with_and_without_the_star_mask():
    assert renderer.rendering_name(True) == "euclid_sersic_shrink_only_v6"
    assert renderer.rendering_name(False) == "euclid_sersic_shrink_only_v7"
    assert renderer.renderer_fingerprint(True) == MASKED_FINGERPRINT
    assert renderer.renderer_fingerprint(False) == WHOLE_FRAME_FINGERPRINT


_PRINT_SWITCHES = """
import json
from euclid_polish.config import Config
from euclid_polish.tng import renderer
print(json.dumps([renderer.TNG_RADIUS_RENDERING, renderer.TNG_RADIUS_RENDERER_FINGERPRINT,
                  Config.Tng.STAR_MASK, Config.Tng.REQUIRE_DUST_FREE]))
"""


def _in_a_fresh_interpreter(code: str, variables: dict[str, str]) -> object:
    env = {name: value for name, value in os.environ.items() if not name.startswith("EUCLID_POLISH_")}
    done = subprocess.run([sys.executable, "-c", code], env={**env, **variables}, cwd=REPO,
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("word, on", [(None, False), ("1", True), ("", False)])
def test_the_switches_at_import(word, on):
    variables = {} if word is None else {"EUCLID_POLISH_TNG_STAR_MASK": word,
                                         "EUCLID_POLISH_TNG_REQUIRE_DUST_FREE": word}
    assert _in_a_fresh_interpreter(_PRINT_SWITCHES, variables) == [
        renderer.rendering_name(on), MASKED_FINGERPRINT if on else WHOLE_FRAME_FINGERPRINT, on, on]


def test_the_identity_names_follow_the_switch_when_read(monkeypatch):
    monkeypatch.setenv("EUCLID_POLISH_TNG_STAR_MASK", "1")
    identity = (renderer.TNG_RADIUS_RENDERING, renderer.TNG_RADIUS_RENDERER_FINGERPRINT)
    assert identity == (renderer.rendering_name(True), MASKED_FINGERPRINT)
    monkeypatch.setenv("EUCLID_POLISH_TNG_STAR_MASK", "0")
    identity = (renderer.TNG_RADIUS_RENDERING, renderer.TNG_RADIUS_RENDERER_FINGERPRINT)
    assert identity == (renderer.rendering_name(False), WHOLE_FRAME_FINGERPRINT)
    assert not hasattr(renderer, "TNG_RADIUS_NOTHING")


SCENE_DEFAULTS = {
    "image_size": 256, "pixel_scale": 0.05, "galaxy_density_arcmin2": 100.0,
    "galaxy_off_field_padding_hr_pix": 68, "galaxy_thinning_max_density_arcmin2": None,
    "tng_properties_csv": "", "tng_radius_rendering": "euclid_sersic_shrink_only_v7",
    "tng_radius_renderer_fingerprint": WHOLE_FRAME_FINGERPRINT, "strict_population_artifacts": False,
    "star_density_arcmin2": 1.3888888888888888, "star_prior_payload": None, "infield_bright_stars": False,
    "infield_bright_mag_min": 9.0, "lens_density_arcmin2": 16.5, "lens_sigma_v_min_kms": 150.0,
    "lens_sigma_v_max_kms": 350.0, "lens_theta_e_min_re_ratio": 1.2, "lens_require_showable": False,
}


def test_the_scene_defaults(monkeypatch):
    monkeypatch.delenv("EUCLID_POLISH_TNG_STAR_MASK", raising=False)
    fields = asdict(SkySimulatorConfig())
    assert same({name: fields[name] for name in SCENE_DEFAULTS}, SCENE_DEFAULTS)


_PRINT_SCENE_PATHS = """
import json
from dataclasses import asdict
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
fields = asdict(SkySimulatorConfig())
print(json.dumps([fields["tng_galaxy_dir"], fields["tng_radius_manifest_path"]]))
"""


def test_the_scene_paths_follow_the_data_folder():
    assert _in_a_fresh_interpreter(_PRINT_SCENE_PATHS, {"EUCLID_POLISH_DATA_DIR": "/pinned/data"}) == [
        "/pinned/data/tng_skirt", "/pinned/data/_tng_infographics/tng_radius_manifest.json"]


def test_the_redshift_model_at_its_defaults():
    assert comoving_distance_mpc(1.0) == 3303.828846804376
    assert compactness_factor(1.5) == 3.25
    assert rebin_factor_for_redshift(0.7) == 3.572943836526635
    factors, meta = band_drift_factors((1.0, 1.4, 1.7, 2.0), 1.2, np.random.default_rng(7))
    assert factors.tolist() == [0.04940774845056949, 0.04941845126355483, 0.04927227022946436,
                                0.05176228196045117]
    assert meta == {"drift_mode": "sed_interp", "drift_eps": 0.0005239962178017703,
                    "dimming": 0.09391435011269719}
    assert sigma_v_from_stellar_mass(3.0e10, np.random.default_rng(3)) == 193.655890038185
    assert sigma_v_from_stellar_mass(3.0e10) == 139.3690603871898


def test_the_lens_geometry_at_its_defaults():
    params = lens_population.sample_lens_geometry(np.random.default_rng(11), 250.0)
    assert params == lens_population.LensParams(
        z_lens=0.3285702027691996, z_source=2.0622115340774463, theta_E_arcsec=1.3582290089901374,
        lens_q=0.7706742609305108, lens_pa_rad=0.09012917794007706, shear_gamma1=-0.014898475555322355,
        shear_gamma2=-0.026369209651671263, src_dx_arcsec=0.17297370886478092,
        src_dy_arcsec=0.18367480780484588)


def _defaults(function) -> dict[str, object]:
    return {name: parameter.default for name, parameter in inspect.signature(function).parameters.items()
            if parameter.default is not inspect.Parameter.empty}


@pytest.mark.parametrize("function, expected", [
    (lens_population.render_lens_to_multiband_canvas, {"pixel_scale": 0.05}),
    (TNGRenderer.__init__, {"pixel_scale_arcsec": 0.05, "max_output_side": None,
                            "source_cache_max_bytes": 268435456, "aperture_cache_max_bytes": 16777216,
                            "circular_psf_cache_max_bytes": 16777216}),
    (TNGRenderer.render_physical_at_redshift, {"rng": None, "surface_brightness_cut_mag_arcsec2": 28.0,
                                               "chromatic": True}),
    (TNGRenderer.predict_visible_radius_arcsec, {"surface_brightness_cut_mag_arcsec2": 28.0,
                                                 "chromatic": True}),
])
def test_the_signature_defaults(function, expected):
    found = _defaults(function)
    assert same({name: found[name] for name in expected}, expected)
