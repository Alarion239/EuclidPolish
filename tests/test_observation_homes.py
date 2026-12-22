"""The defaults of the simulated observation keep their values and types.

They are stored with every record set (``ObservationSimulatorConfig``) or feed random draws (artifact
rates, the noise texture, Sersic sub-pixel sampling), so a changed value or a float that turns into an int
changes pixels or refuses old records. The expected values are JSON in
``tests/fixtures/observation_homes.json``, made with the code before the defaults moved to their homes.
Tuples and dicts are tagged there, because JSON has neither; ints and floats keep their type.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from euclid_polish.forward.artifacts import CosmicRays, HotPixels
from euclid_polish.sky.generation import profiles
from euclid_polish.sky.observation.artifacts import ArtifactConfig
from euclid_polish.sky.observation.bright_star_recipe import bright_star_kwargs
from euclid_polish.sky.observation.field_variations import DepthVariation
from euclid_polish.sky.observation.noise import NoiseTextureJitter
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish.sky.observation.saturation import StarSaturationModel, apply_saturation_masking
from euclid_polish.visualization import color

EXPECTED = json.loads((Path(__file__).parent / "fixtures" / "observation_homes.json").read_text())

#: Pinned outputs of floating-point fits, compared with a tolerance instead of exactly.
APPROXIMATE = frozenset({"color_temperature"})

SERSIC_N = (0.5, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
SERSIC_R_E_PIX = (0.5, 1.9, 2.0, 3.0, 5.9, 6.0, 9.0, 10.0, 20.0)


def tagged(value: Any) -> Any:
    """``value`` as JSON that keeps tuples apart from lists."""
    if isinstance(value, tuple):
        return {"tuple": [tagged(item) for item in value]}
    if isinstance(value, list):
        return [tagged(item) for item in value]
    if isinstance(value, dict):
        return {"dict": [[key, tagged(item)] for key, item in value.items()]}
    return value


def signature_defaults(function: Any) -> dict[str, Any]:
    """Defaults of the keyword parameters of ``function`` that have one."""
    return {name: tagged(parameter.default) for name, parameter in inspect.signature(function).parameters.items()
            if parameter.default is not inspect.Parameter.empty}


def stamp_digest(**kwargs: Any) -> str:
    """Digest of one rendered Sersic profile."""
    return digest(profiles.draw_sersic((48, 48), flux=1000.0, q=0.7, theta_rad=0.4, x0=23.3, y0=24.6, **kwargs))


def color_cube() -> np.ndarray:
    """A small four-band cube in electrons with a different spectrum in every pixel."""
    return np.random.default_rng(7).uniform(10.0, 5000.0, size=(5, 6, 4)).astype(np.float32)


def digest(image: np.ndarray) -> str:
    """SHA-256 of the float64 bytes of ``image``."""
    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.float64).tobytes()).hexdigest()


#: Corrections of the simulation that came after the fixture, each at the value that changes nothing.
#: Records without the field were made that way.
CORRECTIONS_OFF = {
    "lr_pixels": "sum",
    "source_noise": "photon",
    "defect_rates": "nominal",
    "psf_warp_center": "free",
    "psf_negative_pixels": "clip",
}


def recorded_config() -> dict[str, Any]:
    """The default observation settings without the later corrections."""
    return {name: value for name, value in asdict(ObservationSimulatorConfig()).items()
            if name not in CORRECTIONS_OFF}


def actual() -> dict[str, Any]:
    """Everything this file pins, in the form of the fixture."""
    return {
        "ObservationSimulatorConfig": tagged(recorded_config()),
        "ArtifactConfig": tagged(asdict(ArtifactConfig())),
        "NoiseTextureJitter": tagged(asdict(NoiseTextureJitter())),
        "CosmicRays": tagged(asdict(CosmicRays(rate=1e-4))),
        "HotPixels": tagged(asdict(HotPixels(fraction=1e-5))),
        "StarSaturationModel": signature_defaults(StarSaturationModel.__init__),
        "StarSaturationModel_wells": tagged(StarSaturationModel()._well_e),
        "apply_saturation_masking": signature_defaults(apply_saturation_masking),
        "bright_star_kwargs_infield": tagged(bright_star_kwargs("infield")),
        "color": {name: signature_defaults(getattr(color, name))
                  for name in ("calibrate", "calibrated_rgb_panel", "fit_color_temperature", "eye_rgb",
                               "lupton_rgb")},
        "color_solar_balance": {name: color._solar_balance(name) for name in ("VIS", "Y_E", "J_E", "H_E")},
        "color_lupton_rgb": {scheme: digest(color.lupton_rgb(color_cube(), scheme=scheme))
                             for scheme in ("vis_nisp", "nisp_only", "h_y_vis")},
        # Values, not a digest: the fit goes through exp and log, whose last bit differs between machines.
        "color_temperature": color.fit_color_temperature(color.calibrate(color_cube())).tolist(),
        "sersic_csub": [[n, r_e, profiles._default_csub(n, r_e)] for n in SERSIC_N for r_e in SERSIC_R_E_PIX],
        "sersic_stamp_radius": [[n, r_e, profiles._default_stamp_radius(r_e, n)]
                                for n in SERSIC_N for r_e in SERSIC_R_E_PIX],
        "sersic_stamps": {f"n{n}_re{r_e}": stamp_digest(n=n, r_e=r_e)
                          for n, r_e in ((1.0, 4.0), (2.0, 2.5), (4.0, 1.5), (4.0, 6.0))},
    }


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_observation_default_keeps_value_and_type(key):
    if key in APPROXIMATE:
        np.testing.assert_allclose(actual()[key], EXPECTED[key], rtol=1e-9)
        return
    # Comparing the JSON text tells 5 from 5.0 and True from 1.
    assert json.dumps(actual()[key]) == json.dumps(EXPECTED[key])


def test_every_later_correction_is_off_by_default():
    config = asdict(ObservationSimulatorConfig())
    assert {name: config[name] for name in CORRECTIONS_OFF} == CORRECTIONS_OFF


def test_fixture_covers_every_pinned_group():
    assert sorted(actual()) == sorted(EXPECTED)


def test_unknown_rgb_scheme_names_the_known_ones():
    with pytest.raises(ValueError, match="'vis_nisp', 'nisp_only', 'h_y_vis'"):
        color.lupton_rgb(color_cube(), scheme="no_such_scheme")


def test_observation_config_repeats_the_noise_homes():
    """The noise defaults of ObservationSimulatorConfig equal those of NoiseTextureJitter and DepthVariation."""
    config, depth = ObservationSimulatorConfig(), DepthVariation()
    assert config.noise_texture_white_max == NoiseTextureJitter().white_max
    assert (config.noise_global_scale_min, config.noise_global_scale_max) == depth.global_scale
    assert config.noise_region_probability == depth.region_probability
    assert (config.noise_region_fraction_min, config.noise_region_fraction_max) == depth.region_fraction
    assert (config.noise_region_step_min, config.noise_region_step_max) == depth.region_step
