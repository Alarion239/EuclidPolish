"""The defaults of training and of the live forward model keep their values and types.

They decide the weights of a run and what ``origin.json`` records, so a changed value, or a float that
turns into an int, changes a network or the way a continued member reads its file. The expected values are
JSON in ``tests/fixtures/training_homes.json``, made with the code before these defaults moved to their
homes. Tuples and dicts are tagged there, because JSON has neither; ints and floats keep their type.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import scripts.run_pipeline as run_pipeline
from euclid_polish import model
from euclid_polish.forward.euclid import RECIPES
from euclid_polish.instrument import Instrument
from euclid_polish.training import (
    augmentation,
    data,
    forward_onthefly,
    inference,
    penalties,
    pipelines,
    recipe,
    run_setup,
    smooth_light,
    spike_guard,
    steps,
    target_blur,
    trainer,
    validation,
)
from euclid_polish.training.models import common
from euclid_polish.training.settings import FACTS, setting_default, setting_limits
from euclid_polish_lab import ensemble
from euclid_polish_lab.web.viewer import display, synthetic_records

FIXTURE = Path(__file__).parent / "fixtures" / "training_homes.json"

#: Keywords that name a folder of this machine: their defaults are read when called, so they are not pinned.
MACHINE_PATHS = ("psf_dir",)

#: Options of scripts/run_pipeline.py that take a training default.
RUN_PIPELINE_OPTIONS = ("psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob",
                        "blank_pixels", "steps", "batch_size", "evaluate_every", "num_res_blocks")


def tagged(value: Any) -> Any:
    """``value`` as JSON that keeps tuples apart from lists and names the type of other objects."""
    if isinstance(value, tuple):
        return {"tuple": [tagged(item) for item in value]}
    if isinstance(value, list):
        return [tagged(item) for item in value]
    if isinstance(value, Mapping):
        return {"dict": [[key, tagged(item)] for key, item in value.items()]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {type(value).__name__: tagged({item.name: getattr(value, item.name)
                                              for item in dataclasses.fields(value)})}
    if isinstance(value, Instrument):
        return {"Instrument": repr(value)}
    if isinstance(value, np.ndarray):
        return {"ndarray": str(value.dtype), "values": value.tolist()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"object": type(value).__name__}


def signature_defaults(function: Any) -> dict[str, Any]:
    """Defaults of the parameters of ``function`` that have one, except the folders of this machine."""
    return {name: tagged(parameter.default) for name, parameter in inspect.signature(function).parameters.items()
            if parameter.default is not inspect.Parameter.empty and name not in MACHINE_PATHS}


def dataclass_defaults(cls: type) -> dict[str, Any]:
    """The defaults of the fields of the dataclass ``cls``."""
    return {item.name: tagged(item.default) for item in dataclasses.fields(cls)
            if item.default is not dataclasses.MISSING}


def digest(image: np.ndarray) -> str:
    """SHA-256 of the dtype and bytes of ``image``."""
    array = np.ascontiguousarray(image)
    return hashlib.sha256(str(array.dtype).encode() + array.tobytes()).hexdigest()


def smooth_light_draws() -> dict[str, str]:
    """Digests of smooth light drawn with seeded generators, with the default colors and with given ones."""
    colour = np.array([1.0, 0.2, 0.3, 0.4])
    draws = {f"seed{seed}": digest(smooth_light.smooth_light((64, 48), np.random.default_rng(seed)))
             for seed in range(6)}
    draws |= {f"seed{seed}_colour": digest(smooth_light.smooth_light(
        (40, 40), np.random.default_rng(seed), colour=colour)) for seed in range(3)}
    return draws


def run_pipeline_options() -> dict[str, Any]:
    """Default and help of the run_pipeline options that take a training default."""
    parser = run_pipeline.argparse.ArgumentParser()
    for add_options in (run_pipeline._add_observation_options, run_pipeline._add_network_options):
        add_options(parser)
    return {action.dest: [tagged(action.default), action.help] for action in parser._actions
            if action.dest in RUN_PIPELINE_OPTIONS}


def actual() -> dict[str, Any]:
    """Everything this file pins, in the form of the fixture."""
    return {
        "setting_default": {name: tagged(setting_default(name)) for name in FACTS},
        "setting_limits": tagged(setting_limits()),
        "facts": {name: tagged({"recorded_with": dict(facts.recorded_with), "stands_for": facts.stands_for,
                                "absent": facts.absent}) for name, facts in FACTS.items()},
        "RECIPES": tagged({name: dict(values) for name, values in RECIPES.items()}),
        "OnTheFlyForward": signature_defaults(forward_onthefly.OnTheFlyForward.__init__),
        "member_psf_sets": signature_defaults(forward_onthefly.member_psf_sets),
        "_Observation": dataclass_defaults(forward_onthefly._Observation),
        "target_blur": {name: signature_defaults(getattr(target_blur, name))
                        for name in ("target_sigma_pixels", "target_kernel_radius_pixels", "blur_target_array")},
        "smooth_light_signature": signature_defaults(smooth_light.smooth_light),
        "smooth_light_draws": smooth_light_draws(),
        "RecordPairs": signature_defaults(data.RecordPairs.__init__),
        "SimulatedPairs": signature_defaults(data.SimulatedPairs.__init__),
        "read_record_pairs": signature_defaults(data.read_record_pairs),
        "record_pipeline": signature_defaults(pipelines.record_pipeline),
        "blur_target_tf": signature_defaults(augmentation.blur_target_tf),
        "band_knees": tagged(augmentation._BAND_KNEES_E),
        "per_band_psnr_columns": tagged(validation.PER_BAND_PSNR_COLUMNS),
        "psnr_peaks": [float(common._PSNR_PEAK_STRETCHED.numpy()), float(common._PSNR_PEAK_E.numpy())],
        "Trainer.__init__": signature_defaults(trainer.Trainer.__init__),
        "Trainer.train": signature_defaults(trainer.Trainer.train),
        "polish": signature_defaults(recipe.TrainingRecipe.polish),
        "euclid_polish": signature_defaults(recipe.TrainingRecipe.euclid_polish),
        "Model.__init__": signature_defaults(model.Model.__init__),
        "load_model_from_checkpoint": signature_defaults(inference.load_model_from_checkpoint),
        "train_members": signature_defaults(ensemble.train_members),
        "evaluate_member_on_records": signature_defaults(ensemble.evaluate_member_on_records),
        "TrainSettings": dataclass_defaults(run_setup.TrainSettings),
        "SpikeLimits": dataclass_defaults(spike_guard.SpikeLimits),
        "SPIKE_LIMITS": tagged(spike_guard.SPIKE_LIMITS),
        "Penalties": dataclass_defaults(penalties.Penalties),
        "GRAD_CLIP_NORM": tagged(steps.GRAD_CLIP_NORM),
        "viewer": tagged({"BAND_NAMES": display.BAND_NAMES, "ASINH_KNEE_E": display.ASINH_KNEE_E,
                          "LR_PIXEL_SCALE": display.LR_PIXEL_SCALE, "SR_PIXEL_SCALE": display.SR_PIXEL_SCALE,
                          "BHR_FWHM_MAX_ARCSEC": display.BHR_FWHM_MAX_ARCSEC,
                          "default_bhr_fwhm": display.bhr_fwhm_arcsec({}),
                          "_BHR_TIER": synthetic_records._BHR_TIER}),
        "run_pipeline": run_pipeline_options(),
    }


@pytest.fixture(scope="module")
def pinned() -> dict[str, Any]:
    return actual()


@pytest.mark.parametrize("key", sorted(json.loads(FIXTURE.read_text())))
def test_training_default_keeps_value_and_type(pinned, key):
    # Comparing the JSON text tells 5 from 5.0 and True from 1.
    assert json.dumps(pinned[key]) == json.dumps(json.loads(FIXTURE.read_text())[key])


def test_fixture_covers_every_pinned_group(pinned):
    assert sorted(pinned) == sorted(json.loads(FIXTURE.read_text()))
