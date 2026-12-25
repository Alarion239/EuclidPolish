"""EuclidPOLISH trains from random weights in one run, and a run records whether it did.

:data:`RECORDED_291` holds the settings that the ``origin.json`` of member_291 records. It is the network that
member_285 became (3 000 000 steps from random weights) after 1 000 000 more steps with smooth light. The
recipe has its settings, and every difference is named here with its reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import FACTS

KNEES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
#: ``origin.json`` of member_291 without the time, the commit, the seed and the path of the real tiles.
RECORDED_291 = {
    "op": "fork", "forked_from": "member_285·psnr", "target_steps": 1_000_000, "num_res_blocks": 16,
    "asinh_knee": None, "target_psf_fwhm_arcsec": 0.066, "loss_norm": "l2", "noise_aug": 0.0, "bootstrap": None,
    "forward_onthefly": True, "batch_size": 4, "psf_subset": 64, "crops_per_field": 8, "hr_crop_size": 256,
    "psf_warp_prob": 1.0, "psf_warp_alpha_max": 5.0, "psf_warp_sigma": 3.0, "saturation_mask_prob": 0.5,
    "icnr": False, "starless": False, "jit_compile": True, "mixed_precision": True,
    "noise_model": "euclid-q1-mer-noise-levels-dithered-bilinear-median-v6", "asinh_knees": KNEES,
    "knee_loss": "balanced", "loss_floor": 1.0,
    "learned_output_knee": {"init_e": 10.0, "min_e": 0.01, "max_e": 10000.0}, "noise_texture_jitter": True,
    "galaxy_blur_prob": 0.5, "galaxy_blur_fwhm_max": 0.4, "galaxy_flux_scale_prob": 0.05,
    "galaxy_flux_scale_range": [10.0, 100.0], "smooth_light_prob": 0.2, "smooth_light_re_arcsec": [2.0, 100.0],
    "smooth_light_level_sigma": [0.3, 30.0], "blank_pixels": "dr1", "bright_stars": "off",
    "isotropy_penalty": 0.5, "isotropy_knee": 0.01,
    "isotropy_scales": [[128.0, low, high, 1.0] for low, high in
                        ((2.0, 3.0), (3.0, 6.0), (6.0, 12.0), (12.0, 24.0), (24.0, 48.0), (48.0, 64.0))],
    "isotropy_tolerance": 0.05, "real_equivariance": 0.3, "real_equivariance_batch": 2,
    "real_equivariance_ramp": [0.0, 0.01], "real_equivariance_form": "pre_head_mse",
    "real_equivariance_mask": [4, 4],
}
#: The learning rate that the job of member_291 started its cosine at; its file does not record it. The run
#: of member_285, from random weights, started at 5e-4, which is what the recipe does.
LR_PEAK_291 = 1e-4
#: Key -> (value of the recipe, why it differs from member_291).
INTENDED = {
    "op": ("add", "smooth light from the first step: 291 added it by forking 285 for its last steps"),
    "forked_from": (None, "the same: the recipe has no source"),
    "target_steps": (4_000_000, "steps: those of 285 and of 291 together, in one schedule"),
    "real_equivariance_ramp": ([0.223333, 0.446667], "ramp: that of 285, within the run; 291 was a fork of a "
                                                     "network that already had the term"),
}
#: What the files of 2026-12-07 could not record yet.
NEW_KEYS = {"one_shot", "checkpoint_metric", "evaluate_every", "milestones", "lr_peak", "lr_final",
            "lr_warmup_steps", "steps_per_call", "device_prefetch", "deterministic",
            *OBSERVATION_CORRECTIONS, "test_sources", "real_equivariance_every",
            "real_equivariance_target",
            *(name for name in FACTS if name.startswith("plateau_"))}


def written(recipe: TrainingRecipe) -> dict:
    return json.loads(json.dumps(recipe.to_origin()))


def test_the_recipe_is_member_291_but_for_the_named_differences():
    origin = written(TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy"))
    for key in ("created_at", "commit", "seed", "real_equivariance_tiles"):
        origin.pop(key)
    assert set(origin) - set(RECORDED_291) == NEW_KEYS
    assert set(RECORDED_291) <= set(origin)
    differences = {key: origin[key] for key, value in RECORDED_291.items() if origin[key] != value}
    assert differences == {key: value for key, (value, _why) in INTENDED.items()}


@pytest.mark.parametrize("recipe", [TrainingRecipe.polish(), TrainingRecipe.euclid_polish()])
def test_no_recipe_turns_a_correction_on(recipe):
    settings = recipe.settings()
    for name in (*OBSERVATION_CORRECTIONS, "test_sources", "scored_knees"):
        assert settings[name] == FACTS[name].absent, name


def test_the_recipe_names_its_learning_rate_and_selection_metric():
    schedule = TrainingRecipe.euclid_polish().schedule
    assert (schedule.lr_peak, schedule.lr_final) == (5e-4, 2e-5) and schedule.lr_peak != LR_PEAK_291
    assert schedule.checkpoint_metric == "full_loss"        # 291 selected by the validation PSNR
    assert (schedule.evaluate_every, schedule.lr_warmup_steps) == (5000, 2000)


def test_initial_choices_come_from_the_recipes_alone():
    from euclid_polish_lab.web.steps.training_settings import recipe_of

    recipe = recipe_of("EuclidPOLISH")
    assert recipe == TrainingRecipe.euclid_polish(real_equivariance_tiles=recipe.penalties.real_equivariance_tiles)
    assert recipe_of("POLISH") == TrainingRecipe.polish().replace(forward_onthefly=True)
    assert not recipe_of("EuclidPOLISH").network.icnr


def test_there_is_no_recipe_of_a_continued_network():
    assert not hasattr(TrainingRecipe, "production")


def test_a_network_from_random_weights_is_one_shot_and_a_fork_is_not():
    recipe = TrainingRecipe.euclid_polish()
    assert recipe.to_origin()["one_shot"] is True
    assert recipe.to_origin(op="fork", forked_from="member_1·psnr")["one_shot"] is False


@pytest.mark.tensorflow
def test_a_run_records_whether_it_is_one_shot_and_that_the_real_sky_term_is_off(tmp_path: Path, capsys):
    from euclid_polish.training import ArrayPairs, train
    from euclid_polish.training.origin import read_origin

    rng = np.random.default_rng(0)
    hr = (100 * rng.random((6, 32, 32, 4))).astype(np.float32)
    lr = hr.reshape(6, 16, 2, 16, 2, 4).sum(axis=(2, 4))
    data = ArrayPairs(lr, hr, validation=2, hr_crop=32)
    recipe = TrainingRecipe.small(2).replace(
        num_res_blocks=1, asinh_knees=(1.0, 10.0), learn_output_knee=True, evaluate_every=1, seed=3,
        lr_warmup_steps=0)

    train(data, tmp_path / "run", recipe=recipe)
    assert "real-sky equivariance: OFF" in capsys.readouterr().out
    origin = read_origin(tmp_path / "run")
    assert origin["one_shot"] is True and origin["real_sky_term"] == "off"

    train(data, tmp_path / "run", recipe=recipe, resume=True)        # the same plan, as after a time limit
    assert read_origin(tmp_path / "run") == origin
    assert "no longer one-shot" not in capsys.readouterr().out

    train(data, tmp_path / "run", recipe=recipe.replace(steps=3), resume=True)
    assert "no longer one-shot" in capsys.readouterr().out
    assert read_origin(tmp_path / "run") == {**origin, "one_shot": False}


def _written_twice(folder: Path, first: TrainingRecipe, then: TrainingRecipe, *, record: dict | None = None) -> dict:
    """``origin.json`` after a run of ``first`` that is resumed with ``then``."""
    from euclid_polish.instrument import EUCLID
    from euclid_polish.training.run_setup import write_run_files

    for recipe, new in ((first, True), (then, False)):
        write_run_files(str(folder), recipe, EUCLID, forked_from=None, record=record or {}, new=new,
                        learned_knee_bounds=None, data=None)
    return json.loads((folder / "origin.json").read_text())


@pytest.mark.tensorflow
def test_a_value_left_out_is_the_one_that_it_stands_for(tmp_path: Path, capsys):
    """A resumed job that does not name --psf-subset draws from 64 clusters, as the recipe does."""
    recipe = TrainingRecipe.euclid_polish()
    assert recipe.observation.psf_subset == 64
    unnamed = recipe.replace(psf_subset=None)
    assert _written_twice(tmp_path / "a", recipe, unnamed)["one_shot"] is True
    assert _written_twice(tmp_path / "b", unnamed, recipe)["one_shot"] is True
    assert "no longer one-shot" not in capsys.readouterr().out
    assert _written_twice(tmp_path / "c", recipe, recipe.replace(psf_subset=32))["one_shot"] is False
    assert "psf_subset (64 -> 32)" in capsys.readouterr().out


@pytest.mark.tensorflow
def test_real_crops_as_many_as_scenes_are_no_change(tmp_path: Path, capsys):
    """Without a number of its own, the start of the run records how many real crops a step reads."""
    recipe = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy").replace(real_equivariance_batch=None)
    record = {"real_equivariance_batch": recipe.schedule.batch_size}
    assert _written_twice(tmp_path / "run", recipe, recipe, record=record)["one_shot"] is True
    assert "no longer one-shot" not in capsys.readouterr().out
