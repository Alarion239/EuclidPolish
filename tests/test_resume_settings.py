"""A run that resumes with keywords takes the settings of its whole run that they leave out from its own file.

``Model.train`` with a recipe trains with that recipe. With keywords, a folder that already has a checkpoint
continues the run that its ``origin.json`` describes: its learning-rate schedule, validations and plateau
guard, unless a keyword names them. A new folder takes the defaults.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

from euclid_polish.model import Model
from euclid_polish.training import run_setup
from euclid_polish.training.api import train
from tests.test_training_api import CAMERA, pairs, recipe


def _schedule_of(folder: Any, **keywords: Any) -> run_setup.TrainSettings:
    """The settings with which ``Model(folder).train(**keywords)`` builds its learning rate."""
    with mock.patch.object(run_setup, "build_schedule", wraps=run_setup.build_schedule) as build:
        Model(folder, instrument=CAMERA, num_res_blocks=1, seed=3).train(data=pairs(CAMERA), **keywords)
    (settings,), _ = build.call_args
    return settings


def test_resuming_with_keywords_keeps_the_schedule_of_the_run(tmp_path):
    folder = tmp_path / "run"
    train(pairs(CAMERA), folder, recipe=recipe(4, lr_peak=2e-4, lr_warmup_steps=1, plateau_lr_patience=700))
    settings = _schedule_of(folder, steps=6, evaluate_every=2)
    assert (settings.lr_peak, settings.lr_warmup_steps, settings.plateau_lr_patience) == (2e-4, 1, 700)
    named = _schedule_of(folder, steps=8, evaluate_every=2, lr_peak=1e-4)
    assert (named.lr_peak, named.lr_warmup_steps) == (1e-4, 1)


def test_a_new_run_with_keywords_takes_the_defaults(tmp_path):
    settings = _schedule_of(tmp_path / "run", steps=2, evaluate_every=2)
    assert (settings.lr_peak, settings.lr_warmup_steps) == (5e-4, 2000)
