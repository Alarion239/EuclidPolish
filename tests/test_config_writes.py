"""What a write to a ``Config`` name of a training setting changes, for scripts outside the repository.

A write changes that name of ``Config`` and nothing in the training: the settings keep their defaults. The
flags of ``scripts/run_pipeline.py`` read ``Config`` when it parses them, so a write before that changes their
defaults. Its observation flags read the training recipe, which a write to ``Config`` does not reach.
"""

from __future__ import annotations

import pytest

from euclid_polish.config import Config
from euclid_polish.forward.recipes import RECIPES
from euclid_polish.training import target_blur
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import ScheduleSettings, setting_default
from scripts import run_pipeline


def test_a_write_changes_only_the_config_name(monkeypatch):
    monkeypatch.setattr(Config, "LR_PEAK", 1e-3)
    assert Config.LR_PEAK == 1e-3
    assert setting_default("lr_peak") == 5e-4
    assert ScheduleSettings().lr_peak == 5e-4
    assert TrainingRecipe().schedule.lr_peak == 5e-4


def test_a_write_changes_the_flag_default_of_run_pipeline(monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_TRAIN_STEPS", 7)
    assert run_pipeline.parse_args([]).steps == 7


def test_a_write_reaches_neither_the_recipe_nor_the_target_blur(monkeypatch):
    monkeypatch.setattr(Config, "TRAIN_PSF_WARP_PROB", 0.5)
    monkeypatch.setattr(Config, "TARGET_PSF_FWHM_ARCSEC", 0.1)
    assert RECIPES["training"]["psf_warp_prob"] == 1.0
    assert setting_default("psf_warp_prob") == 1.0
    assert run_pipeline.parse_args([]).psf_warp_prob == 1.0
    assert target_blur.TARGET_PSF_FWHM_ARCSEC == 0.066
    assert setting_default("target_psf_fwhm_arcsec") == 0.066


def test_a_deleted_name_cannot_be_read():
    value = Config.LR_PEAK
    try:
        delattr(Config, "LR_PEAK")
        with pytest.raises(AttributeError):
            _ = Config.LR_PEAK
    finally:
        Config.LR_PEAK = value
    assert Config.LR_PEAK == 5e-4
