"""What the actions on trained models share."""

from __future__ import annotations

import dataclasses
import os

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.cli.menu.prompts import ask
from euclid_polish_lab.ensemble_registry import (
    active_member_dirs,
    default_ensemble_dir,
    universal_member_dirs,
)
from euclid_polish_lab.eval.production_model import ProductionModel, load_production_model


def ask_models_folder() -> str:
    """The folder that holds the trained models."""
    return ask("Models directory (default {}): ", default_ensemble_dir())


def load_production(folder: str) -> ProductionModel:
    """Load the production model of a folder, and say so."""
    print(f"\nLoading the production model from {folder}...")
    return load_production_model(folder, log=lambda message: print(f"  {message.rstrip()}"))


def model_folders(folder: str) -> list[str]:
    """The folders of the models in the registry that exist, by the number of the model."""
    listed = {*active_member_dirs(folder), *universal_member_dirs(folder)}
    return sorted(filter(os.path.isdir, listed), key=_model_number)


def _model_number(model_folder: str) -> int:
    """``.../member_12`` → 12; -1 for a name without a number."""
    number = os.path.basename(model_folder).removeprefix("member_")
    return int(number) if number.isdigit() else -1


def blurred_target(target: Image) -> Image:
    """A target at the resolution that models are trained for and scored against."""
    return dataclasses.replace(target, data=blur_target_array(
        target.data, Config.TARGET_PSF_FWHM_ARCSEC, pixel_scale_arcsec=target.pixel_scale_arcsec))


__all__ = ["ask_models_folder", "blurred_target", "load_production", "model_folders"]
