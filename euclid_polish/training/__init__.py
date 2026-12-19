"""Training of the super-resolution network.

:func:`train` fits a network to a :class:`TrainingData` with the settings of a :class:`TrainingRecipe`.

The names resolve lazily: the light modules here (loss names, recipes, staging) import without TensorFlow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.training.api import train as train
    from euclid_polish.training.data import ArrayPairs as ArrayPairs
    from euclid_polish.training.data import RecordPairs as RecordPairs
    from euclid_polish.training.data import SimulatedPairs as SimulatedPairs
    from euclid_polish.training.data import TrainingData as TrainingData
    from euclid_polish.training.inference import load_model_from_checkpoint as load_model_from_checkpoint
    from euclid_polish.training.inference import reconstruct as reconstruct
    from euclid_polish.training.models.wdsr import wdsr as wdsr
    from euclid_polish.training.recipe import TrainingRecipe as TrainingRecipe
    from euclid_polish.training.target_blur import blur_target_array as blur_target_array
    from euclid_polish.training.trainer import Trainer as Trainer
    from euclid_polish.visualization.reconstruction import plot_reconstruction as plot_reconstruction

__getattr__, __dir__, __all__ = attach(__name__, {
    "api": ["train"],
    "recipe": ["TrainingRecipe"],
    "data": ["TrainingData", "SimulatedPairs", "ArrayPairs", "RecordPairs"],
    "trainer": ["Trainer"],
    "models.wdsr": ["wdsr"],
    "inference": ["reconstruct", "load_model_from_checkpoint"],
    "target_blur": ["blur_target_array"],
    ".visualization.reconstruction": ["plot_reconstruction"],
})
