"""Using a trained model: an image in, a super-resolved image out.

>>> from euclid_polish.inference import load_model
>>> model = load_model("path/to/model")  # doctest: +SKIP
>>> sr = model(image)  # doctest: +SKIP

The names resolve lazily: reading a :class:`ModelSpec` does not import TensorFlow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.inference.checkpoint import read_model_spec as read_model_spec
    from euclid_polish.inference.checkpoint import training_record as training_record
    from euclid_polish.inference.predictor import SuperResolver as SuperResolver
    from euclid_polish.inference.predictor import find_model as find_model
    from euclid_polish.inference.predictor import load_model as load_model
    from euclid_polish.inference.spec import ModelSpec as ModelSpec

__getattr__, __dir__, __all__ = attach(__name__, {
    "predictor": ["load_model", "find_model", "SuperResolver"],
    "spec": ["ModelSpec"],
    "checkpoint": ["read_model_spec", "training_record"],
})
