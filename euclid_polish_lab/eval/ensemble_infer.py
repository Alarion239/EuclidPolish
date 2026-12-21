"""Two names that the plotting scripts outside the library use for the production model."""
from __future__ import annotations

import numpy as np

from euclid_polish_lab.eval.production_model import ProductionModel, load_production_model

load_eval_ensemble = load_production_model


def sr_from_model(model: ProductionModel, lr: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
    """The VIS plane of ``lr``, its SR, and None."""
    return np.asarray(lr, np.float32)[..., 0], model.super_resolve(lr), None
