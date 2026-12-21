"""Stored models under the console's name.

:mod:`euclid_polish_lab.eval.stored_models` lists and runs them. Analysis scripts outside the package import
these names from here.
"""

import numpy as np

from euclid_polish_lab.eval.stored_models import prediction
from euclid_polish_lab.eval.stored_models.locations import ensemble_dir
from euclid_polish_lab.eval.stored_models.model_list import (
    ModelSpec,
    list_specs,
    needed_members,
    resolve_spec,
)
from euclid_polish_lab.eval.stored_models.model_specs import parse_specs, spec_slug
from euclid_polish_lab.eval.stored_models.prediction import CheckpointRunner, MemberSource

EnsembleMemberRunner = CheckpointRunner


def predict(spec: ModelSpec, _lr_e: np.ndarray, members: MemberSource) -> np.ndarray:
    """:func:`~euclid_polish_lab.eval.stored_models.prediction.predict` with the tile's LR as a second
    argument; ``members`` holds the same LR."""
    return prediction.predict(spec, members)


__all__ = [
    "CheckpointRunner",
    "EnsembleMemberRunner",
    "ModelSpec",
    "ensemble_dir",
    "list_specs",
    "needed_members",
    "parse_specs",
    "predict",
    "resolve_spec",
    "spec_slug",
]
