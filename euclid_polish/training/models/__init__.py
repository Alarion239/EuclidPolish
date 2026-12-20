"""The network, its learned output knee, and its validation metrics."""

from euclid_polish.training.models.common import evaluate
from euclid_polish.training.models.wdsr import wdsr

__all__ = [
    "wdsr",
    "evaluate",
]
