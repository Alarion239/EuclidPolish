"""Running stored models on images."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from euclid_polish_lab.eval.stored_models import model_list, networks


class MemberSource(Protocol):
    """Provides the SR ``(2H, 2W, 4)`` electrons of a checkpoint for the current tile."""

    def get(self, label: str) -> np.ndarray: ...


def predict(spec: model_list.ModelSpec, members: MemberSource) -> np.ndarray:
    """SR ``(2H, 2W, 4)`` electrons of ``spec`` for the tile of ``members``."""
    if not spec.available:
        raise ValueError(f"model {spec.spec} is unavailable: {spec.reason}")
    return np.asarray(members.get(spec.reads[0]), np.float32)


class CheckpointRunner:
    """Runs networks by the label of their checkpoint; each is loaded when it is first asked for and kept.

    Parameters
    ----------
    load : callable
        Loads the network of a label.
    """

    def __init__(self, load: Callable[[str], networks.StoredNetwork] = networks.load_network) -> None:
        self._load = load
        self._networks: dict[str, networks.StoredNetwork] = {}

    def predict(self, lr_e: np.ndarray, label: str) -> np.ndarray:
        """The SR of ``lr_e`` (both in electrons) by the network ``label``; ValueError if it cannot run."""
        if label not in self._networks:
            self._networks[label] = self._load(label)
        return self._networks[label].super_resolve(lr_e)
