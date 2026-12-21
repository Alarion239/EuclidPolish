"""A stand-in for the production model of the evaluations, shared by their tests."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from euclid_polish_lab.eval.model_identity import ModelIdentity


class FakeProductionModel:
    """One network whose SR is ``answer``: one value, one cube, or a function of the LR cube."""

    label = "universal model 238 (production)"
    folder = "/models/ensemble/member_238"

    def __init__(self, answer: float | np.ndarray | Callable[[np.ndarray], np.ndarray] = 1.0,
                 fingerprint: str = "ckpt-5:10:20") -> None:
        self.answer = answer
        self.seen: list[np.ndarray] = []
        self.identity: ModelIdentity = {"member_labels": ["238·psnr"], "combiner_kind": "universal",
                                        "combiner_fingerprint": fingerprint}

    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        lr = np.asarray(lr, np.float32)
        self.seen.append(np.array(lr))
        if callable(self.answer):
            return self.answer(lr)
        if isinstance(self.answer, np.ndarray):
            return self.answer
        return np.full((2 * lr.shape[0], 2 * lr.shape[1], lr.shape[2]), self.answer, np.float32)
