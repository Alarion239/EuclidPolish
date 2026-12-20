"""Running stored models on images."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

import numpy as np

from euclid_polish.ensemble import EnsembleModel
from euclid_polish.eval.stored_models import checkpoints, locations, milestones, model_list, model_specs


class MemberSource(Protocol):
    """Provides the SR ``(2H, 2W, 4)`` electrons of a checkpoint for the current tile."""

    def get(self, label: str) -> np.ndarray: ...


def predict(spec: model_list.ModelSpec, members: MemberSource) -> np.ndarray:
    """SR ``(2H, 2W, 4)`` electrons of ``spec`` for the tile of ``members``."""
    if not spec.available:
        raise ValueError(f"model {spec.spec} is unavailable: {spec.reason}")
    return np.asarray(members.get(spec.reads[0]), np.float32)


class CheckpointRunner:
    """Runs checkpoints by label, loading each when it is first asked for.

    ``labels`` — the checkpoints a job will ask for — are loaded together at
    the first request; the ones that cannot run now are left out, so
    :meth:`predict` reports them. ``None`` loads every active member. A request
    for a runnable checkpoint outside ``labels`` (a job's plan changed, e.g. a
    reusable output turned out stale) loads the union once more; so does a
    planned one that was left out of the first load and can run now (a model
    mid-pull)."""

    def __init__(self, base_dir: str | None = None, factory: Callable[..., Any] = EnsembleModel, *,
                 labels: Iterable[str] | None = None) -> None:
        self._base_dir = base_dir
        self._factory = factory
        self._labels = None if labels is None else list(dict.fromkeys(labels))
        self._loaded: Any = None
        self._milestones: dict[str, Any] = {}

    @staticmethod
    def _runnable(labels: Sequence[str]) -> tuple[list[str], set[str]]:
        """``(runnable labels in order, each once; the universal ones among them)``."""
        labels = list(dict.fromkeys(labels))       # EnsembleModel refuses a label listed twice
        active = set(checkpoints.active_member_labels())
        universal = set(checkpoints.runnable_universal_labels(lb for lb in labels if lb not in active))
        return [lb for lb in labels if lb in active or lb in universal], universal

    @property
    def ensemble(self) -> Any:
        """The loaded networks."""
        if self._loaded is None:
            kwargs: dict[str, Any] = {"starless": False}
            if self._labels is not None:
                labels, universal = self._runnable(self._labels)
                kwargs["labels"] = labels
                if universal:
                    kwargs["include_universal"] = True
            self._loaded = self._factory(self._base_dir or locations.ensemble_dir(), **kwargs)
        return self._loaded

    def _milestone(self, label: str) -> Any:
        """The network of a milestone, from the folder of its own."""
        if label not in self._milestones:
            member, step = model_specs.milestone_of(label)
            self._milestones[label] = self._factory(
                milestones.materialize(member, step), labels=[member],
                include_universal=True, starless=False)
        return self._milestones[label]

    def predict(self, lr_e: np.ndarray, label: str) -> np.ndarray:
        if model_specs.is_milestone_label(label):
            stack = self._milestone(label).member_arrays(np.asarray(lr_e, np.float32))
            return np.asarray(stack[0], np.float32)
        labels = list(self.ensemble.member_labels)
        if (label not in labels and self._labels is not None
                and self._runnable([label])[0]):
            # A planned label left out of the first load (not runnable then,
            # e.g. mid-pull) is already in the plan: load again, never re-append.
            if label not in self._labels:
                self._labels = [*self._labels, label]
            self._loaded = None
            labels = list(self.ensemble.member_labels)
        if label not in labels:
            raise KeyError(f"member {label} is not an active STARFULL member "
                           "or a runnable universal model")
        stack = self.ensemble.member_arrays(np.asarray(lr_e, np.float32),
                                            indices=[labels.index(label)])
        return np.asarray(stack[0], np.float32)
