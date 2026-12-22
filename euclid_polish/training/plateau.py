"""The guard against a stalled validation: cut the learning rate, or go back from a collapse.

It is the other half of the spike guard (:mod:`~euclid_polish.training.spike_guard`), which answers gradients
that explode. This module needs no TensorFlow.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


class PlateauLRReducer:
    """Decide when a stalled validation metric warrants an LR cut.

    This is the usual ``ReduceLROnPlateau`` policy, counted in steps instead of epochs.

    Parameters
    ----------
    mode : {"min", "max"}
        Whether lower (e.g. ``combined_loss``) or higher (e.g.
        ``psnr_stretched``) is better.
    patience : int
        Steps of no improvement before a cut fires.
    min_delta : float
        Smallest change, in units of the metric, that counts as an improvement. A stalled loss still drifts
        down by about 1e-5 per validation, which must not count.
    min_delta_rel : float
        The same as a fraction of ``|best|``; the larger of the two thresholds holds. A fixed threshold of
        1e-4 suits a loss of 0.006, but is a tenth of a converged loss of 0.001, where it would take
        progress for a stall.
    cooldown : int
        Steps to wait after a cut before the stall counter re-arms, so one
        stall doesn't fire repeatedly on the next few evals.

    Usage
    -----
    Call :meth:`should_reduce` once per validation eval with the current
    ``(step, metric)``. It returns ``True`` exactly on the evals where the LR
    should be cut; the caller applies the factor and re-asserts the LR.
    """

    def __init__(
        self,
        *,
        mode: str,
        patience: int,
        min_delta: float,
        min_delta_rel: float,
        cooldown: int,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.mode = mode
        self.patience = int(patience)
        self.min_delta = abs(float(min_delta))
        self.min_delta_rel = abs(float(min_delta_rel))
        self.cooldown = int(cooldown)
        self._best: float | None = None
        self._best_step = 0
        self._last_reduce_step: int | None = None

    def _is_improvement(self, metric: float) -> bool:
        if self._best is None:
            return True
        thr = max(self.min_delta, abs(self._best) * self.min_delta_rel)
        if self.mode == "min":
            return metric < self._best - thr
        return metric > self._best + thr

    def should_reduce(self, step: int, metric: float) -> bool:
        """Feed one eval; return ``True`` iff the LR should be cut now.

        Non-finite metrics (NaN / ±inf) are ignored so they neither reset nor
        trip the guard.
        """
        step = int(step)
        if metric != metric or metric in (float("inf"), float("-inf")):  # NaN/inf
            return False
        if self._is_improvement(metric):
            self._best = float(metric)
            self._best_step = step
            return False
        # In a cooldown window after a recent cut: hold off and keep the
        # post-cut step as the new "no-progress-since" anchor.
        if (self._last_reduce_step is not None
                and step - self._last_reduce_step < self.cooldown):
            self._best_step = max(self._best_step, self._last_reduce_step)
            return False
        if step - self._best_step >= self.patience:
            self._last_reduce_step = step
            self._best_step = step          # re-arm: wait another `patience`
            return True
        return False

    def reset(self, step: int = 0) -> None:
        """Forget the stall history (e.g. after a gradient-spike rollback
        rewinds the step counter, so ``step - best_step`` stays meaningful)."""
        self._best = None
        self._best_step = int(step)
        self._last_reduce_step = None

    def state(self) -> dict[str, Any]:
        """Return what the reducer remembers, as JSON types."""
        return {"best": self._best, "best_step": self._best_step, "last_reduce_step": self._last_reduce_step}

    def restore(self, state: Mapping[str, Any]) -> None:
        """Go on from the :meth:`state` of an interrupted run."""
        self._best, self._best_step = state["best"], int(state["best_step"])
        self._last_reduce_step = state["last_reduce_step"]


def recovery_step(lr_scale: float, factor: float, cuts: int) -> tuple[float, int]:
    """Take back one plateau cut of the learning rate: return the new scale and the cuts that are left.

    Halvings by the spike guard are not counted in ``cuts`` and stay, because there the rate was too high.
    """
    if cuts <= 0:
        return lr_scale, 0
    return min(lr_scale / float(factor), 1.0), cuts - 1


def is_far_below(score: float, best: float, min_gap: float) -> bool:
    """Say whether ``score`` is at least ``min_gap`` below ``best``. Never if one of them is not finite."""
    return math.isfinite(score) and math.isfinite(best) and best - score >= min_gap


class PlateauGuard:
    """Cut the learning rate when validation stalls, and tell a stall from a collapse.

    Near the best score, a smaller learning rate is enough. Far below it the network has collapsed, for
    example onto its bilinear skip, and a smaller rate alone would only settle it there: the best checkpoint
    has to be restored as well.

    Parameters
    ----------
    reducer : PlateauLRReducer
        Decides when the metric has stalled.
    metric : {"combined_loss", "psnr_stretched"}
        What the reducer watches.
    factor : float
        Factor of one cut.
    rollback_min_gap : float
        Decibels below the highest PSNR at which a stall counts as a collapse.
    rollback_min_evals : int
        Validations in a row that must be so far below, because one can be low by chance.
    recovery : bool
        Take back one cut at every new best checkpoint.

    Attributes
    ----------
    cuts : int
        Cuts that can be taken back.
    """

    def __init__(self, reducer: PlateauLRReducer, *, metric: str, factor: float, rollback_min_gap: float,
                 rollback_min_evals: int, recovery: bool) -> None:
        self.metric = metric
        self.patience = reducer.patience
        self.cuts = 0
        self._reducer = reducer
        self._factor = factor
        self._min_gap = rollback_min_gap
        self._min_evals = rollback_min_evals
        self._recovery = recovery
        self._best_step = 0
        self._evals_far_below = 0

    def state(self) -> dict[str, Any]:
        """Return what the guard remembers, as JSON types."""
        return {"cuts": self.cuts, "best_step": self._best_step, "evals_far_below": self._evals_far_below,
                "reducer": self._reducer.state()}

    def restore(self, state: Mapping[str, Any]) -> None:
        """Go on from the :meth:`state` of an interrupted run."""
        self.cuts, self._best_step = int(state["cuts"]), int(state["best_step"])
        self._evals_far_below = int(state["evals_far_below"])
        self._reducer.restore(state["reducer"])

    def start(self, step: int) -> None:
        """Count the steps without a new best checkpoint from ``step``.

        Counted from 0, a resumed run would look stalled at once.
        """
        self._best_step = step
        self._evals_far_below = 0

    def new_best(self, step: int) -> None:
        """Note a new best checkpoint at ``step``."""
        self.start(step)

    def rolled_back(self, step: int) -> None:
        """Forget the stall after a gradient spike took the run back to ``step``."""
        self._reducer.reset(step)
        self.start(min(self._best_step, step))

    def has_collapsed(self, psnr: float, best: float, step: int) -> bool:
        """Judge one validation: say whether the PSNR has been flat, and far below ``best``, for long enough.

        The loss may still creep down in a collapse, so this does not look at it.
        """
        self._evals_far_below = self._evals_far_below + 1 if is_far_below(psnr, best, self._min_gap) else 0
        return step - self._best_step >= self.patience and self._evals_far_below >= self._min_evals

    def restored(self, step: int) -> None:
        """Start again from the best checkpoint, at ``step``."""
        self._reducer.reset(step)
        self.start(step)

    def has_stalled(self, step: int, metric: float) -> bool:
        """Judge one validation: say whether the metric calls for a cut now."""
        return self._reducer.should_reduce(step, metric)

    def cut(self, scale: float) -> float:
        """Count a cut and return the new factor on the learning rate."""
        self.cuts += 1
        return scale * self._factor

    def recover(self, scale: float, step: int) -> float | None:
        """Take back one cut after a new best checkpoint and return the new factor, or None without a cut.

        The stall is forgotten too. Otherwise the guard, which may watch the loss, could cut the rate again in
        the same validation.
        """
        if not self._recovery or self.cuts <= 0:
            return None
        scale, self.cuts = recovery_step(scale, self._factor, self.cuts)
        self._reducer.reset(step)
        return scale
