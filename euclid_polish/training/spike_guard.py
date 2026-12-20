"""The guard against divergence: when a gradient counts as a spike, and what follows from repeated ones.

After a spike the trainer restores the last checkpoint. Skipping the step instead would freeze a network that
has already diverged. Repeated spikes halve the learning rate, and too many halvings end the run. The numbers
come from ``Config.GRAD_SPIKE_*``.
"""

from __future__ import annotations

import csv
import math
import os
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from euclid_polish.config import Config
from euclid_polish.observability.training_log import is_baseline
from euclid_polish.training.window import Window


@dataclass(frozen=True, kw_only=True)
class SpikeLimits:
    """The numbers of the guard.

    Parameters
    ----------
    skip_norm : float
        Gradient norms up to this one are never spikes. 0 turns the guard off.
    relative : float
        A spike is also larger than this many times the ordinary peak of the network.
    warmup_steps : int
        Steps at the start of training that are never judged, because gradients are large there anyway.
    baseline_windows : int
        Number of recent windows whose peaks say what is ordinary.
    max_rollbacks : int
        Rollbacks after which the learning rate is halved.
    max_lr_halvings : int
        Halvings after which the next one ends the run.
    """

    skip_norm: float = float(Config.GRAD_SPIKE_SKIP_NORM)
    relative: float = float(Config.GRAD_SPIKE_RELATIVE)
    warmup_steps: int = int(Config.GRAD_SPIKE_SKIP_WARMUP_STEPS)
    baseline_windows: int = int(Config.GRAD_SPIKE_BASELINE_WINDOWS)
    max_rollbacks: int = int(Config.GRAD_SPIKE_MAX_ROLLBACKS)
    max_lr_halvings: int = int(Config.GRAD_SPIKE_MAX_LR_HALVINGS)


#: The limits of every trainer.
SPIKE_LIMITS = SpikeLimits()


def spike_threshold(recent_peaks: Sequence[float], limits: SpikeLimits = SPIKE_LIMITS) -> float:
    """Return the gradient norm above which the next window counts as a spike.

    It is ``limits.relative`` times the median of the recent peaks, and at least ``limits.skip_norm``.
    Networks with small knees have larger ordinary gradients, so one fixed bar would not fit all.

    Parameters
    ----------
    recent_peaks : sequence of float
        Largest gradient norm of each recent window. Values that are not finite are ignored.
    limits : SpikeLimits
    """
    finite = [float(p) for p in recent_peaks if math.isfinite(float(p))]
    if not finite:
        return limits.skip_norm
    return max(limits.skip_norm, limits.relative * float(np.median(finite)))


def is_grad_spike(gnorm: float, step: int, threshold: float, limits: SpikeLimits = SPIKE_LIMITS) -> bool:
    """Say whether a gradient norm, before clipping, is a spike: not finite, or above ``threshold``.

    Never in the warmup, nor with ``limits.skip_norm`` at 0.
    """
    if limits.skip_norm <= 0 or int(step) <= limits.warmup_steps:
        return False
    g = float(gnorm)
    return (not math.isfinite(g)) or g > float(threshold)


def resume_peak_seeds(log_path: str, start_step: int, limits: SpikeLimits = SPIKE_LIMITS) -> list[float]:
    """Return the recent gradient peaks of an interrupted run, from its training log.

    A resumed run has no windows of its own to set the spike bar with, and the fixed minimum would roll back a
    network whose ordinary gradients are larger.

    Parameters
    ----------
    log_path : str
        The ``training_log.csv``. A missing file gives an empty list.
    start_step : int
        Step of the restored checkpoint. Later rows belong to steps that are trained again and are ignored.
    limits : SpikeLimits

    Returns
    -------
    list of float
        Largest gradient norm of each of the last ``limits.baseline_windows`` windows after the warmup, oldest
        first.
    """
    if start_step <= 0 or not os.path.exists(log_path):
        return []
    by_step: dict[int, float] = {}
    try:
        with open(log_path, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    step = int(float(row.get("step") or ""))
                    gnorm = float(row.get("gnorm_max") or "nan")
                except ValueError:
                    continue
                if is_baseline(row):
                    continue
                if step > start_step or step <= limits.warmup_steps or not math.isfinite(gnorm):
                    continue
                by_step[step] = gnorm
    except OSError:
        return []
    return [by_step[step] for step in sorted(by_step)[-limits.baseline_windows:]]


class SpikeGuard:
    """Judge the windows of one run, and count its rollbacks and halvings.

    Parameters
    ----------
    limits : SpikeLimits
    peaks : sequence of float
        Largest gradient norms of the last windows before this run, oldest first.

    Attributes
    ----------
    rollbacks : int
        Rollbacks since the last halving of the learning rate.
    halvings : int
        Halvings of the learning rate in this run.
    """

    def __init__(self, limits: SpikeLimits, peaks: Sequence[float] = ()) -> None:
        self.limits = limits
        self.rollbacks = 0
        self.halvings = 0
        # Largest gradient norms of the last accepted windows: what is ordinary for this network.
        self._peaks: deque[float] = deque(peaks, maxlen=limits.baseline_windows)

    def describe(self) -> str | None:
        """Say where the bar starts, or None without peaks from before the run."""
        if not self._peaks:
            return None
        return (f"  spike baseline seeded from the training log: {len(self._peaks)} peaks, bar "
                f"{spike_threshold(self._peaks, self.limits):.3g}")

    def sees_spike(self, window: Window, step: int) -> bool:
        """Say whether the window that ended at ``step`` holds a spike.

        Until a window has been accepted there are no peaks to compare with. The first window may reach beyond
        the warmup; the peak of its warmup steps then stands in, because the fixed minimum could roll back a
        network with large ordinary gradients again and again.
        """
        ordinary = self._peaks if self._peaks or window.warmup_peak <= 0.0 else [window.warmup_peak]
        return is_grad_spike(window.spike_norm, step, spike_threshold(ordinary, self.limits), self.limits)

    def accept(self, window: Window, start_step: int) -> None:
        """Take the window that started after ``start_step`` as ordinary.

        A window that touches the warmup counts with its largest norm, so that the first windows after the
        warmup have something to be compared with.
        """
        after_warmup = start_step >= self.limits.warmup_steps
        self._peaks.append(window.spike_norm if after_warmup else window.gnorm_max)

    def count_rollback(self) -> None:
        """Count one rollback."""
        self.rollbacks += 1

    def halving_is_due(self) -> bool:
        """Say whether the spikes repeat, which means that the learning rate is too high.

        If they do, the halving is counted and the rollbacks start again from 0.
        """
        if self.rollbacks < self.limits.max_rollbacks:
            return False
        self.halvings += 1
        self.rollbacks = 0
        return True

    def gives_up(self) -> bool:
        """Say whether the run has been halved too often to go on."""
        return self.halvings > self.limits.max_lr_halvings
