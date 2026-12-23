"""The learning rate of a run: a schedule, the factor of the guards and a floor."""

from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf
from tf_keras.optimizers import Adam

from euclid_polish.training.muon import Muon
from euclid_polish.training.settings import MUON


class LearningRate:
    """Set the learning rate of an Adam optimizer step by step.

    Adam gets a number, because the rate of an Adam built with a schedule cannot be set, and the guards have
    to lower it.

    Parameters
    ----------
    rate : float or callable
        A number, or a schedule that maps the step to the learning rate.
    minimum : float
        The rate never goes below it.
    optimizer : {"muon"}, optional
        :class:`~euclid_polish.training.muon.Muon`. None: Adam.

    Attributes
    ----------
    optimizer : Adam
    scale : float
        Factor on the schedule, which the spike guard and the plateau guard lower.
    """

    def __init__(self, rate: float | Callable[[tf.Tensor], float | tf.Tensor], minimum: float,
                 optimizer: str | None = None) -> None:
        self.minimum = float(minimum)
        self.scale = 1.0
        if isinstance(rate, (int, float)):
            self._schedule = None
            self._initial = float(rate)
        else:
            self._schedule = rate
            self._initial = float(rate(tf.constant(0, tf.int64)))
        self.optimizer = (Muon if optimizer == MUON else Adam)(self._initial)

    @property
    def changes(self) -> bool:
        """Whether the rate has to be set at every step."""
        return self._schedule is not None or self.scale != 1.0

    def at(self, step: int) -> float:
        """Return the learning rate for ``step``."""
        if self._schedule is None:
            base = self._initial
        else:
            base = float(self._schedule(tf.constant(int(step), tf.int64)))
        return max(self.minimum, base * self.scale)

    def apply(self, step: int) -> float:
        """Set the learning rate for ``step`` and return it.

        It assigns to a variable, so nothing is traced again. A restored checkpoint brings its own rate back,
        so this also runs after every rollback.
        """
        rate = self.at(step)
        self.optimizer.learning_rate = rate
        return rate

    def is_floor(self, rate: float) -> bool:
        """Say whether ``rate`` is at the minimum, where a cut would change nothing."""
        return rate <= self.minimum * (1.0 + 1e-9)
