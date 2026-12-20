"""Statistics of the training steps between two validations."""

from __future__ import annotations

from typing import NamedTuple

import tensorflow as tf


class StepResult(NamedTuple):
    """What one training step reports: scalars of type float32.

    ``loss`` is without the penalties, ``gnorm`` is the norm of the gradient before clipping, and the others
    are the penalties without their weights, 0 where one is off.
    """

    loss: tf.Tensor
    gnorm: tf.Tensor
    isotropy: tf.Tensor
    brightness: tf.Tensor
    equivariance: tf.Tensor


class Window(NamedTuple):
    """The steps since the last validation.

    ``loss``, ``gnorm_avg`` and the penalties are means. ``gnorm_max`` is the largest gradient norm.
    ``spike_norm`` is the largest one after the warmup, infinite if any was not finite; ``warmup_peak`` is the
    largest finite one of the warmup steps. Both are 0 without such steps.
    """

    loss: float
    gnorm_avg: float
    gnorm_max: float
    spike_norm: float
    warmup_peak: float
    isotropy: float
    brightness: float
    equivariance: float


def _zero() -> tf.Variable:
    return tf.Variable(tf.constant(0.0), trainable=False)


class WindowStatistics:
    """Add up the steps on the device, so that the loop does not wait for the GPU after every step.

    Parameters
    ----------
    warmup_steps : int
        Steps at the start of training that the spike guard does not judge.

    Attributes
    ----------
    steps : tf.Variable
        Number of steps since the last :meth:`read`.
    """

    def __init__(self, warmup_steps: int) -> None:
        self._warmup_steps = warmup_steps
        # One sum per field of ``StepResult``.
        self._sums = tuple(_zero() for _ in StepResult._fields)
        self._gnorm_max = _zero()
        self._spike_norm = _zero()
        self._warmup_peak = _zero()
        self.steps = _zero()

    def add(self, result: StepResult, step: tf.Tensor) -> None:
        """Add the step with number ``step``. Runs inside the compiled step."""
        for total, value in zip(self._sums, result, strict=True):
            total.assign_add(value)
        gnorm = result.gnorm
        self._gnorm_max.assign(tf.maximum(self._gnorm_max, gnorm))
        self.steps.assign_add(1.0)
        # NaN would disappear in ``tf.maximum``, so it counts as infinite.
        watched = tf.where(tf.math.is_finite(gnorm), gnorm, float("inf"))
        watched = tf.where(step > self._warmup_steps, watched, 0.0)
        self._spike_norm.assign(tf.maximum(self._spike_norm, watched))
        early = tf.where(tf.math.is_finite(gnorm) & (step <= self._warmup_steps), gnorm, 0.0)
        self._warmup_peak.assign(tf.maximum(self._warmup_peak, early))

    def read(self) -> Window:
        """Fetch the statistics and start a new window."""
        n = max(float(self.steps.numpy()), 1.0)
        loss, gnorm, isotropy, brightness, equivariance = (float(total.numpy()) / n for total in self._sums)
        window = Window(
            loss=loss, gnorm_avg=gnorm, gnorm_max=float(self._gnorm_max.numpy()),
            spike_norm=float(self._spike_norm.numpy()), warmup_peak=float(self._warmup_peak.numpy()),
            isotropy=isotropy, brightness=brightness, equivariance=equivariance)
        self.reset()
        return window

    def reset(self) -> None:
        """Forget the steps since the last validation."""
        for var in (*self._sums, self._gnorm_max, self._spike_norm, self._warmup_peak, self.steps):
            var.assign(0.0)
