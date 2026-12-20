"""The learning rate schedule of member training: a linear warmup, then a cosine decay.

The rate falls from the end of the warmup on. With a long stretch at the peak rate, networks stay on the
plateau where they only copy their upsampled input, until the rate comes down.

It is plain Python without TensorFlow; :class:`~euclid_polish.training.learning_rate.LearningRate` samples it
at every step.
"""

from __future__ import annotations

import math


def warmup_cosine_lr(
    step: int,
    *,
    peak_lr: float,
    final_lr: float,
    warmup_steps: int,
    total_steps: int,
    start_lr: float,
) -> float:
    """LR at ``step`` for a linear-warmup → cosine-decay schedule.

    * ``[0, warmup_steps)``      — linear ramp ``start_lr → peak_lr``.
    * ``[warmup_steps, total]``  — cosine decay ``peak_lr → final_lr``.
    * ``step >= total_steps``    — clamped at ``final_lr``.

    All rates are absolute (not multipliers). ``warmup_steps=0`` skips the ramp
    and starts the cosine at ``peak_lr``.
    """
    step = max(0, int(step))
    w = max(0, int(warmup_steps))
    total = max(w + 1, int(total_steps))
    if w > 0 and step < w:
        return start_lr + (peak_lr - start_lr) * (step / w)
    decay_steps = total - w
    t = min(1.0, (step - w) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * t))       # 1 → 0 over the decay
    return final_lr + (peak_lr - final_lr) * cosine


class WarmupCosineDecay:
    """The schedule of :func:`warmup_cosine_lr`, as ``Trainer(learning_rate=...)`` takes it.

    Parameters
    ----------
    peak_lr, final_lr : float
        Rates at the end of the warmup and at ``total_steps``.
    warmup_steps, total_steps : int
    start_lr : float, optional
        Rate of the first step. None: 5 % of the peak, because a rate of 0 would waste the step.
    """

    def __init__(
        self,
        *,
        peak_lr: float,
        final_lr: float,
        warmup_steps: int,
        total_steps: int,
        start_lr: float | None = None,
    ) -> None:
        self.peak_lr = float(peak_lr)
        self.final_lr = float(final_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.start_lr = (float(start_lr) if start_lr is not None
                         else 0.05 * self.peak_lr)

    def __call__(self, step) -> float:
        return warmup_cosine_lr(
            int(step),
            peak_lr=self.peak_lr, final_lr=self.final_lr,
            warmup_steps=self.warmup_steps, total_steps=self.total_steps,
            start_lr=self.start_lr,
        )

    def get_config(self) -> dict:
        return {
            "peak_lr": self.peak_lr, "final_lr": self.final_lr,
            "warmup_steps": self.warmup_steps, "total_steps": self.total_steps,
            "start_lr": self.start_lr,
        }
