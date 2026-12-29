"""The compiled training step, and the calls that run one or many of them."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import tensorflow as tf
from tf_keras.losses import Loss

from euclid_polish.training.data import TRAIN_PREFETCH_BATCHES
from euclid_polish.training.equivariance import dihedral, pre_head_view, step_code
from euclid_polish.training.learning_rate import LearningRate
from euclid_polish.training.muon import Muon
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.window import StepResult, WindowStatistics

#: Gradients with a larger global norm are scaled down to this one. ``math.inf`` turns it off.
GRAD_CLIP_NORM = 5.0


def clipped(gradients: Sequence[Any], *, each: bool) -> tuple[list[Any], tf.Tensor]:
    """Return the gradients scaled down to :data:`GRAD_CLIP_NORM`, and their common norm before that.

    Parameters
    ----------
    gradients : sequence of tf.Tensor or None
    each : bool
        Clip every array by itself, and not all together. It is for Muon: the isotropy penalty pulls at a few
        small arrays of the last layers, and clipped together it would shrink the gradients of the kernels, by
        another factor at every step. Muon then learns less than Adam. Adam in turn learns less with ``each``.
    """
    if not each:
        return tf.clip_by_global_norm(gradients, clip_norm=GRAD_CLIP_NORM)
    return ([None if g is None else tf.clip_by_norm(g, GRAD_CLIP_NORM) for g in gradients],
            tf.linalg.global_norm(gradients))


def equivariance_turn(step: tf.Tensor, every: int) -> tf.Tensor:
    """Return the element of D4 for the equivariance penalty at ``step``, if it is used every ``every`` steps.

    It counts the steps with the penalty. Counting all would leave out elements if ``every`` is 7.
    """
    return step_code(tf.math.floordiv(tf.cast(step, tf.int64), int(every)))


class GradientStep:
    """Run the network, the loss, the penalties and the Adam update on one batch.

    Parameters
    ----------
    model : tf.keras.Model
    optimizer : tf.keras.optimizers.Optimizer
    loss : callable
        ``loss(sr, hr)`` of two batches.
    penalties : Penalties
    batch_stretch : callable, optional
        ``(lr, hr) -> (lr, hr)``, applied to the batch first. The penalties see the batch before it.
    jit_compile : bool
        Compile the step with XLA.

    Attributes
    ----------
    run : callable
        ``run(lr, hr, real, code, weight, pasted=None)`` returns a
        :class:`~euclid_polish.training.window.StepResult`. ``code`` and ``weight`` are the element of D4 and
        the weight of the equivariance penalty on ``real``; ``real=None`` skips it, and the grid penalty with
        it. ``pasted`` is ``real`` with artifacts, for the turned copies.
    """

    def __init__(self, model: tf.keras.Model, optimizer: tf.keras.optimizers.Optimizer,
                 loss: Loss | Callable[[tf.Tensor, tf.Tensor], tf.Tensor], penalties: Penalties,
                 batch_stretch: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]] | None,
                 *, jit_compile: bool) -> None:
        self._model = model
        self._optimizer = optimizer
        self._loss = loss
        self._penalties = penalties
        self._batch_stretch = batch_stretch
        # The equivariance penalty scores the stretched output before a learned-knee head.
        self._stretched_net = model if penalties.equivariance is None else pre_head_view(model)
        self.run = tf.function(self._run, jit_compile=True) if jit_compile else self._run
        # Hundreds of small operations, which a GPU would otherwise start one by one.
        self._follow = tf.function(self._teach, jit_compile=True) if jit_compile else self._teach

    def teach(self, step: tf.Tensor) -> None:
        """Take the weights after ``step`` steps into the teacher, if there is one."""
        if self._penalties.teacher is not None:
            # As a float: a step compiled with XLA cannot read the int32 counter on a GPU.
            self._follow(tf.cast(step, tf.float32))

    def _teach(self, step: tf.Tensor) -> None:
        assert self._penalties.teacher is not None                  # teach calls this with a teacher only
        self._penalties.teacher.follow(self._model, step)

    def _run(self, lr: tf.Tensor, hr: tf.Tensor, real: tf.Tensor | None, code: tf.Tensor,
             weight: tf.Tensor, pasted: tf.Tensor | None = None) -> StepResult:
        penalties = self._penalties
        hr_electrons = hr
        if self._batch_stretch is not None:
            lr, hr = self._batch_stretch(lr, hr)
        # Before the tape, which would otherwise keep what a gradient of the teacher needs.
        target = (None if penalties.teacher is None or real is None
                  else penalties.teacher.target(real, self._model))
        with tf.GradientTape() as tape:
            sr = self._model(lr, training=True)
            loss_value = penalties.add_nonneg(self._loss(sr, hr), sr)
            objective = loss_value
            isotropy = tf.constant(0.0)
            if penalties.isotropy is not None:
                isotropy = penalties.isotropy.penalty(sr, hr_electrons)
                objective = objective + penalties.isotropy_weight * isotropy
            equivariance, real_grid = tf.constant(0.0), tf.constant(0.0)
            if penalties.equivariance is not None and real is not None:
                seen = None
                if penalties.teacher is None:
                    output = penalties.equivariance.outputs(self._stretched_net, real, code, pasted)
                    equivariance = penalties.equivariance.penalty_of(real, output, code, pasted_e=pasted)
                else:
                    seen = penalties.teacher.harder_views(real, code)
                    output = penalties.equivariance.outputs_of(self._stretched_net, seen)
                    equivariance = penalties.equivariance.penalty_of(real, output, code, target)
                objective = objective + weight * equivariance
                if penalties.real_grid is not None:
                    if seen is None:                        # sorted by the light of the sky alone
                        seen = tf.concat([real, dihedral(real, code)], axis=0)
                    real_grid = penalties.real_grid.penalty(seen, output)
                    objective = objective + weight * penalties.real_grid_share * real_grid

        gradients = tape.gradient(objective, self._model.trainable_variables)
        gradients, gnorm = clipped(gradients, each=isinstance(self._optimizer, Muon))
        self._optimizer.apply_gradients(zip(gradients, self._model.trainable_variables, strict=False))
        return StepResult(loss_value, gnorm, isotropy, equivariance, real_grid)


def call_length(step: int, *, start_step: int, steps: int, per_call: int, evaluate_every: int,
                callback_every: int) -> int:
    """Return how many steps the next call into TensorFlow runs from ``step``.

    It never passes the end of the run, a validation or a step at which the callback is due; with
    ``callback_every`` 0 there is none. The first step runs alone, so that its callback comes at once.
    """
    if step == start_step:
        return 1
    n = min(int(per_call), int(steps) - step, int(evaluate_every) - step % int(evaluate_every))
    if callback_every and callback_every > 0:
        n = min(n, int(callback_every) - step % int(callback_every))
    return max(1, n)


def feed_batches(dataset: tf.data.Dataset, *, device_prefetch: bool) -> Iterator[Any]:
    """Return an iterator over the batches, on the GPU and filled ahead with ``device_prefetch``."""
    gpus = tf.config.list_logical_devices("GPU") if device_prefetch else []
    if not gpus:
        return iter(dataset)
    device = gpus[0].name
    on_device = dataset.apply(tf.data.experimental.copy_to_device(device))
    # The iterator must be made on the device it copies to.
    with tf.device(device):
        return iter(on_device.prefetch(TRAIN_PREFETCH_BATCHES))


class TrainingSteps:
    """Run training steps, count them and collect their statistics.

    Parameters
    ----------
    counter : tf.Variable
        The step counter, which the checkpoints hold.
    gradient_step : GradientStep
    penalties : Penalties
    window : WindowStatistics
    learning_rate : LearningRate
    per_call : int
        Training steps per call into TensorFlow.
    """

    def __init__(self, counter: tf.Variable, gradient_step: GradientStep, penalties: Penalties,
                 window: WindowStatistics, learning_rate: LearningRate, *, per_call: int) -> None:
        if int(per_call) < 1:
            raise ValueError(f"steps_per_call must be at least 1, got {per_call!r}")
        self.per_call = int(per_call)
        self._counter = counter
        self._gradient_step = gradient_step
        self._penalties = penalties
        self._window = window
        self._learning_rate = learning_rate

    def advance(self, batches: Iterator[Any], step: int, n: int) -> None:
        """Run the ``n`` steps after ``step`` on the next batches, each at its own learning rate.

        Raises
        ------
        StopIteration or tf.errors.OutOfRangeError
            If the batches end.
        """
        rate = self._learning_rate
        if self.per_call == 1:
            if rate.changes:
                rate.apply(step + 1)
            self.one(*next(batches))
        else:
            rates = [rate.at(s) for s in range(step + 1, step + n + 1)]
            self.several(batches, tf.constant(rates, tf.float32))

    @tf.function
    def one(self, lr: tf.Tensor, hr: tf.Tensor, real: tf.Tensor | None = None,
            pasted: tf.Tensor | None = None) -> tuple[tf.Tensor, tf.Tensor]:
        """Run one step; see :meth:`euclid_polish.training.trainer.Trainer.train_step`."""
        return self._step(lr, hr, real, pasted)

    @tf.function(reduce_retracing=True)
    def several(self, batches: Iterator[Any], learning_rates: tf.Tensor) -> None:
        """Run one step per entry of ``learning_rates``, each on the next batch of ``batches``."""
        for i in tf.range(tf.shape(learning_rates)[0]):
            # One step at a time: a step never starts before the last ends.
            tf.autograph.experimental.set_loop_options(parallel_iterations=1)
            batch = next(batches)
            self._learning_rate.optimizer.learning_rate.assign(learning_rates[i])
            self._step(*batch)

    def _step(self, lr: tf.Tensor, hr: tf.Tensor, real: tf.Tensor | None = None,
              pasted: tf.Tensor | None = None) -> tuple[tf.Tensor, tf.Tensor]:
        """Run the gradient step, advance the counter and add to the statistics."""
        run = self._gradient_step.run
        # The int32 step counter lives in host memory, which a step compiled with XLA cannot read on a GPU.
        every = self._penalties.equivariance_every
        code = equivariance_turn(self._counter, every)
        weight = self._penalties.equivariance_weight_at(self._counter)
        if self._penalties.equivariance is not None and real is not None:
            # XLA cannot compile the network inside a cond, so the cond chooses between two compiled steps.
            # Before the ramp, the one without the penalty saves a forward pass.
            result = tf.cond(weight > 0.0,
                             lambda: run(lr, hr, real, code, weight, pasted),
                             lambda: run(lr, hr, None, code, weight))
            if every > 1:
                # The mean over all steps is then that over the steps with the penalty.
                result = result._replace(equivariance=float(every) * result.equivariance,
                                         real_grid=float(every) * result.real_grid)
        else:
            result = run(lr, hr, real, code, weight)

        # The counter waits for the step, so a step whose batch never came does not count.
        with tf.control_dependencies([result.loss, result.gnorm]):
            step = self._counter.assign_add(1)
            self._gradient_step.teach(step)
        self._window.add(result, step)
        return result.loss, result.gnorm
