"""The trainer: a network, its loss and its optimizer, trained on ready batches.

:class:`Trainer` takes a network, a loss and two datasets of ready batches. It knows nothing of records,
scenes or recipes; :meth:`euclid_polish.model.Model.train` builds those and hands them over. The parts of a
run have a module each: the compiled steps (:mod:`~euclid_polish.training.steps`), the checkpoints
(:mod:`~euclid_polish.training.checkpoints`), the guards (:mod:`~euclid_polish.training.spike_guard` and
:mod:`~euclid_polish.training.plateau`) and the loop (:mod:`~euclid_polish.training.training_run`).
"""

import random
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import tensorflow as tf
from tf_keras.losses import Loss, MeanAbsoluteError
from tf_keras.optimizers.schedules import PiecewiseConstantDecay
from tqdm import tqdm

from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training.checkpoints import RunCheckpoints
from euclid_polish.training.full_loss import FullLoss
from euclid_polish.training.inference import infer_checkpoint_asinh_knee
from euclid_polish.training.learning_rate import LearningRate
from euclid_polish.training.models.common import evaluate
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.plateau import PlateauGuard
from euclid_polish.training.progress import RunCallbacks
from euclid_polish.training.run_record import RunRecord
from euclid_polish.training.settings import ScheduleSettings
from euclid_polish.training.spike_guard import SPIKE_LIMITS
from euclid_polish.training.steps import GradientStep, TrainingSteps, feed_batches
from euclid_polish.training.training_run import (
    RunParts,
    RunPlan,
    TrainingRun,
    forget_restored_scores,
    open_training_log,
    score_restored_checkpoint,
)
from euclid_polish.training.validation import ScoreReader, Scores
from euclid_polish.training.window import WindowStatistics

#: Validation fields scored at each evaluation of a run.
DEFAULT_VALIDATE_IMAGES = 100


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed the global generators of Python, NumPy and TensorFlow.

    This fixes the order and the crops of the training data, and the initial weights of networks built
    afterwards. Results can still differ slightly between runs, because TensorFlow adds numbers in an order
    that depends on its threads, on a GPU above all.

    Parameters
    ----------
    seed : int
    deterministic : bool
        Also ask TensorFlow for operations with a fixed order. This is slower, and a few operations do not
        support it.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def stream_seed(seed: int, step: int) -> int:
    """Return the seed of the examples of a run that goes on at ``step``.

    It is ``seed`` at step 0. At any other step the examples are new ones, and the same for the same step.
    """
    if step == 0:
        return int(seed)
    return int(np.random.SeedSequence((int(seed), int(step))).generate_state(1)[0])


class Trainer:
    """Train one network on ready batches and keep its checkpoints.

    Four kinds of checkpoints are written: the best one in ``checkpoint_dir`` itself, by full loss or by PSNR,
    the one with the lowest mean absolute error in ``loss_best/``, the last two validations with the complete
    state of the run in ``last/``, and the end of the run in ``final/``. A trainer that finds checkpoints in
    the folder continues from them, from ``last/`` if it is there.

    Parameters
    ----------
    model : tf.keras.Model
    loss : callable
        ``loss(sr, hr)`` of two batches.
    learning_rate : float or callable
        A number, or a schedule that maps the step to the learning rate.
    checkpoint_dir : str
    min_learning_rate : float
        No step takes a smaller learning rate, whatever the schedule and the guards say.
    seed : int, optional
        Seeds all generators at the start of :meth:`train`, and is recorded. The initial weights are
        reproducible only if the generators are seeded before the network is built, as
        :class:`~euclid_polish.model.Model` does.
    deterministic : bool
        See :func:`seed_everything`.
    penalties : Penalties
        What is added to the loss. The isotropy penalty needs ``batch_stretch`` and ``knees``, because it
        compares electrons, and is saved with the checkpoints. The equivariance penalty needs ``knees``, and
        training batches that have real crops as a third element.
    full_loss : FullLoss, optional
        Measures the full loss at every validation; the checkpoint with the lowest one is the best. None: the
        one with the highest PSNR.
    plateau : PlateauGuard, optional
        Cuts the learning rate when validation stalls.
    resume_track : {"latest", "psnr"}
        Which checkpoint to continue from, see :meth:`restore`.
    provenance_fields : dict, optional
        Settings of the run, for its provenance record.
    provenance_store : ProvStore, optional
        Where that record goes. None: the store of the lab's checkout, ``data/_prov``.
    knees : sequence of float, optional
        Electrons. Input knees of EuclidPOLISH, which outputs electrons. Validation scores every knee by
        itself and averages. None for POLISH.
    asinh_knee : float, optional
        Electrons. Knee of POLISH, to compute the PSNR in electrons. None: the one recorded
        in ``checkpoint_dir``, else the default of the bands.
    band_names : sequence of str
        Names of the output bands, for the log.
    jit_compile : bool
        Compile the gradient step with XLA. The weight norms of the network must be initialized
        (``wdsr(eager_weight_norm_init=True)``).
    batch_stretch : callable, optional
        ``(lr, hr) -> (lr, hr)``, applied to every training batch inside the gradient step. With it, training
        batches are in electrons and the stretch at several knees runs on the GPU. Validation batches always
        come stretched.
    steps_per_call : int
        Training steps per call into TensorFlow. More than 1 keeps the GPU from waiting for Python. The
        training is the same step for step.
    device_prefetch : bool
        Copy batches to the GPU ahead of time. No effect without a GPU.
    optimizer : {"muon"}, optional
        Train the kernels with :class:`~euclid_polish.training.muon.Muon`. None: Adam for all weights.

    Attributes
    ----------
    parts : RunParts
        The parts that a run drives: steps, checkpoints, learning rate, guards, penalties and records.
    checkpoint_dir : str
    checkpoints : RunCheckpoints
        The kinds of checkpoints: ``best``, ``loss_best``, ``last`` and ``final``.

    Notes
    -----
    The logged ``loss`` does not include the penalties.
    """

    def __init__(
        self,
        model: tf.keras.Model,
        loss: Loss | Callable[[tf.Tensor, tf.Tensor], tf.Tensor] = MeanAbsoluteError(),
        learning_rate: float | Callable[[tf.Tensor], float | tf.Tensor] = (
            PiecewiseConstantDecay(boundaries=[200000], values=[1e-3, 5e-4])
        ),
        checkpoint_dir: str = './ckpt/wdsr',
        *,
        min_learning_rate: float = ScheduleSettings.plateau_lr_min_lr,
        seed: int | None = None,
        deterministic: bool = False,
        penalties: Penalties = Penalties(),
        full_loss: FullLoss | None = None,
        plateau: PlateauGuard | None = None,
        resume_track: str = "latest",
        provenance_fields: dict[str, object] | None = None,
        provenance_store: ProvStore | None = None,
        knees: Sequence[float] | None = None,
        asinh_knee: float | None = None,
        band_names: Sequence[str] = EUCLID.band_names,
        jit_compile: bool = False,
        batch_stretch: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]] | None = None,
        steps_per_call: int = 1,
        device_prefetch: bool = False,
        optimizer: str | None = None,
    ) -> None:
        if resume_track not in ("latest", "psnr"):
            raise ValueError(f"resume_track must be 'latest' or 'psnr', "
                             f"got {resume_track!r}")
        self.checkpoint_dir = checkpoint_dir
        self._seed = seed
        self._deterministic = deterministic
        self._device_prefetch = device_prefetch

        penalties.check_inputs(raw_batches=batch_stretch is not None, output_electrons=bool(knees))
        rate = LearningRate(learning_rate, min_learning_rate, optimizer)
        self._full_loss = full_loss
        self.checkpoints = RunCheckpoints(checkpoint_dir, model, rate.optimizer, penalties.isotropy,
                                          by_full_loss=full_loss is not None, real_grid=penalties.real_grid,
                                          teacher=penalties.teacher)
        window = WindowStatistics(SPIKE_LIMITS.warmup_steps)
        self._gradient_step = GradientStep(model, rate.optimizer, loss, penalties, batch_stretch,
                                           jit_compile=jit_compile)
        self.parts = RunParts(
            training=TrainingSteps(self.checkpoint.step, self._gradient_step, penalties, window, rate,
                                   per_call=steps_per_call),
            window=window, learning_rate=rate, checkpoints=self.checkpoints, penalties=penalties,
            plateau=plateau, spike_limits=SPIKE_LIMITS,
            record=RunRecord(checkpoint_dir, provenance_store, dict(provenance_fields or {})),
            band_names=tuple(band_names))

        self._knees = tuple(float(q) for q in knees) if knees else None
        if asinh_knee is None:
            asinh_knee = infer_checkpoint_asinh_knee(checkpoint_dir)
        self._asinh_knee = float(asinh_knee) if asinh_knee is not None else None
        self._scores = ScoreReader(model, band_names, self._knees, full_loss=full_loss is not None,
                                   real_grid=penalties.real_grid is not None)

        self.restore(resume_track)

    @property
    def model(self) -> tf.keras.Model:
        """The network."""
        return self.checkpoint.model

    @property
    def checkpoint(self) -> tf.train.Checkpoint:
        """The state that is saved; :class:`~euclid_polish.training.checkpoints.RunCheckpoints` lists it."""
        return self.checkpoints.state

    def restore(self, track: str = "latest") -> None:
        """Continue from a saved checkpoint, if there is one.

        Parameters
        ----------
        track : {"latest", "psnr"}
            ``"latest"`` goes on from the last healthy validation in ``last/``, or in an older folder from the
            newer of the two best checkpoints. ``"psnr"`` takes the best checkpoint: after a collapse, the
            newest ones can hold the collapsed network.
        """
        self.checkpoints.resume(track)

    def train(
        self,
        train_dataset: tf.data.Dataset,
        valid_dataset: tf.data.Dataset,
        *,
        steps: int,
        evaluate_every: int,
        save_best_only: bool = True,
        validate_images: int = DEFAULT_VALIDATE_IMAGES,
        step_callback: Callable[[int, int], object] | None = None,
        step_callback_every: int = 50,
        eval_callback: Callable[[dict[str, Any]], object] | None = None,
        warn_callback: Callable[[str], object] | None = None,
        compute_resume_baseline: bool = True,
        milestones: Sequence[int] = (),
    ) -> int | None:
        """Train until ``steps`` steps are done.

        Parameters
        ----------
        train_dataset : tf.data.Dataset
            Batches ``(lr, hr)``, ``(lr, hr, real)`` or ``(lr, hr, real, pasted)``, see :meth:`train_step`.
            Training stops early if it ends.
        valid_dataset : tf.data.Dataset
            Stretched batches ``(lr, hr)``.
        steps : int
            Total steps, including those of a restored checkpoint.
        evaluate_every : int
            Steps between validations.
        save_best_only : bool
            Save only at a new best full loss or PSNR (``checkpoint_dir``) or mean absolute error
            (``loss_best/``). False: save both at every validation. ``last/`` is always saved.
        validate_images : int
            Largest number of validation batches.
        step_callback : callable, optional
            Called as ``step_callback(step, steps)`` every ``step_callback_every`` steps.
        step_callback_every : int
        eval_callback : callable, optional
            Called after every validation with its row of the log, plus ``total`` and ``saved``.
        warn_callback : callable, optional
            Called with a message when a guard acts or a run resumes.
        compute_resume_baseline : bool
            Score the restored checkpoint first. It is the score to beat, unless ``last/`` holds the one of
            the interrupted run. False: forget the scores, and let the first validation save. This is for an
            architecture or a validation set that has changed. No effect on a new run.
        milestones : sequence of int
            Steps, multiples of ``evaluate_every``, whose state is kept for good in
            ``milestones/step_<step>/``. Steps beyond ``steps`` are ignored.

        Returns
        -------
        int or None
            None if the run finished: it reached the last step, and it has a best checkpoint unless it was too
            short for a validation. Otherwise the step at which it ended, usually because it kept diverging
            after every cut of the learning rate.

        Raises
        ------
        ValueError
            If a milestone is not a positive multiple of ``evaluate_every``.
        """
        plan = RunPlan(steps=int(steps), evaluate_every=int(evaluate_every), save_best_only=save_best_only,
                       milestones=tuple(int(m) for m in milestones or ()))
        callbacks = RunCallbacks(step=step_callback, step_every=step_callback_every, validation=eval_callback,
                                 warn=warn_callback)
        checkpoints = self.checkpoints

        def validate() -> Scores:
            return self._validate(valid_dataset, validate_images)

        # Before any dataset draws a random number.
        self._seed_and_record(plan)
        start_step = checkpoints.step
        checkpoints.prune()
        if self.parts.plateau is not None:
            self.parts.plateau.start(start_step)
        if start_step > 0 and warn_callback is not None:
            warn_callback(f"resumed from checkpoint at step {start_step}")
        log = open_training_log(checkpoints.best.directory, self._scores.log_columns)
        if save_best_only and start_step > 0:
            if compute_resume_baseline:
                score_restored_checkpoint(checkpoints, validate, log, self.parts.record)
            else:
                forget_restored_scores(checkpoints)
        run = TrainingRun(self.parts, plan, callbacks, validate, log)
        return run.run(feed_batches(train_dataset, device_prefetch=self._device_prefetch))

    def _seed_and_record(self, plan: RunPlan) -> None:
        """Seed the generators and record the run with its seed. Does nothing without a seed."""
        if self._seed is None:
            return
        # A run that goes on from its complete state shall not draw the examples of its first steps again.
        step = self.checkpoints.step if self.checkpoints.resumed_complete else 0
        seed = stream_seed(self._seed, step)
        seed_everything(seed, deterministic=self._deterministic)
        tqdm.write(f"  [reproducibility] seed={self._seed}"
                   + (f"  (examples from step {step}: seed {seed})" if step else "")
                   + ("  (op-determinism on)" if self._deterministic else ""))
        self.parts.record.begin(seed=self._seed, deterministic=self._deterministic, steps=plan.steps,
                                 evaluate_every=plan.evaluate_every)

    def train_step(self, lr: tf.Tensor, hr: tf.Tensor, real: tf.Tensor | None = None,
                   pasted: tf.Tensor | None = None) -> tuple[tf.Tensor, tf.Tensor]:
        """Run one training step.

        Parameters
        ----------
        lr, hr : tf.Tensor, shape (B, H, W, C)
            One batch, stretched, or in electrons with ``batch_stretch``.
        real : tf.Tensor, shape (N, S, S, C), electrons, optional
            Real LR crops for the equivariance penalty.
        pasted : tf.Tensor, shape (N, S, S, C), electrons, optional
            The same crops with artifacts, for their turned copies.

        Returns
        -------
        loss_value, gnorm : tf.Tensor
            Loss without the penalties, and the norm of the gradient before clipping.
        """
        return self.parts.training.one(lr, hr, real, pasted)

    def train_steps(self, batches: Iterator[Any], learning_rates: tf.Tensor) -> None:
        """Run one training step per entry of ``learning_rates``, each on the next batch of ``batches``."""
        self.parts.training.several(batches, learning_rates)

    def evaluate(self, dataset: tf.data.Dataset) -> dict[str, tf.Tensor]:
        """Score the network on a dataset of stretched batches.

        Returns
        -------
        dict of tf.Tensor
            ``psnr_stretched``, ``psnr_raw``, ``mae_stretched`` and ``psnr_band_stretched``, and
            ``psnr_knee`` for a network with several knees.
        """
        return evaluate(self.model, dataset, knees=self._knees, knee=self._asinh_knee)

    def _validate(self, valid_dataset: tf.data.Dataset, validate_images: int) -> Scores:
        """Score the network on the validation set.

        The baseline of a resumed run and every validation use this, so that their scores can be compared.
        """
        fields, full_loss = valid_dataset.take(validate_images), self._full_loss
        if full_loss is None:
            return self._scores.read(self.evaluate(fields))
        full_loss.reset()
        metrics = evaluate(self.model, fields, knees=self._knees, knee=self._asinh_knee,
                           observe=full_loss.add)
        return self._scores.read(metrics, full_loss.read())
