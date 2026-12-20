"""The trainer: a network, its loss and its optimizer, trained on ready batches.

:class:`Trainer` takes a network, a loss and two datasets of ready batches. It knows nothing of records,
scenes or recipes; :meth:`euclid_polish.model.Model.train` builds those and hands them over. The parts of a
run have a module each: the compiled steps (:mod:`~euclid_polish.training.steps`), the checkpoints
(:mod:`~euclid_polish.training.checkpoints`), the guards (:mod:`~euclid_polish.training.spike_guard` and
:mod:`~euclid_polish.training.plateau`) and the loop (:mod:`~euclid_polish.training.training_run`).
"""

import contextlib
import random
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import tensorflow as tf
from tf_keras.losses import Loss, MeanAbsoluteError
from tf_keras.optimizers.schedules import PiecewiseConstantDecay
from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training.brightness import BrightnessConsistency

# The console imports ``prune_orphaned_checkpoints`` and the name of the log from here.
from euclid_polish.training.checkpoints import RunCheckpoints
from euclid_polish.training.checkpoints import prune_orphaned_checkpoints as prune_orphaned_checkpoints
from euclid_polish.training.equivariance import RealEquivariance
from euclid_polish.training.inference import infer_checkpoint_asinh_knee
from euclid_polish.training.isotropy import MultiScaleIsotropy, ResidualIsotropy
from euclid_polish.training.learning_rate import LearningRate
from euclid_polish.training.models.common import evaluate
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.plateau import PlateauGuard, PlateauLRReducer
from euclid_polish.training.progress import RunCallbacks
from euclid_polish.training.run_record import RunRecord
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
from euclid_polish.training.validation import TRAINING_LOG_FILENAME as TRAINING_LOG_FILENAME
from euclid_polish.training.validation import ScoreReader, Scores
from euclid_polish.training.window import WindowStatistics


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
        # Where TensorFlow cannot do it, the seed still applies.
        with contextlib.suppress(Exception):
            tf.config.experimental.enable_op_determinism()


class Trainer:
    """Train one network on ready batches and keep its checkpoints.

    Three kinds of checkpoints are written: the best by PSNR in ``checkpoint_dir`` itself, the best by
    validation loss in ``loss_best/``, and the last state in ``final/``. A trainer that finds checkpoints in
    the folder continues from them.

    Parameters
    ----------
    model : tf.keras.Model
    loss : callable
        ``loss(sr, hr)`` of two batches.
    learning_rate : float or callable
        A number, or a schedule that maps the step to the learning rate.
    checkpoint_dir : str
    nonneg_sr_weight : float
        Weight of ``mean(relu(-SR))``, added to the loss against negative flux. 0 turns it off. Negative
        values become rare, not impossible.
    seed : int, optional
        Seeds all generators at the start of :meth:`train`, and is recorded. The initial weights are
        reproducible only if the generators are seeded before the network is built, as
        :class:`~euclid_polish.model.Model` does.
    deterministic : bool
        See :func:`seed_everything`.
    plateau_lr_enabled : bool
        Cut the learning rate when validation stalls.
    plateau_lr_factor : float
        Factor of one cut.
    plateau_lr_patience, plateau_lr_cooldown : int
        Steps without progress before a cut, and steps to wait after it.
    plateau_lr_min_delta, plateau_lr_min_delta_rel : float
        Smallest change that counts as progress, absolute and relative.
    plateau_lr_min_lr : float
        The learning rate never goes below it.
    plateau_lr_metric : {"combined_loss", "psnr_stretched"}
        What has to make progress.
    plateau_rollback_min_gap : float
        Decibels. A stall this far below the best PSNR restores the best checkpoint.
    plateau_lr_recovery : bool
        Take back one cut at every new best PSNR.
    resume_track : {"latest", "psnr"}
        Which checkpoint to continue from, see :meth:`restore`.
    provenance_fields : dict, optional
        Settings of the run, for its provenance record.
    provenance_store : ProvStore, optional
        Where that record goes. None: the store of the lab's checkout, ``data/_prov``.
    knees : sequence of float, optional
        Electrons. Knees of a network that reads several. Validation scores every knee by itself and averages.
    output_knee : float, optional
        Electrons. Fixed knee of the output of a network with several input knees.
    output_electrons : bool
        The network outputs electrons, as one with a learned output knee does.
    asinh_knee : float, optional
        Electrons. Knee of a network with one knee, to compute the PSNR in electrons. None: the one recorded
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
    isotropy : ResidualIsotropy or MultiScaleIsotropy, optional
        Penalty on errors that prefer a direction (:mod:`euclid_polish.training.isotropy`). It is saved with
        the checkpoints. It needs ``batch_stretch`` and ``output_electrons``, because it compares electrons.
    isotropy_weight : float
    brightness : BrightnessConsistency, optional
        Penalty on light that Euclid would see to be wrong (:mod:`euclid_polish.training.brightness`), with
        the same needs. It enters the objective as ``stop_gradient(loss) * penalty``, a relative increase of
        the loss, and so has no weight.
    equivariance : RealEquivariance, optional
        Penalty on real sky (:mod:`euclid_polish.training.equivariance`). Training batches then have the real
        crops as a third element. It needs ``output_electrons``.
    equivariance_weight : float
    equivariance_ramp : (int, int)
        Steps at which the weight leaves 0 and at which it is full. ``(0, 0)``: full from the start.

    Attributes
    ----------
    parts : RunParts
        The parts that a run drives: steps, checkpoints, learning rate, guards, penalties and records.
    checkpoint_dir : str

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
        nonneg_sr_weight: float = Config.NONNEG_SR_WEIGHT,
        seed: int | None = None,
        deterministic: bool = False,
        plateau_lr_enabled: bool = Config.PLATEAU_LR_ENABLED,
        plateau_lr_factor: float = Config.PLATEAU_LR_FACTOR,
        plateau_lr_patience: int = Config.PLATEAU_LR_PATIENCE,
        plateau_lr_min_delta: float = Config.PLATEAU_LR_MIN_DELTA,
        plateau_lr_min_delta_rel: float = Config.PLATEAU_LR_MIN_DELTA_REL,
        plateau_lr_cooldown: int = Config.PLATEAU_LR_COOLDOWN,
        plateau_lr_min_lr: float = Config.PLATEAU_LR_MIN_LR,
        plateau_lr_metric: str = Config.PLATEAU_LR_METRIC,
        plateau_rollback_min_gap: float = Config.PLATEAU_ROLLBACK_MIN_GAP,
        plateau_lr_recovery: bool = Config.PLATEAU_LR_RECOVERY,
        resume_track: str = "latest",
        provenance_fields: dict[str, object] | None = None,
        provenance_store: ProvStore | None = None,
        knees: Sequence[float] | None = None,
        output_knee: float | None = None,
        output_electrons: bool = False,
        asinh_knee: float | None = None,
        band_names: Sequence[str] = Config.HR_TARGET_BAND_NAMES,
        jit_compile: bool = False,
        batch_stretch: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]] | None = None,
        steps_per_call: int = 1,
        device_prefetch: bool = False,
        isotropy: ResidualIsotropy | MultiScaleIsotropy | None = None,
        isotropy_weight: float = 0.0,
        brightness: BrightnessConsistency | None = None,
        equivariance: RealEquivariance | None = None,
        equivariance_weight: float = 0.0,
        equivariance_ramp: tuple[int, int] = (0, 0),
    ) -> None:
        if resume_track not in ("latest", "psnr"):
            raise ValueError(f"resume_track must be 'latest' or 'psnr', "
                             f"got {resume_track!r}")
        self.checkpoint_dir = checkpoint_dir
        self._seed = seed
        self._deterministic = bool(deterministic)
        self._device_prefetch = bool(device_prefetch)

        penalties = Penalties(
            nonneg_weight=float(nonneg_sr_weight), isotropy=isotropy, isotropy_weight=float(isotropy_weight),
            brightness=brightness, equivariance=equivariance, equivariance_weight=float(equivariance_weight),
            equivariance_ramp=equivariance_ramp)
        penalties.check_inputs(raw_batches=batch_stretch is not None, output_electrons=output_electrons)
        rate = LearningRate(learning_rate, plateau_lr_min_lr)
        self._checkpoints = RunCheckpoints(checkpoint_dir, model, rate.optimizer, isotropy)
        window = WindowStatistics(SPIKE_LIMITS.warmup_steps)
        self._gradient_step = GradientStep(model, rate.optimizer, loss, penalties, batch_stretch,
                                           jit_compile=jit_compile)
        plateau = None
        if plateau_lr_enabled:
            reducer = PlateauLRReducer(
                mode="max" if plateau_lr_metric == "psnr_stretched" else "min", patience=plateau_lr_patience,
                min_delta=plateau_lr_min_delta, min_delta_rel=plateau_lr_min_delta_rel,
                cooldown=plateau_lr_cooldown)
            plateau = PlateauGuard(
                reducer, metric=plateau_lr_metric, factor=float(plateau_lr_factor),
                rollback_min_gap=float(plateau_rollback_min_gap),
                rollback_min_evals=int(Config.PLATEAU_ROLLBACK_MIN_EVALS), recovery=plateau_lr_recovery)
        self.parts = RunParts(
            training=TrainingSteps(self.checkpoint.step, self._gradient_step, penalties, window, rate,
                                   per_call=steps_per_call),
            window=window, learning_rate=rate, checkpoints=self._checkpoints, penalties=penalties,
            plateau=plateau, spike_limits=SPIKE_LIMITS,
            record=RunRecord(checkpoint_dir, provenance_store, dict(provenance_fields or {})),
            band_names=tuple(band_names))

        self._knees = tuple(float(q) for q in knees) if knees else None
        self._output_knee = float(output_knee) if output_knee is not None else None
        self._output_electrons = bool(output_electrons)
        if asinh_knee is None:
            asinh_knee = infer_checkpoint_asinh_knee(checkpoint_dir)
        self._asinh_knee = float(asinh_knee) if asinh_knee is not None else None
        self._scores = ScoreReader(model, band_names, self._knees)

        self.restore(resume_track)

    @property
    def model(self) -> tf.keras.Model:
        """The network."""
        return self.checkpoint.model

    @property
    def checkpoint(self) -> tf.train.Checkpoint:
        """The state that is saved; :class:`~euclid_polish.training.checkpoints.RunCheckpoints` lists it."""
        return self._checkpoints.state

    @property
    def checkpoint_manager(self) -> tf.train.CheckpointManager:
        """The checkpoints with the best PSNR."""
        return self._checkpoints.best

    @property
    def loss_checkpoint_manager(self) -> tf.train.CheckpointManager:
        """The checkpoints with the lowest validation loss."""
        return self._checkpoints.loss_best

    @property
    def final_checkpoint_manager(self) -> tf.train.CheckpointManager:
        """The checkpoint of the last state."""
        return self._checkpoints.final

    def restore(self, track: str = "latest") -> None:
        """Continue from a saved checkpoint, if there is one.

        Parameters
        ----------
        track : {"latest", "psnr"}
            ``"latest"`` takes the newest checkpoint of both tracks. ``"psnr"`` takes the one with the best
            PSNR: after a collapse, the newest one by loss can hold the collapsed network.
        """
        self._checkpoints.resume(track)

    def train(
        self,
        train_dataset: tf.data.Dataset,
        valid_dataset: tf.data.Dataset,
        steps: int = 300000,
        evaluate_every: int = 1000,
        save_best_only: bool = True,
        validate_images: int = Config.DEFAULT_VALIDATE_IMAGES,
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
            Batches ``(lr, hr)`` or ``(lr, hr, real)``. Training stops early if it ends.
        valid_dataset : tf.data.Dataset
            Stretched batches ``(lr, hr)``.
        steps : int
            Total steps, including those of a restored checkpoint.
        evaluate_every : int
            Steps between validations.
        save_best_only : bool
            Save only at a new best PSNR (``checkpoint_dir``) or validation loss (``loss_best/``). False:
            save both at every validation.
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
            Score the restored checkpoint first, as the score to beat. False: forget its score, and let the
            first validation save. This is for an architecture or a validation set that has changed. No
            effect on a new run.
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
        checkpoints = self._checkpoints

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
                score_restored_checkpoint(checkpoints, validate, log)
            else:
                forget_restored_scores(checkpoints)
        run = TrainingRun(self.parts, plan, callbacks, validate, log)
        return run.run(feed_batches(train_dataset, device_prefetch=self._device_prefetch))

    def _seed_and_record(self, plan: RunPlan) -> None:
        """Seed the generators and record the run with its seed. Does nothing without a seed."""
        if self._seed is None:
            return
        seed_everything(self._seed, deterministic=self._deterministic)
        tqdm.write(f"  [reproducibility] seed={self._seed}"
                   + ("  (op-determinism on)" if self._deterministic else ""))
        self.parts.record.begin(seed=self._seed, deterministic=self._deterministic, steps=plan.steps,
                                 evaluate_every=plan.evaluate_every)

    def train_step(self, lr: tf.Tensor, hr: tf.Tensor,
                   real: tf.Tensor | None = None) -> tuple[tf.Tensor, tf.Tensor]:
        """Run one training step.

        Parameters
        ----------
        lr, hr : tf.Tensor, shape (B, H, W, C)
            One batch, stretched, or in electrons with ``batch_stretch``.
        real : tf.Tensor, shape (N, S, S, C), electrons, optional
            Real LR crops for the equivariance penalty.

        Returns
        -------
        loss_value, gnorm : tf.Tensor
            Loss without the penalties, and the norm of the gradient before clipping.
        """
        return self.parts.training.one(lr, hr, real)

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
        if self._knees:
            return evaluate(self.model, dataset, knees=self._knees, output_knee=self._output_knee,
                            output_electrons=self._output_electrons)
        return evaluate(self.model, dataset, knee=self._asinh_knee)

    def _validate(self, valid_dataset: tf.data.Dataset, validate_images: int) -> Scores:
        """Score the network on the validation set.

        The baseline of a resumed run and every validation use this, so that their scores can be compared.
        """
        return self._scores.read(self.evaluate(valid_dataset.take(validate_images)))
