"""The training loop: gradient step, validation, checkpoints and the guards against divergence.

:class:`Trainer` takes a network, a loss and two datasets of ready batches. It knows nothing of records,
scenes or recipes; :meth:`euclid_polish.model.Model.train` builds those and hands them over.
"""

import contextlib
import csv
import math
import os
import random
import re
import time
from collections import deque
from collections.abc import Callable, Sequence

import numpy as np
import tensorflow as tf
from tf_keras.losses import Loss, MeanAbsoluteError
from tf_keras.optimizers import Adam
from tf_keras.optimizers.schedules import PiecewiseConstantDecay
from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.observability.resource_sampler import read_process_rss_mb
from euclid_polish.observability.training_log import TrainingLog
from euclid_polish.provenance.checkpoint import (
    read_checkpoint_provenance,
    write_checkpoint_provenance,
)
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.gitinfo import capture_git
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import ConfigSnapshot, Process, Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training.brightness import BrightnessConsistency
from euclid_polish.training.equivariance import (
    RealEquivariance,
    pre_head_view,
    ramp_weight,
    step_code,
)
from euclid_polish.training.inference import infer_checkpoint_asinh_knee
from euclid_polish.training.isotropy import MultiScaleIsotropy, ResidualIsotropy
from euclid_polish.training.models.common import evaluate
from euclid_polish.training.models.output_knee import learned_output_knees
from euclid_polish.training.plateau import PlateauLRReducer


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


#: The CSV with one row per validation, written as the run goes, so that a killed job leaves its history.
TRAINING_LOG_FILENAME = TrainingLog.FILENAME
# PSNR of every Euclid band. They do not decide which checkpoint is kept.
PER_BAND_PSNR_COLUMNS = tuple(
    f"psnr_{name.lower()}" for name in Config.HR_TARGET_BAND_NAMES
)
#: Prefix of these columns for an instrument with other bands.
OTHER_BAND_PSNR_PREFIX = "psnr_band_"
TRAINING_LOG_COLUMNS  = (
    "step", "wall_time",
    # The training loss, averaged since the last validation.
    "loss",
    "psnr_stretched", "psnr_raw",
    *PER_BAND_PSNR_COLUMNS,
    "gnorm_avg", "gnorm_max", "clip_norm", "duration_s",
    # The mean absolute error of the stretched validation images, which the checkpoints in ``loss_best/``
    # follow. The name is part of the file format.
    "combined_loss",
    # "1" on the row that a resumed run writes before its first step: the score of the restored checkpoint on
    # the validation set of this run, which new checkpoints have to beat. Empty on the other rows.
    "is_baseline",
)

# Gradients with a larger global norm are scaled down to this one. ``math.inf`` turns it off.
GRAD_CLIP_NORM = float(Config.GRAD_CLIP_NORM)
# The spike guard restores the last checkpoint after a gradient spike. Skipping the step instead would freeze
# a network that has already diverged. See ``Config.GRAD_SPIKE_*``.
GRAD_SPIKE_SKIP_NORM = float(Config.GRAD_SPIKE_SKIP_NORM)
GRAD_SPIKE_SKIP_WARMUP_STEPS = int(Config.GRAD_SPIKE_SKIP_WARMUP_STEPS)
GRAD_SPIKE_MAX_ROLLBACKS = int(Config.GRAD_SPIKE_MAX_ROLLBACKS)
GRAD_SPIKE_MAX_LR_HALVINGS = int(Config.GRAD_SPIKE_MAX_LR_HALVINGS)
GRAD_SPIKE_RELATIVE = float(Config.GRAD_SPIKE_RELATIVE)
GRAD_SPIKE_BASELINE_WINDOWS = int(Config.GRAD_SPIKE_BASELINE_WINDOWS)


def spike_threshold(recent_peaks: Sequence[float]) -> float:
    """Return the gradient norm above which the next window counts as a spike.

    It is ``GRAD_SPIKE_RELATIVE`` times the median of the recent peaks, and at least ``GRAD_SPIKE_SKIP_NORM``.
    Networks with small knees have larger ordinary gradients, so one fixed bar would not fit all.

    Parameters
    ----------
    recent_peaks : sequence of float
        Largest gradient norm of each recent window. Values that are not finite are ignored.
    """
    finite = [float(p) for p in recent_peaks if math.isfinite(float(p))]
    if not finite:
        return GRAD_SPIKE_SKIP_NORM
    return max(GRAD_SPIKE_SKIP_NORM, GRAD_SPIKE_RELATIVE * float(np.median(finite)))


def resume_peak_seeds(log_path: str, start_step: int,
                      n: int = GRAD_SPIKE_BASELINE_WINDOWS) -> list[float]:
    """Return the recent gradient peaks of an interrupted run, from its training log.

    A resumed run has no windows of its own to set the spike bar with, and the fixed minimum would roll back a
    network whose ordinary gradients are larger.

    Parameters
    ----------
    log_path : str
        The ``training_log.csv``. A missing file gives an empty list.
    start_step : int
        Step of the restored checkpoint. Later rows belong to steps that are trained again and are ignored.
    n : int
        Number of peaks, counted back from ``start_step``.

    Returns
    -------
    list of float
        Largest gradient norm of each window after the warmup, oldest first.
    """
    if start_step <= 0 or not os.path.exists(log_path):
        return []
    by_step: dict[int, float] = {}
    try:
        with open(log_path, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    s = int(float(row.get("step") or ""))
                    g = float(row.get("gnorm_max") or "nan")
                except ValueError:
                    continue
                if str(row.get("is_baseline") or "").strip() in ("1", "True", "true"):
                    continue
                if (s > start_step or s <= GRAD_SPIKE_SKIP_WARMUP_STEPS
                        or not math.isfinite(g)):
                    continue
                by_step[s] = g
    except OSError:
        return []
    return [by_step[s] for s in sorted(by_step)[-n:]]


def _is_grad_spike(gnorm, step, threshold=GRAD_SPIKE_SKIP_NORM) -> bool:
    """Say whether a gradient norm, before clipping, is a spike: not finite, or above ``threshold``.

    Never in the warmup, where gradients are large anyway, nor with ``GRAD_SPIKE_SKIP_NORM`` at 0.
    """
    if GRAD_SPIKE_SKIP_NORM <= 0 or int(step) <= GRAD_SPIKE_SKIP_WARMUP_STEPS:
        return False
    g = float(gnorm)
    return (not math.isfinite(g)) or g > float(threshold)


def prune_orphaned_checkpoints(ckpt_dir: str) -> int:
    """Delete the checkpoint files of a folder that its index does not list, and return how many.

    ``CheckpointManager`` deletes only files that it wrote itself, so every interrupted and resumed run would
    leave its older ones behind.
    """
    state = tf.train.get_checkpoint_state(ckpt_dir)
    if state is None:
        return 0
    keep = {os.path.basename(p)
            for p in (state.all_model_checkpoint_paths or [])}
    keep.add(os.path.basename(state.model_checkpoint_path or ""))
    removed = 0
    stem_re = re.compile(r"^(ckpt-\d+)\.(index|data-\d+-of-\d+)$")
    for fn in os.listdir(ckpt_dir):
        m = stem_re.match(fn)
        if m is None or m.group(1) in keep:
            continue
        try:
            os.remove(os.path.join(ckpt_dir, fn))
            removed += 1
        except OSError:
            pass
    if removed:
        print(f"  ✓ pruned {removed} orphaned checkpoint file(s) in "
              f"{ckpt_dir} (pre-resume leftovers no manifest tracks)")
    return removed


def _plateau_recovery_step(lr_scale: float, factor: float,
                           cuts: int) -> tuple[float, int]:
    """Take back one plateau cut of the learning rate: return the new scale and the cuts that are left.

    Halvings by the spike guard are not counted in ``cuts`` and stay, because there the rate was too high.
    """
    if cuts <= 0:
        return lr_scale, 0
    return min(lr_scale / float(factor), 1.0), cuts - 1


def _plateau_wants_rollback(current_score, best_score, *, min_gap: float,
                            has_best_ckpt: bool, save_best_only: bool) -> bool:
    """Say whether a stalled score is so far below the best one that the best checkpoint should be restored.

    Near the best score, a smaller learning rate is enough. Far below it the network has collapsed, for
    example onto its bilinear skip, and a smaller rate would only settle it there.
    """
    if not save_best_only or not has_best_ckpt:
        return False
    try:
        cur, best = float(current_score), float(best_score)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(cur) and np.isfinite(best)):
        return False
    return (best - cur) >= float(min_gap)


def restore_keeping_loss_bar(checkpoint: tf.train.Checkpoint, path: str) -> None:
    """Restore weights, optimizer and step from ``path``, but keep the lower ``best_loss``.

    The checkpoint of the PSNR track has an older ``best_loss``. With it, worse weights could replace those in
    ``loss_best/``.
    """
    best_loss = float(checkpoint.best_loss.numpy())
    checkpoint.restore(path).expect_partial()
    checkpoint.best_loss.assign(
        min(best_loss, float(checkpoint.best_loss.numpy())))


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

    Notes
    -----
    The logged ``loss`` does not include the penalties.

    The names of the objects in the checkpoint (``step``, ``psnr``, ``best_loss``, ``optimizer``, ``model``,
    ``isotropy``) are the format of the files on disk.
    """

    def __init__(
        self,
        model,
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
    ):
        self.now = None
        self._batch_stretch = batch_stretch
        if isotropy is not None and (batch_stretch is None or not output_electrons):
            raise ValueError("the isotropy penalty compares electrons: it needs raw batches "
                             "(batch_stretch) and a model that outputs electrons")
        self._isotropy = isotropy
        self._isotropy_weight = float(isotropy_weight)
        if brightness is not None and (batch_stretch is None or not output_electrons):
            raise ValueError("the brightness penalty compares electrons: it needs raw batches "
                             "(batch_stretch) and a model that outputs electrons")
        self._brightness = brightness
        if equivariance is not None and not output_electrons:
            raise ValueError("the equivariance penalty compares electron outputs: it needs "
                             "a model that outputs electrons")
        if not float(equivariance_weight) >= 0.0:
            raise ValueError(f"equivariance_weight must be non-negative, got {equivariance_weight!r}")
        self._equivariance = equivariance
        self._equivariance_weight = float(equivariance_weight)
        start, full = (int(v) for v in equivariance_ramp)
        if not 0 <= start <= full:
            raise ValueError(f"equivariance_ramp must be 0 <= start <= full, got {equivariance_ramp!r}")
        self._equivariance_ramp = (start, full)
        # The penalty scores the stretched output before a learned-knee head.
        self._equivariance_net = None if equivariance is None else pre_head_view(model)
        if int(steps_per_call) < 1:
            raise ValueError(f"steps_per_call must be at least 1, got {steps_per_call!r}")
        self._steps_per_call = int(steps_per_call)
        self._device_prefetch = bool(device_prefetch)
        self._gradient_step = (tf.function(self._gradient_step_impl, jit_compile=True)
                               if jit_compile else self._gradient_step_impl)
        self.loss = loss
        self._knees = tuple(float(q) for q in knees) if knees else None
        self._output_knee = float(output_knee) if output_knee is not None else None
        self._output_electrons = bool(output_electrons)
        if asinh_knee is None:
            asinh_knee = infer_checkpoint_asinh_knee(checkpoint_dir)
        self._asinh_knee = float(asinh_knee) if asinh_knee is not None else None
        self._band_names = tuple(band_names)
        # The console reads the four columns of Euclid, so they are there even if the network has fewer bands.
        # Other bands have columns under their own names, with a prefix that keeps them apart from "psnr_raw".
        euclid = set(self._band_names) <= set(Config.HR_TARGET_BAND_NAMES)
        self._band_columns = {name: f"psnr_{name.lower()}" if euclid else OTHER_BAND_PSNR_PREFIX + name
                              for name in self._band_names}
        self._psnr_columns = PER_BAND_PSNR_COLUMNS if euclid else tuple(self._band_columns.values())
        first = TRAINING_LOG_COLUMNS.index(PER_BAND_PSNR_COLUMNS[0])
        self._log_columns = (*TRAINING_LOG_COLUMNS[:first], *self._psnr_columns,
                             *TRAINING_LOG_COLUMNS[first + len(PER_BAND_PSNR_COLUMNS):])
        self.nonneg_sr_weight = float(nonneg_sr_weight)
        self._provenance_fields = dict(provenance_fields or {})
        self._provenance_store = provenance_store
        # Adam gets a number, because the rate of an Adam built with a schedule cannot be set, and the guards
        # have to lower it. ``_apply_lr`` samples the schedule at every step.
        if isinstance(learning_rate, (int, float)):
            self._lr_schedule = None
            self._initial_lr  = float(learning_rate)
        else:
            self._lr_schedule = learning_rate
            self._initial_lr  = float(learning_rate(tf.constant(0, tf.int64)))
        # Factor on the schedule that the spike guard and the plateau guard lower.
        self._lr_scale = 1.0
        self._min_lr = float(plateau_lr_min_lr)
        self._plateau_lr_factor = float(plateau_lr_factor)
        self._plateau_lr_metric = str(plateau_lr_metric)
        self._plateau_rollback_min_gap = float(plateau_rollback_min_gap)
        self._plateau_lr_recovery = bool(plateau_lr_recovery)
        self._plateau_cuts = 0          # cuts by the plateau guard that can be taken back
        if resume_track not in ("latest", "psnr"):
            raise ValueError(f"resume_track must be 'latest' or 'psnr', "
                             f"got {resume_track!r}")
        self._resume_track = resume_track
        self._plateau = (
            PlateauLRReducer(
                mode="max" if self._plateau_lr_metric == "psnr_stretched" else "min",
                patience=int(plateau_lr_patience),
                min_delta=float(plateau_lr_min_delta),
                min_delta_rel=float(plateau_lr_min_delta_rel),
                cooldown=int(plateau_lr_cooldown),
            )
            if plateau_lr_enabled else None
        )
        # For the detector of a collapse: the step of the last best PSNR, and how many validations in a row
        # were far below it.
        self._psnr_best_step = 0
        self._gap_streak = 0
        # ``psnr`` and ``best_loss`` are the scores that a new checkpoint has to beat.
        self.checkpoint = tf.train.Checkpoint(
            step=tf.Variable(tf.constant(0)),
            psnr=tf.Variable(tf.constant(-1.0)),
            best_loss=tf.Variable(tf.constant(float("inf"))),
            optimizer=Adam(self._initial_lr),
            model=model,
            # Its moving average has to resume and roll back with the network.
            **({} if isotropy is None else {"isotropy": isotropy}),
        )
        self.checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=checkpoint_dir,
            max_to_keep=3,
        )
        # The same state, saved at the lowest validation loss. Loaders use the PSNR track unless asked.
        self.loss_checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=os.path.join(checkpoint_dir, "loss_best"),
            max_to_keep=3,
        )
        # The state at the end of the run. The two others stop when validation stops improving, and the rest
        # of the run would be lost.
        self.final_checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=os.path.join(checkpoint_dir, "final"),
            max_to_keep=1,
        )

        # Statistics of the steps since the last validation. They stay on the device, so that the loop does
        # not wait for the GPU after every step; ``_read_window`` fetches them once per validation.
        self._win_loss_sum = tf.Variable(0.0, trainable=False)
        self._win_gnorm_sum = tf.Variable(0.0, trainable=False)
        self._win_gnorm_max = tf.Variable(0.0, trainable=False)
        self._win_spike_norm = tf.Variable(0.0, trainable=False)
        self._win_warmup_peak = tf.Variable(0.0, trainable=False)
        self._win_isotropy_sum = tf.Variable(0.0, trainable=False)
        self._win_brightness_sum = tf.Variable(0.0, trainable=False)
        self._win_equivariance_sum = tf.Variable(0.0, trainable=False)
        self._win_steps = tf.Variable(0.0, trainable=False)

        self.checkpoint_dir = checkpoint_dir
        self._model_prov_id = None  # set at the first save
        self._seed = seed
        self._deterministic = bool(deterministic)
        self._training_run_id: ProvId | None = None

        self.restore(self._resume_track)

    @property
    def model(self):
        """The network."""
        return self.checkpoint.model

    def _store(self) -> ProvStore:
        return default_store() if self._provenance_store is None else self._provenance_store

    def _emit_checkpoint_provenance(self) -> None:
        """Write the identity of the network next to its checkpoints.

        A resumed run keeps the identity that is already there. A failure is only reported: training goes on,
        and the next save tries again.
        """
        try:
            if self._model_prov_id is None:
                existing = read_checkpoint_provenance(self.checkpoint_dir)
                self._model_prov_id = (
                    existing.id if existing is not None
                    else self._store().mint()
                )
            stamp = Stamp(id=self._model_prov_id,
                          produced_by=self._training_run_id, schema_version=3)
            write_checkpoint_provenance(self.checkpoint_dir, stamp)
            loss_dir = os.path.join(self.checkpoint_dir, "loss_best")
            if os.path.isdir(loss_dir):
                write_checkpoint_provenance(loss_dir, stamp)
        except Exception as exc:
            tqdm.write(f"  [provenance] checkpoint id not written: {exc}")

    def _begin_reproducible_run(self, *, steps: int, evaluate_every: int) -> None:
        """Seed the generators and record the run with its seed. Does nothing without a seed.

        A failure to write the record is only reported.
        """
        if self._seed is None:
            return
        seed_everything(self._seed, deterministic=self._deterministic)
        tqdm.write(f"  [reproducibility] seed={self._seed}"
                   + ("  (op-determinism on)" if self._deterministic else ""))
        try:
            store = self._store()
            run = Process.training(
                id=store.mint(),
                git=capture_git(),
                status="running",
                seed=self._seed,
                config=ConfigSnapshot("Training", {
                    "steps": int(steps),
                    "evaluate_every": int(evaluate_every),
                    "deterministic": self._deterministic,
                    **self._provenance_fields,
                }),
            )
            store.put(run)
            self._training_run_id = run.id
        except Exception as exc:  # noqa: BLE001
            tqdm.write(f"  [provenance] training run not recorded: {exc}")

    def _apply_lr(self, step) -> float:
        """Set the learning rate for ``step`` and return it.

        It assigns to a variable, so nothing is traced again. A restored checkpoint brings its own rate back,
        so this also runs after every rollback.
        """
        lr = self._lr_at(step)
        self.checkpoint.optimizer.learning_rate = lr
        return lr

    def _lr_at(self, step) -> float:
        """Return the learning rate for ``step``: the schedule times the factor of the guards."""
        if self._lr_schedule is not None:
            base = float(self._lr_schedule(tf.constant(int(step), tf.int64)))
        else:
            base = self._initial_lr
        return max(self._min_lr, base * self._lr_scale)

    def _feed(self, train_dataset):
        """Return an iterator over the batches, on the GPU and filled ahead with ``device_prefetch``."""
        gpus = tf.config.list_logical_devices("GPU") if self._device_prefetch else []
        if not gpus:
            return iter(train_dataset)
        device = gpus[0].name
        on_device = train_dataset.apply(tf.data.experimental.copy_to_device(device))
        # The iterator must be made on the device it copies to.
        with tf.device(device):
            return iter(on_device.prefetch(Config.TRAIN_PREFETCH_BATCHES))

    @staticmethod
    def _call_length(step: int, *, start_step: int, steps: int, per_call: int,
                     evaluate_every: int, callback_every: int) -> int:
        """Return how many steps the next call runs from ``step``.

        It never passes the end of the run, a validation or a step at which the callback is due. The first
        step runs alone, so that its callback comes at once.
        """
        if step == start_step:
            return 1
        n = min(int(per_call), int(steps) - step,
                int(evaluate_every) - step % int(evaluate_every))
        if callback_every and callback_every > 0:
            n = min(n, int(callback_every) - step % int(callback_every))
        return max(1, n)

    def _reset_window(self) -> None:
        for var in (self._win_loss_sum, self._win_gnorm_sum, self._win_gnorm_max,
                    self._win_spike_norm, self._win_warmup_peak, self._win_isotropy_sum,
                    self._win_brightness_sum, self._win_equivariance_sum,
                    self._win_steps):
            var.assign(0.0)

    def _read_window(self) -> dict:
        """Fetch the statistics since the last validation and reset them.

        ``spike_norm`` is the largest gradient norm after the warmup, infinite if any was not finite;
        ``warmup_peak`` is the largest finite one of the warmup steps.
        """
        n = max(float(self._win_steps.numpy()), 1.0)
        window = {
            "loss": float(self._win_loss_sum.numpy()) / n,
            "gnorm_avg": float(self._win_gnorm_sum.numpy()) / n,
            "gnorm_max": float(self._win_gnorm_max.numpy()),
            "spike_norm": float(self._win_spike_norm.numpy()),
            "warmup_peak": float(self._win_warmup_peak.numpy()),
            "isotropy": float(self._win_isotropy_sum.numpy()) / n,
            "brightness": float(self._win_brightness_sum.numpy()) / n,
            "equivariance": float(self._win_equivariance_sum.numpy()) / n,
        }
        self._reset_window()
        return window

    def _validate(self, valid_dataset, validate_images) -> dict:
        """Score the network on the validation set.

        The baseline of a resumed run and every validation use this, so that their scores can be compared.

        Returns
        -------
        dict
            ``psnr_str`` and ``psnr_raw`` (dB, stretched and in electrons), ``psnr_bands`` (columns of the
            log) and ``combined_loss`` (mean absolute error, stretched).
        """
        metrics  = self.evaluate(valid_dataset.take(validate_images))
        psnr_str = float(metrics["psnr_stretched"].numpy())
        psnr_raw = float(metrics["psnr_raw"].numpy())
        band_vals = metrics.get("psnr_band_stretched")
        psnr_bands: dict = dict.fromkeys(self._psnr_columns, "")
        if band_vals is not None:
            # Older networks return VIS alone, the first band.
            for name, v in zip(self._band_names, band_vals.numpy(), strict=False):
                psnr_bands[self._band_columns[name]] = float(v)
        knee_vals = metrics.get("psnr_knee")
        if knee_vals is not None and self._knees:
            tqdm.write("  per-knee PSNR (dB): " + " | ".join(
                f"{q:g} e⁻ {float(v):.2f}"
                for q, v in zip(self._knees, knee_vals.numpy(), strict=True)))
        learned = learned_output_knees(self.checkpoint.model)
        if learned is not None:
            tqdm.write("  learned output knee (e⁻): " + " | ".join(
                f"{band} {float(q):.3g}" for band, q in
                zip(self._band_names, learned, strict=False)))

        return {
            "psnr_str":      psnr_str,
            "psnr_raw":      psnr_raw,
            "psnr_bands":    psnr_bands,
            "combined_loss": float(metrics["mae_stretched"].numpy()),
        }

    def train(
        self,
        train_dataset,
        valid_dataset,
        steps=300000,
        evaluate_every=1000,
        save_best_only=True,
        validate_images=Config.DEFAULT_VALIDATE_IMAGES,
        step_callback=None,
        step_callback_every=50,
        eval_callback=None,
        warn_callback=None,
        compute_resume_baseline=True,
        milestones=(),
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
        milestones = sorted({int(m) for m in milestones or ()})
        if any(m <= 0 or m % int(evaluate_every) for m in milestones):
            raise ValueError(f"milestones must be positive multiples of evaluate_every "
                             f"({int(evaluate_every)}), got {milestones}")
        self._milestones = set(milestones)
        # Before any dataset draws a random number.
        self._begin_reproducible_run(steps=steps, evaluate_every=evaluate_every)

        ckpt_mgr = self.checkpoint_manager
        ckpt = self.checkpoint

        start_step = int(ckpt.step.numpy())
        prune_orphaned_checkpoints(ckpt_mgr.directory)
        prune_orphaned_checkpoints(self.loss_checkpoint_manager.directory)
        # Steps without a new best count from here, or a resumed run would look stalled at once.
        self._psnr_best_step = start_step
        self._gap_streak = 0
        if start_step > 0 and warn_callback is not None:
            warn_callback(f"resumed from checkpoint at step {start_step}")

        os.makedirs(ckpt_mgr.directory, exist_ok=True)
        train_log = TrainingLog(
            os.path.join(ckpt_mgr.directory, TRAINING_LOG_FILENAME),
            self._log_columns,
        )
        if train_log.rotated_backup:
            tqdm.write(
                f"  ↻ Rotated training log with stale header → "
                f"{os.path.basename(train_log.rotated_backup)} (new columns)"
            )

        if save_best_only and start_step > 0:
            if compute_resume_baseline:
                b = self._validate(valid_dataset, validate_images)
                ckpt.psnr.assign(b["psnr_str"])
                if np.isfinite(b["combined_loss"]):
                    ckpt.best_loss.assign(float(b["combined_loss"]))
                base_row = {
                    "step":               int(start_step),
                    "wall_time":          time.time(),
                    "loss":               "",
                    "psnr_stretched":     b["psnr_str"],
                    "psnr_raw":           b["psnr_raw"],
                    **b["psnr_bands"],
                    "gnorm_avg":          "",
                    "gnorm_max":          "",
                    "clip_norm":          float(GRAD_CLIP_NORM),
                    "duration_s":         "",
                    "combined_loss":      b["combined_loss"],
                    "is_baseline":        "1",
                }
                train_log.append(base_row)
                tqdm.write(
                    f"  ▏baseline (restored ckpt @ step {start_step}): "
                    f"PSNR str={b['psnr_str']:.3f} dB — bar to beat, no save"
                )
            else:
                ckpt.psnr.assign(float("-inf"))
                ckpt.best_loss.assign(float("inf"))
                tqdm.write(
                    "  ▏resume baseline disabled — save-best threshold reset; "
                    "this run overwrites the previous best on its first eval"
                )

        # A rollback also takes the step back, so the steps it undoes are trained again. The progress bar is
        # set by hand because it then moves backwards.
        pbar = tqdm(
            total=steps,
            initial=start_step,
            desc="Training",
            unit="step",
            ncols=120,
        )

        if self._isotropy is not None:
            iso = self._isotropy
            tqdm.write(f"  residual isotropy penalty: λ={self._isotropy_weight:g}, knee "
                       f"{iso.knee_e:g} e⁻, {iso.describe()}, moving average "
                       f"{iso.decay:g}, tolerance {iso.tolerance:g}")
        if self._brightness is not None:
            tqdm.write("  brightness consistency: × stop_gradient(loss), "
                       + self._brightness.describe())
        if self._equivariance is not None:
            start, full = self._equivariance_ramp
            tqdm.write(f"  real-sky equivariance: λ={self._equivariance_weight:g} "
                       f"(ramp steps {start}→{full}), " + self._equivariance.describe())

        self.now = time.perf_counter()
        n_rollbacks = 0   # rollbacks since the last LR halving
        n_halvings  = 0   # LR halvings this run (divergence guard)
        # Largest gradient norms of the last accepted windows: what is ordinary for this network.
        recent_peaks: deque[float] = deque(maxlen=GRAD_SPIKE_BASELINE_WINDOWS)
        recent_peaks.extend(resume_peak_seeds(train_log.path, start_step))
        if recent_peaks:
            tqdm.write(f"  spike baseline seeded from the training log: "
                       f"{len(recent_peaks)} peaks, bar "
                       f"{spike_threshold(recent_peaks):.3g}")
        # The compiled step advances ``ckpt.step``. The loop counts along in Python, because reading the
        # counter after every step would make the GPU and Python take turns.
        step = start_step
        self._reset_window()
        batches = self._feed(train_dataset)

        while step < steps:
            n = (1 if self._steps_per_call == 1 else self._call_length(
                step, start_step=start_step, steps=steps, per_call=self._steps_per_call,
                evaluate_every=evaluate_every,
                callback_every=step_callback_every if step_callback is not None else 0))
            try:
                if self._steps_per_call == 1:
                    if self._lr_schedule is not None or self._lr_scale != 1.0:
                        self._apply_lr(step + 1)
                    self.train_step(*next(batches))
                else:
                    self.train_steps(batches, tf.constant(
                        [self._lr_at(s) for s in range(step + 1, step + n + 1)], tf.float32))
            except (StopIteration, tf.errors.OutOfRangeError):
                # A dataset that does not repeat has ended.
                step = int(ckpt.step.numpy())
                pbar.n = max(0, step)
                pbar.refresh()
                break
            step += n
            pbar.update(n)

            # The first step always reports, to show that training has started.
            if step_callback is not None and (
                step == start_step + 1 or step % step_callback_every == 0
            ):
                step_callback(int(step), int(steps))

            if step % evaluate_every != 0:
                continue
            window = self._read_window()

            # The spike guard comes before validation, so that a network after a spike is never saved. Until
            # a window has been accepted there are no peaks to compare with. The first window may reach
            # beyond the warmup; the peak of its warmup steps then stands in, because the fixed minimum could
            # roll back a network with large ordinary gradients again and again.
            threshold = spike_threshold(
                recent_peaks if recent_peaks or window["warmup_peak"] <= 0.0
                else [window["warmup_peak"]])
            if _is_grad_spike(window["spike_norm"], step, threshold):
                n_rollbacks += 1
                outcome = ("restored last checkpoint" if ckpt_mgr.latest_checkpoint
                           else "no checkpoint to restore")
                msg = (f"⚠ gradient spike |g|={window['spike_norm']:.3g} in steps "
                       f"{step - evaluate_every + 1}–{step} — {outcome} "
                       f"(rollback {n_rollbacks}/{GRAD_SPIKE_MAX_ROLLBACKS})")
                tqdm.write("  " + msg)
                if warn_callback is not None:
                    warn_callback(msg)
                if ckpt_mgr.latest_checkpoint:
                    restore_keeping_loss_bar(
                        self.checkpoint, ckpt_mgr.latest_checkpoint)
                step = int(ckpt.step.numpy())
                self._apply_lr(step)
                pbar.n = max(0, step)
                pbar.refresh()
                if step_callback is not None:
                    step_callback(step, int(steps))
                self._reset_window()
                # The step went back, so the plateau guard has to start counting from it.
                if self._plateau is not None:
                    self._plateau.reset(step)
                self._psnr_best_step = min(self._psnr_best_step, step)
                self._gap_streak = 0
                # Repeated spikes mean that the learning rate is too high.
                if n_rollbacks >= GRAD_SPIKE_MAX_ROLLBACKS:
                    n_halvings += 1
                    self._lr_scale *= 0.5
                    n_rollbacks = 0
                    new_lr = self._apply_lr(step)
                    hmsg = (f"↓ {GRAD_SPIKE_MAX_ROLLBACKS} rollbacks — halved "
                            f"learning rate to {new_lr:.3g} "
                            f"(halving {n_halvings}/{GRAD_SPIKE_MAX_LR_HALVINGS})"
                            f" and continuing")
                    tqdm.write("  " + hmsg)
                    if warn_callback is not None:
                        warn_callback(hmsg)
                    if n_halvings > GRAD_SPIKE_MAX_LR_HALVINGS:
                        abort = (f"✗ {n_halvings} LR halvings and still "
                                 f"diverging — aborting. The setup is unstable; "
                                 f"check the data/loss scale.")
                        tqdm.write("  " + abort)
                        if warn_callback is not None:
                            warn_callback(abort)
                        break
                continue

            loss_value  = window["loss"]
            gnorm_avg   = window["gnorm_avg"]
            gnorm_peak  = window["gnorm_max"]
            if step in self._milestones:
                self._save_milestone(step)

            # A window that touches the warmup counts with its largest norm, so that the first windows after
            # the warmup have something to be compared with.
            if step - evaluate_every >= GRAD_SPIKE_SKIP_WARMUP_STEPS:
                recent_peaks.append(float(window["spike_norm"]))
            else:
                recent_peaks.append(float(window["gnorm_max"]))

            v = self._validate(valid_dataset, validate_images)
            psnr_str = v["psnr_str"]
            psnr_raw = v["psnr_raw"]
            combined_loss = v["combined_loss"]

            duration = time.perf_counter() - self.now
            pbar.set_postfix(
                loss=f"{loss_value:.3f}",
                PSNRs=f"{psnr_str:.2f}",
                PSNRr=f"{psnr_raw:.2f}",
            )
            status = (
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"Step {step}/{steps}: loss = {loss_value:.4f}, "
                f"PSNR(str/raw) = {psnr_str:.3f}/{psnr_raw:.3f} dB"
                f", |g| avg/max = {gnorm_avg:.3g}/{gnorm_peak:.3g} "
                f"({duration:.2f}s)"
            )
            # Memory of the process, to see a leak. It comes after the fields that log parsers read.
            rss_mb = read_process_rss_mb()
            if rss_mb is not None:
                status += f", host RSS {rss_mb / 1024:.1f} GB"
            if self._isotropy is not None:
                status += (f", isotropy penalty {window['isotropy']:.4f} (moving average "
                           + " ".join(f"{band} {float(e):.4f}" for band, e in
                                      zip(self._band_names, self._isotropy.excess(),
                                          strict=False))
                           + (f"; {self._isotropy.summary()}"
                              if isinstance(self._isotropy, MultiScaleIsotropy) else "") + ")")
            if self._brightness is not None:
                status += f", brightness penalty {window['brightness']:.4g}"
            if self._equivariance is not None:
                lam = float(ramp_weight(step, self._equivariance_weight, *self._equivariance_ramp))
                status += f", equivariance penalty {window['equivariance']:.4g} (λ {lam:.3g})"
            tqdm.write(status)

            row = {
                "step":           int(step),
                "wall_time":      time.time(),
                "loss":           float(loss_value),
                "psnr_stretched": psnr_str,
                "psnr_raw":       psnr_raw,
                **v["psnr_bands"],
                "gnorm_avg":      float(gnorm_avg),
                "gnorm_max":      float(gnorm_peak),
                "clip_norm":      float(GRAD_CLIP_NORM),
                "duration_s":     float(duration),
                "combined_loss":  combined_loss,
                "is_baseline":    "",
            }
            train_log.append(row)

            psnr_improved = (
                not save_best_only or psnr_str > ckpt.psnr)
            loss_improved = (
                not save_best_only or combined_loss < float(ckpt.best_loss))

            if eval_callback is not None:
                eval_callback({**row, "total": int(steps),
                               "saved": bool(psnr_improved or loss_improved)})

            if psnr_improved:
                ckpt.psnr.assign(psnr_str)
                ckpt_mgr.save()
                self._psnr_best_step = step
                self._gap_streak = 0
                tqdm.write(
                    f"  ✓ Checkpoint saved [best PSNR] "
                    f"(PSNR str={psnr_str:.3f}, raw={psnr_raw:.3f} dB)"
                )
                # A new best shows that the stall is over, so one cut is taken back. Without
                # ``save_best_only`` every validation would count as a new best.
                if (save_best_only and self._plateau_lr_recovery
                        and self._plateau_cuts > 0):
                    before = self._apply_lr(step)
                    self._lr_scale, self._plateau_cuts = \
                        _plateau_recovery_step(
                            self._lr_scale, self._plateau_lr_factor,
                            self._plateau_cuts)
                    after = self._apply_lr(step)
                    # Or the guard, which watches the loss, could cut the rate again in the same validation.
                    if self._plateau is not None:
                        self._plateau.reset(step)
                    rmsg = (f"↑ new best at reduced LR — raised learning "
                            f"rate back {before:.3g} → {after:.3g} "
                            f"({self._plateau_cuts} plateau cut(s) "
                            f"still applied)")
                    tqdm.write("  " + rmsg)
                    if warn_callback is not None:
                        warn_callback(rmsg)
            if loss_improved and np.isfinite(combined_loss):
                ckpt.best_loss.assign(combined_loss)
                self.loss_checkpoint_manager.save()
                tqdm.write(
                    f"  ✓ Checkpoint saved [best LOSS] → loss_best/ "
                    f"(combined_loss={combined_loss:.5f})"
                )

            if psnr_improved or loss_improved:
                self._emit_checkpoint_provenance()

            # Collapse: the PSNR is flat and far below the best one, while the loss may still creep down. It
            # must last for several validations, because one can be low by chance. The best checkpoint is
            # restored and the learning rate cut; a cut alone would settle the network where it is.
            if save_best_only and self._plateau is not None:
                below = _plateau_wants_rollback(
                    psnr_str, float(ckpt.psnr.numpy()),
                    min_gap=self._plateau_rollback_min_gap,
                    has_best_ckpt=bool(ckpt_mgr.latest_checkpoint),
                    save_best_only=save_best_only)
                self._gap_streak = self._gap_streak + 1 if below else 0
                stalled = (step - self._psnr_best_step
                           >= self._plateau.patience)
                before = self._apply_lr(step)
                floored = before <= self._min_lr * (1.0 + 1e-9)
                if (stalled and not floored and self._gap_streak
                        >= int(Config.PLATEAU_ROLLBACK_MIN_EVALS)):
                    best_score = float(ckpt.psnr.numpy())
                    self._lr_scale *= self._plateau_lr_factor
                    self._plateau_cuts += 1
                    restore_keeping_loss_bar(
                        self.checkpoint, ckpt_mgr.latest_checkpoint)
                    step = int(ckpt.step.numpy())
                    pbar.n = max(0, step)
                    pbar.refresh()
                    if step_callback is not None:
                        step_callback(step, int(steps))
                    self._reset_window()
                    self._plateau.reset(step)
                    self._psnr_best_step = step
                    self._gap_streak = 0
                    after = self._apply_lr(step)
                    pmsg = (f"↺ degenerate plateau (PSNR stalled "
                            f"≥{self._plateau.patience} steps at "
                            f"{float(psnr_str):.3f} vs best "
                            f"{best_score:.3f}) — restored best-PSNR "
                            f"checkpoint @ step {step} and reduced "
                            f"learning rate {before:.3g} → {after:.3g}")
                    tqdm.write("  " + pmsg)
                    if warn_callback is not None:
                        warn_callback(pmsg)

            # Plain plateau: only the learning rate is cut, down to its minimum.
            if self._plateau is not None:
                metric = (combined_loss
                          if self._plateau_lr_metric == "combined_loss"
                          else psnr_str)
                if self._plateau.should_reduce(step, metric):
                    before = self._apply_lr(step)
                    floored = before <= self._min_lr * (1.0 + 1e-9)
                    if not floored:
                        self._lr_scale *= self._plateau_lr_factor
                        self._plateau_cuts += 1
                        after = self._apply_lr(step)
                        pmsg = (f"↓ plateau ({self._plateau_lr_metric} "
                                f"flat for ≥{self._plateau.patience} "
                                f"steps) — reduced learning rate "
                                f"{before:.3g} → {after:.3g}")
                        tqdm.write("  " + pmsg)
                        if warn_callback is not None:
                            warn_callback(pmsg)

            self.now = time.perf_counter()

        pbar.close()
        self.final_checkpoint_manager.save()
        last_step = int(ckpt.step.numpy())
        tqdm.write(f"  ✓ Checkpoint saved [final] → final/ (step {last_step})")
        if last_step < steps:
            return last_step
        if ckpt_mgr.latest_checkpoint is None:
            if steps >= evaluate_every:
                return last_step
            tqdm.write(f"  no validation ran (steps={steps} < evaluate_every={evaluate_every}), so there is "
                       "no best checkpoint; only final/ was saved")
        return None

    def _save_milestone(self, step: int) -> str:
        """Keep the state at ``step`` in a checkpoint folder of its own, and return its path."""
        directory = os.path.join(self.checkpoint_manager.directory, "milestones", f"step_{int(step):09d}")
        path = tf.train.CheckpointManager(self.checkpoint, directory=directory,
                                          max_to_keep=1).save(checkpoint_number=int(step))
        tqdm.write(f"  ✓ Milestone kept → {os.path.relpath(path, self.checkpoint_manager.directory)}")
        return path

    @tf.function
    def train_step(self, lr, hr, real=None):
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
        return self._train_step_impl(lr, hr, real)

    @tf.function(reduce_retracing=True)
    def train_steps(self, batches, learning_rates):
        """Run one training step per entry of ``learning_rates``, each on the next batch of ``batches``."""
        for i in tf.range(tf.shape(learning_rates)[0]):
            # One step at a time: a step never starts before the last ends.
            tf.autograph.experimental.set_loop_options(parallel_iterations=1)
            batch = next(batches)
            self.checkpoint.optimizer.learning_rate.assign(learning_rates[i])
            self._train_step_impl(*batch)

    def _train_step_impl(self, lr, hr, real=None):
        """Run the gradient step, advance the counter and add to the statistics."""
        # The int32 step counter lives in host memory, which a step compiled with XLA cannot read on a GPU.
        code = step_code(self.checkpoint.step)
        lam = ramp_weight(self.checkpoint.step, self._equivariance_weight, *self._equivariance_ramp)
        if self._equivariance is not None and real is not None:
            # XLA cannot compile the network inside a cond, so the cond chooses between two compiled steps.
            # Before the ramp, the one without the penalty saves a forward pass.
            outputs = tf.cond(lam > 0.0,
                              lambda: self._gradient_step(lr, hr, real, code, lam),
                              lambda: self._gradient_step(lr, hr, None, code, lam))
        else:
            outputs = self._gradient_step(lr, hr, real, code, lam)
        loss_value, gnorm, isotropy, brightness, equivariance = outputs

        # The counter waits for the step, so a step whose batch never came does not count.
        with tf.control_dependencies([loss_value, gnorm]):
            step = self.checkpoint.step.assign_add(1)
        self._update_window(loss_value, gnorm, step, isotropy, brightness, equivariance)
        return loss_value, gnorm

    def _update_window(self, loss_value, gnorm, step, isotropy=0.0, brightness=0.0,
                       equivariance=0.0):
        """Add one step to the statistics."""
        self._win_loss_sum.assign_add(loss_value)
        self._win_equivariance_sum.assign_add(equivariance)
        self._win_isotropy_sum.assign_add(isotropy)
        self._win_brightness_sum.assign_add(brightness)
        self._win_gnorm_sum.assign_add(gnorm)
        self._win_gnorm_max.assign(tf.maximum(self._win_gnorm_max, gnorm))
        self._win_steps.assign_add(1.0)
        # NaN would disappear in ``tf.maximum``, so it counts as infinite.
        watched = tf.where(tf.math.is_finite(gnorm), gnorm, float("inf"))
        watched = tf.where(step > GRAD_SPIKE_SKIP_WARMUP_STEPS, watched, 0.0)
        self._win_spike_norm.assign(tf.maximum(self._win_spike_norm, watched))
        early = tf.where(tf.math.is_finite(gnorm) & (step <= GRAD_SPIKE_SKIP_WARMUP_STEPS),
                         gnorm, 0.0)
        self._win_warmup_peak.assign(tf.maximum(self._win_warmup_peak, early))

    def _gradient_step_impl(self, lr, hr, real=None, code=None, lam=None):
        """Run the network, the loss, the penalties and the Adam update.

        Returns the loss without the penalties, the norm of the gradient before clipping, and the three
        penalties. ``code`` and ``lam`` are the element of D4 and the weight for the equivariance penalty on
        ``real``; ``real=None`` skips it.
        """
        hr_electrons = hr
        if self._batch_stretch is not None:
            lr, hr = self._batch_stretch(lr, hr)
        with tf.GradientTape() as tape:
            sr = self.checkpoint.model(lr, training=True)
            loss_value = self.loss(sr, hr)
            loss_value = self._add_nonneg_penalty(loss_value, sr)
            objective = loss_value
            isotropy = tf.constant(0.0)
            if self._isotropy is not None:
                isotropy = self._isotropy.penalty(sr, hr_electrons)
                objective = objective + self._isotropy_weight * isotropy
            brightness = tf.constant(0.0)
            if self._brightness is not None:
                brightness = self._brightness.penalty(sr, hr_electrons)
                objective = objective + tf.stop_gradient(loss_value) * brightness
            equivariance = tf.constant(0.0)
            if self._equivariance is not None and real is not None:
                if code is None or lam is None:
                    raise ValueError("the equivariance penalty needs the D4 code and its weight")
                equivariance = self._equivariance.penalty(self._equivariance_net, real, code)
                objective = objective + lam * equivariance

        gradients = tape.gradient(objective, self.checkpoint.model.trainable_variables)
        gradients, gnorm = tf.clip_by_global_norm(
            gradients, clip_norm=GRAD_CLIP_NORM)
        self.checkpoint.optimizer.apply_gradients(
            zip(gradients, self.checkpoint.model.trainable_variables, strict=False)
        )
        return loss_value, gnorm, isotropy, brightness, equivariance

    def _add_nonneg_penalty(self, loss_value, sr):
        """Add ``nonneg_sr_weight * mean(relu(-SR))`` of the stretched output."""
        if self.nonneg_sr_weight > 0:
            penalty = tf.reduce_mean(tf.nn.relu(-sr))
            return loss_value + self.nonneg_sr_weight * penalty
        return loss_value

    def evaluate(self, dataset):
        """Score the network on a dataset of stretched batches.

        Returns
        -------
        dict of tf.Tensor
            ``psnr_stretched``, ``psnr_raw``, ``mae_stretched`` and ``psnr_band_stretched``, and
            ``psnr_knee`` for a network with several knees.
        """
        if self._knees:
            return evaluate(self.checkpoint.model, dataset, knees=self._knees,
                            output_knee=self._output_knee,
                            output_electrons=self._output_electrons)
        return evaluate(self.checkpoint.model, dataset, knee=self._asinh_knee)

    def restore(self, track: str = "latest"):
        """Continue from a saved checkpoint, if there is one.

        Parameters
        ----------
        track : {"latest", "psnr"}
            ``"latest"`` takes the newest checkpoint of both tracks. ``"psnr"`` takes the one with the best
            PSNR: after a collapse, the newest one by loss can hold the collapsed network.
        """
        managers = ((self.checkpoint_manager,) if track == "psnr"
                    else (self.checkpoint_manager, self.loss_checkpoint_manager))
        candidates = [
            m.latest_checkpoint for m in managers if m.latest_checkpoint
        ]
        if not candidates:
            return
        best, best_step = None, -1
        for path in candidates:
            self.checkpoint.restore(path).expect_partial()
            s = int(self.checkpoint.step.numpy())
            if s >= best_step:
                best, best_step = path, s
        if best != candidates[-1]:
            self.checkpoint.restore(best).expect_partial()
        print(f"Model restored from checkpoint at step {self.checkpoint.step.numpy()}.")
