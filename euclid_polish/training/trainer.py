"""Trainer module for WDSR super-resolution models."""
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
    """Seed Python, NumPy and TensorFlow global RNGs for a reproducible run.

    Covers the training stochasticity — data-pipeline shuffle order and
    augmentation crops/flips — and weight initialisation *when called before the
    model is built* (which :class:`~euclid_polish.model.Model` does).

    CAVEAT — GPU nondeterminism: even with a fixed seed, cuDNN / cuBLAS kernels
    can introduce small run-to-run differences on GPU. Pass ``deterministic=True``
    to additionally enable TensorFlow op-determinism for bit-exact replay
    (noticeably slower, and a few ops are unsupported). On CPU the seed alone is
    fully reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if deterministic:
        # Older / unsupported TF: the seed still applies, just not op-determinism.
        with contextlib.suppress(Exception):
            tf.config.experimental.enable_op_determinism()

# Append-only CSV — one row per evaluate_every batch — readable by Excel,
# pandas, the FASRC dashboard, and the in-tree plot_training_log helper
# without any custom parser. Validation history persists in real time so
# a job killed mid-training still leaves a usable log behind. Owned by
# ``euclid_polish.observability.training_log.TrainingLog`` (schema +
# append + resume rotation); the trainer just builds rows.
TRAINING_LOG_FILENAME = TrainingLog.FILENAME
# Per-band validation PSNR columns (4-band model; a VIS-only run fills just
# the first). MONITORING ONLY — save-best keys on the joint ``psnr_stretched``;
# these exist so the log shows VIS and the noisier NISP channels separately.
PER_BAND_PSNR_COLUMNS = tuple(
    f"psnr_{name.lower()}" for name in Config.HR_TARGET_BAND_NAMES
)
TRAINING_LOG_COLUMNS  = (
    "step", "wall_time",
    # ``loss`` is the optimised training loss, averaged over the eval window.
    "loss",
    "psnr_stretched", "psnr_raw",
    *PER_BAND_PSNR_COLUMNS,
    "gnorm_avg", "gnorm_max", "clip_norm", "duration_s",
    # The held-out VALIDATION loss (MAE, asinh space) the SECOND save-best
    # track keys on (lower = better; computed in _validate alongside PSNR —
    # NOT the training window). Its checkpoints live in ``loss_best/``; the
    # ensemble loads only the PSNR-best track unless ``include_loss_best``
    # opts ``loss_best/`` in. The name predates the removal of
    # the multi-lane blend and is kept for config/plot continuity.
    "combined_loss",
    # "1" on the single pre-training row written when a run resumes: the
    # restored checkpoint's score measured under THIS run's validation
    # setup. It seeds the save-best threshold (no force-save) and the log
    # plot draws it as a dashed "bar to beat" line. Empty on normal rows.
    "is_baseline",
)

# Gradient clipping by global L2 norm — see ``Config.GRAD_CLIP_NORM``.
# Direction-preserving; has no effect when natural gradient norm < clip
# value. Set ``Config.GRAD_CLIP_NORM = math.inf`` to disable.
GRAD_CLIP_NORM = float(Config.GRAD_CLIP_NORM)
# Spike guard: a post-warmup gradient spike triggers a checkpoint ROLLBACK
# (handled in the train loop, eager) rather than an in-graph skip — skipping a
# diverged model only freezes it; restoring continues from the last good state.
# See ``Config.GRAD_SPIKE_*``.
GRAD_SPIKE_SKIP_NORM = float(Config.GRAD_SPIKE_SKIP_NORM)
GRAD_SPIKE_SKIP_WARMUP_STEPS = int(Config.GRAD_SPIKE_SKIP_WARMUP_STEPS)
GRAD_SPIKE_MAX_ROLLBACKS = int(Config.GRAD_SPIKE_MAX_ROLLBACKS)
GRAD_SPIKE_MAX_LR_HALVINGS = int(Config.GRAD_SPIKE_MAX_LR_HALVINGS)
GRAD_SPIKE_RELATIVE = float(Config.GRAD_SPIKE_RELATIVE)
GRAD_SPIKE_BASELINE_WINDOWS = int(Config.GRAD_SPIKE_BASELINE_WINDOWS)


def spike_threshold(recent_peaks) -> float:
    """The spike bar for the next window: ``GRAD_SPIKE_RELATIVE`` × the median
    of the member's recent post-warmup window peaks, never below the absolute
    ``GRAD_SPIKE_SKIP_NORM`` (non-finite peaks are ignored). A knee-10 member
    (peaks ~5) keeps the absolute bar; a low-knee member whose ordinary peaks
    run at 15–40 is not rolled back for them (see ``Config.GRAD_SPIKE_RELATIVE``)."""
    finite = [float(p) for p in recent_peaks if math.isfinite(float(p))]
    if not finite:
        return GRAD_SPIKE_SKIP_NORM
    return max(GRAD_SPIKE_SKIP_NORM, GRAD_SPIKE_RELATIVE * float(np.median(finite)))


def resume_peak_seeds(log_path: str, start_step: int,
                      n: int = GRAD_SPIKE_BASELINE_WINDOWS) -> list[float]:
    """The member's last ``n`` accepted post-warmup window peaks up to
    ``start_step``, read from its training log, to seed the spike baseline of
    a resumed run.

    Without seeds a resumed run faces the flat ``GRAD_SPIKE_SKIP_NORM`` until
    it has accepted windows of its own. A member whose ordinary peaks run
    higher than that was rolled back and had its LR halved on resume
    (member_292 at 675k, 12-07: ordinary peaks 300–1000, bar 50, two halvings
    in the first window). Rows past ``start_step`` (windows trained after the
    restored checkpoint by an earlier, killed job) and baseline rows are
    ignored; a repeated step keeps its last row. Returns ``[]`` when the log
    is missing or has no usable rows.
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
    """True iff this step is a post-warmup gradient spike worth rolling back.

    A spike is a PRE-clip global grad norm that is non-finite or exceeds
    ``threshold`` (default the absolute ``GRAD_SPIKE_SKIP_NORM``; the train
    loop passes :func:`spike_threshold` of the member's recent peaks). Inert for the first
    ``GRAD_SPIKE_SKIP_WARMUP_STEPS`` steps, where early-training gradients are
    legitimately large, and when the threshold is ``0`` (disabled). Evaluated
    eagerly in the train loop (``gnorm``/``step`` are already materialised
    there) so the rollback — restoring the last checkpoint — can run outside
    the @tf.function graph.
    """
    if GRAD_SPIKE_SKIP_NORM <= 0 or int(step) <= GRAD_SPIKE_SKIP_WARMUP_STEPS:
        return False
    g = float(gnorm)
    return (not math.isfinite(g)) or g > float(threshold)

def prune_orphaned_checkpoints(ckpt_dir: str) -> int:
    """Delete ``ckpt-N.*`` files no manifest references; return files removed.

    ``CheckpointManager`` only prunes files listed in ITS manifest — a
    timeout-killed run that resumes leaves the pre-resume files orphaned
    forever (member dirs doubled: 44.6 → 89.2 MB). Called at train start on
    each track dir. Only touches ``ckpt-<digits>.*`` files, and never one the
    manifest still tracks.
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
    """Undo ONE plateau LR cut after a new-best PSNR (proof the stall broke).

    Returns ``(new_scale, remaining_cuts)``. Only cuts the plateau guard made
    are undone (the counter), so spike-guard halvings — which exist because
    the LR was outright divergent — are never re-raised, and the scale never
    exceeds the schedule value (cap at 1.0).
    """
    if cuts <= 0:
        return lr_scale, 0
    return min(lr_scale / float(factor), 1.0), cuts - 1


def _plateau_wants_rollback(current_score, best_score, *, min_gap: float,
                            has_best_ckpt: bool, save_best_only: bool) -> bool:
    """True iff a firing plateau is DEGENERATE — the score sits ≥ ``min_gap``
    below the run's best — and a rollback target exists.

    Two plateau regimes need different responses. A *converged* plateau
    (score ≈ best) wants the LR reduced in place. A *degenerate* plateau
    (e.g. the ~43.5 dB skip-only basin, entered from a hot restart) must NOT
    be cooled in place: that polishes the collapsed solution deeper. The fix
    is restore-best-then-cool — continue from the pre-collapse weights at the
    reduced LR. Pure function so the decision is unit-testable.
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
    """Rewind weights, optimizer and step to ``path`` but keep ``best_loss``.

    Both rollbacks restore the PSNR-track checkpoint. Its saved ``best_loss``
    is older and higher, so a plain restore would lower the loss-track bar's
    standard and let ``loss_best/`` overwrite better weights with worse ones.
    """
    best_loss = float(checkpoint.best_loss.numpy())
    checkpoint.restore(path).expect_partial()
    checkpoint.best_loss.assign(
        min(best_loss, float(checkpoint.best_loss.numpy())))


class Trainer:
    """Trainer for WDSR super-resolution models."""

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
        knees: Sequence[float] | None = None,
        output_knee: float | None = None,
        output_electrons: bool = False,
        asinh_knee: float | None = None,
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
        """
        Initialize the trainer.

        Parameters
        ----------
        model : tf.keras.Model
            WDSR model to train.
        loss : tf.keras.losses.Loss
            Loss function for supervised batches.
        learning_rate : tf.keras.optimizers.schedules.LearningRateSchedule
            Learning rate schedule.
        checkpoint_dir : str
            Directory for saving checkpoints.
        nonneg_sr_weight : float
            Weight of the non-negativity penalty ``λ · mean(relu(-SR))``
            added to every step's loss. SR is the model's output (the
            deconvolved sky), so the term constrains it toward physically
            valid (≥ 0) flux.
            Penalised in asinh space (scale-matched to the MAE loss). 0
            disables it. Default ``Config.NONNEG_SR_WEIGHT``. A soft
            penalty makes negatives rare/small, not impossible — clamp the
            delivered product for a hard guarantee.
        seed : int, optional
            Master RNG seed for the run. When set, ``train()`` seeds Python /
            NumPy / TF and records the seed on a ``Process.training`` provenance
            record (the checkpoint stamp then points back to it), so the run can
            be replayed. ``None`` (default) keeps the previous entropy-driven
            behaviour. NOTE: for weight-init reproducibility the seed must also
            be applied *before the model is built* —
            :class:`~euclid_polish.model.Model` does this when constructed with
            ``seed=``.
        deterministic : bool
            Also enable TF op-determinism for bit-exact GPU replay (slower).
            Without it, cuDNN may introduce small nondeterminism on GPU even
            with a fixed seed; on CPU the seed alone is fully reproducible.
        asinh_knee : float, optional
            A single-knee member's asinh knee (e⁻) — the scale its data are
            stretched with; validation ``psnr_raw`` un-stretches with it.
            ``None`` → the knee recorded in ``checkpoint_dir``'s
            ``origin.json`` (written before a member trains), else the config
            default (100 e⁻).
        jit_compile : bool
            Compile the gradient step (forward, backward, clip, Adam) with
            XLA. The step counter and window statistics stay outside it: the
            int32 counter lives in host memory, out of reach of an XLA step
            on the GPU. Needs weight norms without tfp's per-call
            initialisation check (``wdsr(eager_weight_norm_init=True)``).
        batch_stretch : callable, optional
            ``(lr, hr) -> (lr, hr)`` applied to every TRAINING batch as the
            first op of the gradient step, on the device (inside the XLA
            step when compiled): the member's asinh stretch for a pipeline
            that yields raw electrons, so the CPUs that feed the GPU never
            compute the 6× wider knee stack. ``None`` → batches arrive
            stretched. Validation batches are unaffected.
        steps_per_call : int
            Training steps per compiled call (:meth:`train_steps`): the
            Python loop, the dataset hand-off and the function dispatch run
            once per call instead of once per step, so the GPU is not left
            waiting on them. Calls never cross a validation window or a
            ``step_callback`` cadence boundary, and each step still takes its
            own scheduled learning rate, so training is step-for-step the
            same. 1 (default) → one step per call (:meth:`train_step`).
        device_prefetch : bool
            Copy upcoming training batches to the GPU in the background
            (``copy_to_device`` + a device-side ``prefetch``), so the
            host→device copy overlaps the previous step instead of opening
            each one. No effect without a GPU.
        isotropy : ResidualIsotropy or MultiScaleIsotropy, optional
            Adds ``isotropy_weight`` × its penalty to every step's objective:
            the error must not prefer a direction (see
            :mod:`euclid_polish.training.isotropy`). It compares electrons, so
            it needs raw batches (``batch_stretch``) and a model that outputs
            electrons (``output_electrons``). Its moving average is saved with
            the checkpoint. The logged ``loss`` stays the reconstruction loss.
        isotropy_weight : float
            The penalty's weight λ.
        brightness : BrightnessConsistency, optional
            The model's sky, re-observed as Euclid would, must match the
            truth within Euclid's noise (see
            :mod:`euclid_polish.training.brightness`). It enters the
            objective as ``stop_gradient(loss) × penalty``: added to the log
            of the loss, a violation counts as a relative increase of the
            reconstruction loss, so it needs no weight. Electrons, like the
            isotropy penalty. The logged ``loss`` stays the reconstruction
            loss.
        equivariance : RealEquivariance, optional
            Adds ``equivariance_weight`` × the real-sky dihedral equivariance
            penalty (:mod:`euclid_polish.training.equivariance`) on the real
            LR crops each batch then carries as a third element. Needs a
            model that outputs electrons.
        equivariance_weight : float
            Full λ of the equivariance penalty (an MSE of the stretched
            output, see :class:`RealEquivariance`).
        equivariance_ramp : (int, int)
            Steps over which λ ramps in linearly from 0
            (:func:`~euclid_polish.training.equivariance.ramp_weight`);
            ``(0, 0)`` = the full λ from the start. Before the ramp the
            penalty's forward pass is skipped.
        """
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
        # The gradient step, XLA-compiled on request; without XLA it is traced
        # straight into ``train_step`` (the graph training always had).
        self._gradient_step = (tf.function(self._gradient_step_impl, jit_compile=True)
                               if jit_compile else self._gradient_step_impl)
        self.loss = loss
        # A multi-knee member's knees: validation scores each knee's block of
        # channels against its own peak and saves on the mean over knees.
        self._knees = tuple(float(q) for q in knees) if knees else None
        # A single-image multi-knee member: its one output, stretched at this
        # knee, is re-stretched at every knee for validation.
        self._output_knee = float(output_knee) if output_knee is not None else None
        # A member whose output is electrons (a learned output knee): its
        # output is stretched at every knee for validation.
        self._output_electrons = bool(output_electrons)
        # A single-knee member's stretch knee, for un-stretching psnr_raw.
        if asinh_knee is None:
            asinh_knee = infer_checkpoint_asinh_knee(checkpoint_dir)
        self._asinh_knee = float(asinh_knee) if asinh_knee is not None else None
        self.nonneg_sr_weight = float(nonneg_sr_weight)
        self._provenance_fields = dict(provenance_fields or {})
        # Build Adam with a CONSTANT, settable learning rate so the divergence
        # guard can halve it on repeated rollbacks (an Adam built with a
        # LearningRateSchedule is not settable). A passed schedule is kept and
        # applied MANUALLY each step via ``_apply_lr`` (sampled at the loop's
        # step), scaled by ``self._lr_scale`` which the guard halves.
        if isinstance(learning_rate, (int, float)):
            self._lr_schedule = None
            self._initial_lr  = float(learning_rate)
        else:                                  # a LearningRateSchedule (callable)
            self._lr_schedule = learning_rate
            self._initial_lr  = float(learning_rate(tf.constant(0, tf.int64)))
        # ``_lr_scale`` is the shared multiplicative LR knob: the schedule value
        # at each step is multiplied by it. BOTH guards drive it down — the
        # gradient-spike guard (on divergence) and the plateau guard below (on
        # stagnation) — and ``_apply_lr`` clamps the product at ``_min_lr``.
        self._lr_scale = 1.0
        self._min_lr = float(plateau_lr_min_lr)
        self._plateau_lr_factor = float(plateau_lr_factor)
        self._plateau_lr_metric = str(plateau_lr_metric)
        self._plateau_rollback_min_gap = float(plateau_rollback_min_gap)
        self._plateau_lr_recovery = bool(plateau_lr_recovery)
        self._plateau_cuts = 0          # cuts the plateau guard made (undoable)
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
        # Degenerate-basin detector state (PSNR-based; see the eval loop):
        # last step a new best PSNR was saved, and how many CONSECUTIVE evals
        # scored >= rollback_min_gap below the best.
        self._psnr_best_step = 0
        self._gap_streak = 0
        # ``psnr`` tracks the best PSNR_stretched seen so far (used by
        # save-best). max_val for PSNR is set in models/common.py from
        # Config.PSNR_PEAK_STRETCHED ≈ asinh(mag-17 star / k).
        self.checkpoint = tf.train.Checkpoint(
            step=tf.Variable(tf.constant(0)),
            psnr=tf.Variable(tf.constant(-1.0)),
            best_loss=tf.Variable(tf.constant(float("inf"))),
            optimizer=Adam(self._initial_lr),
            model=model,
            # The penalty's moving average resumes and rolls back with the model.
            **({} if isotropy is None else {"isotropy": isotropy}),
        )
        self.checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=checkpoint_dir,
            max_to_keep=3,
        )
        # Second save-best track, keyed on the held-out validation LOSS
        # (lower = better). Its own checkpoint
        # set lives in a ``loss_best/`` subdir so the two never collide and
        # the mirror pulls both; the ensemble loads only the PSNR-best track
        # (``loss_best/`` only via ``include_loss_best``). Wraps the
        # SAME checkpoint object — only the save *trigger* and directory
        # differ. ``best_loss`` is the persisted lowest-combined-loss bar.
        self.loss_checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=os.path.join(checkpoint_dir, "loss_best"),
            max_to_keep=3,
        )
        # The state at the end of ``train`` whatever validation said, in a
        # ``final/`` subdir: both save-best tracks stop updating once
        # validation plateaus (a fine-tune can stall at 55k of 300k steps),
        # and without this the rest of the run is lost.
        self.final_checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=os.path.join(checkpoint_dir, "final"),
            max_to_keep=1,
        )

        # Per-validation-window training statistics, accumulated INSIDE the
        # compiled step so the loop never waits on the GPU between steps. The
        # loop reads them back once per validation (``_read_window``), where
        # the gradient-spike guard is also evaluated.
        self._win_loss_sum = tf.Variable(0.0, trainable=False)
        self._win_gnorm_sum = tf.Variable(0.0, trainable=False)
        self._win_gnorm_max = tf.Variable(0.0, trainable=False)
        self._win_spike_norm = tf.Variable(0.0, trainable=False)
        self._win_warmup_peak = tf.Variable(0.0, trainable=False)
        self._win_isotropy_sum = tf.Variable(0.0, trainable=False)
        self._win_brightness_sum = tf.Variable(0.0, trainable=False)
        self._win_equivariance_sum = tf.Variable(0.0, trainable=False)
        self._win_steps = tf.Variable(0.0, trainable=False)

        # Provenance: this checkpoint dir's identity. Resolved lazily on the
        # first save (or reused from an existing sidecar on resume).
        self.checkpoint_dir = checkpoint_dir
        self._model_prov_id = None
        # Reproducibility: the run's master seed (or None). Recorded on a
        # Process.training at train() start; the checkpoint stamp's produced_by
        # then points to that run. Seeding the RNGs is the caller's job (Model
        # does it before building the model); train() re-asserts it.
        self._seed = seed
        self._deterministic = bool(deterministic)
        self._training_run_id: ProvId | None = None

        self.restore(self._resume_track)

    @property
    def model(self):
        """Get the model."""
        return self.checkpoint.model

    def _emit_checkpoint_provenance(self) -> None:
        """Write this checkpoint dir's identity sidecar (best-effort).

        Mints the model :class:`ProvId` once through the provenance store (so
        it never reuses an id already on disk), or reuses the id already in
        this dir's sidecar so a resumed run keeps its identity. Any failure is
        swallowed — a provenance hiccup must never break a training run; the
        next save tries again.
        """
        try:
            if self._model_prov_id is None:
                existing = read_checkpoint_provenance(self.checkpoint_dir)
                self._model_prov_id = (
                    existing.id if existing is not None
                    else default_store().mint()
                )
            stamp = Stamp(id=self._model_prov_id,
                          produced_by=self._training_run_id, schema_version=3)
            write_checkpoint_provenance(self.checkpoint_dir, stamp)
            loss_dir = os.path.join(self.checkpoint_dir, "loss_best")
            if os.path.isdir(loss_dir):
                write_checkpoint_provenance(loss_dir, stamp)
        except Exception as exc:  # never break training over provenance
            tqdm.write(f"  [provenance] checkpoint id not written: {exc}")

    def _begin_reproducible_run(self, *, steps: int, evaluate_every: int) -> None:
        """Seed the RNGs and record a ``Process.training`` carrying the seed.

        No-op when no seed was given. Best-effort on the provenance side — a
        store hiccup must never break training; the seed is still applied so the
        run is reproducible even if the record isn't written.
        """
        if self._seed is None:
            return
        seed_everything(self._seed, deterministic=self._deterministic)
        tqdm.write(f"  [reproducibility] seed={self._seed}"
                   + ("  (op-determinism on)" if self._deterministic else ""))
        try:
            store = default_store()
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
        except Exception as exc:  # noqa: BLE001 — provenance is best-effort
            tqdm.write(f"  [provenance] training run not recorded: {exc}")

    def _apply_lr(self, step) -> float:
        """Set the optimiser LR for ``step`` = base schedule value × the
        guards' halving scale, clamped at ``_min_lr``, and return it.

        The optimiser was built with a constant LR, whose backing variable
        assigns in place, so the traced train step picks up the new value with
        no retracing. Called every step when a schedule is active (to follow
        the decay) and after every rollback/halving (a restore can reset the
        optimiser LR, so re-assert the intended value). ``_lr_scale`` is driven
        by BOTH the gradient-spike guard and the plateau guard."""
        lr = self._lr_at(step)
        self.checkpoint.optimizer.learning_rate = lr
        return lr

    def _lr_at(self, step) -> float:
        """The LR :meth:`_apply_lr` sets for ``step``, without setting it."""
        if self._lr_schedule is not None:
            base = float(self._lr_schedule(tf.constant(int(step), tf.int64)))
        else:
            base = self._initial_lr
        return max(self._min_lr, base * self._lr_scale)

    def _feed(self, train_dataset):
        """An iterator over the training batches: on the GPU, filled in the
        background, with ``device_prefetch`` (and a GPU), else the dataset's
        own."""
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
        """Steps the next call runs from ``step``: up to ``per_call``, never
        past ``steps``, a validation window's end or a callback cadence mark;
        the first step of a run alone (its callback fires at once)."""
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
        """The one host sync per validation window: mean loss, mean / max
        pre-clip |g|, the spike norm (largest post-warmup |g|, non-finite
        counted as infinite), the warmup peak (largest finite |g| of the
        window's warmup steps) and the mean isotropy, brightness and
        equivariance penalties.
        Resets the accumulators."""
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
        """Run the held-out validation and return the save-best metrics.

        Single source of truth for the metric block: used both for the
        pre-training baseline eval (the restored checkpoint's score) and
        for each in-loop evaluation, so the two are computed identically
        and the baseline is directly comparable to later points.

        Returns a dict with ``psnr_str`` / ``psnr_raw`` / ``psnr_bands``
        and ``combined_loss`` — the held-out validation MAE (asinh space)
        the LOSS save-best track keys on.
        """
        metrics  = self.evaluate(valid_dataset.take(validate_images))
        psnr_str = float(metrics["psnr_stretched"].numpy())
        psnr_raw = float(metrics["psnr_raw"].numpy())
        # Per-band PSNRs (monitoring only — never feeds save-best). Mapped
        # positionally onto PER_BAND_PSNR_COLUMNS; a VIS-only model has one
        # channel, so the NISP columns stay "" (blank in the CSV).
        band_vals = metrics.get("psnr_band_stretched")
        psnr_bands: dict = dict.fromkeys(PER_BAND_PSNR_COLUMNS, "")
        if band_vals is not None:
            for col, v in zip(PER_BAND_PSNR_COLUMNS, band_vals.numpy(), strict=False):
                psnr_bands[col] = float(v)
        knee_vals = metrics.get("psnr_knee")
        if knee_vals is not None and self._knees:
            tqdm.write("  per-knee PSNR (dB): " + " | ".join(
                f"{q:g} e⁻ {float(v):.2f}"
                for q, v in zip(self._knees, knee_vals.numpy(), strict=True)))
        learned = learned_output_knees(self.checkpoint.model)
        if learned is not None:
            tqdm.write("  learned output knee (e⁻): " + " | ".join(
                f"{band} {float(q):.3g}" for band, q in
                zip(Config.HR_TARGET_BAND_NAMES, learned, strict=False)))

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
    ):
        """
        Train the model.

        Parameters:
        -----------
        train_dataset : tf.data.Dataset
            Training dataset.
        valid_dataset : tf.data.Dataset
            Validation dataset (synthetic). Drives save-best.
        steps : int
            Number of training steps.
        evaluate_every : int
            Evaluate every N steps.
        save_best_only : bool
            Only save checkpoints when a tracked metric improves: PSNR
            (stretched) for the root track, the validation loss for
            ``loss_best/``. ``False`` saves both tracks every eval.
        validate_images : int
            Max number of validation images to evaluate on during training.
        step_callback : Optional[Callable[[int, int], None]]
            Called as ``step_callback(current_step, total_steps)`` every
            ``step_callback_every`` steps. Used to feed an external
            progress reporter (e.g. the JSONL events file the FASRC
            scripts write via :class:`Reporter`) without coupling the
            trainer to it. ``None`` (default) → no callback.
        eval_callback : Optional[Callable[[dict], None]]
            Called once per evaluate with that evaluate's full metrics row
            (step, total, loss, PSNR str/raw, gradient norms, duration and a
            ``saved`` flag set when the eval wrote a checkpoint). Used to
            feed the structured event stream (``Reporter.metric``) so the
            WebUI reads training progress from events, not by parsing logs.
            ``None`` (default) → no callback. Fires every ``evaluate_every``
            steps, so it's already sparse — no extra cadence gating.
        step_callback_every : int
            Cadence of ``step_callback`` invocations. 50 keeps the
            JSONL events file small on a 200k-step run (~4k lines) while
            still updating the UI's progress bar every ~5 s of wall
            time at typical step rates.
        compute_resume_baseline : bool
            On a *resumed* run (save-best mode), whether to measure the
            restored checkpoint's score as the bar to beat (``True``,
            default) or ignore it and overwrite the previous best
            (``False``). Set ``False`` when the architecture changed so the
            old checkpoint's score is meaningless — the save-best threshold
            is reset and this run's first eval saves. No effect on a fresh
            run.
        milestones : Sequence[int]
            Steps whose state is kept for good, each in
            ``milestones/step_<step>/`` (a checkpoint dir of its own, outside
            the rotating tracks): a long run can then be judged along the way
            (e.g. real-sky resolution against steps). Each must be a multiple
            of ``evaluate_every``; it is saved at that validation, after the
            gradient-spike check, so a rolled-back state is never kept (the
            re-trained window saves it again). Steps beyond ``steps`` are
            ignored.
        """
        milestones = sorted({int(m) for m in milestones or ()})
        if any(m <= 0 or m % int(evaluate_every) for m in milestones):
            raise ValueError(f"milestones must be positive multiples of evaluate_every "
                             f"({int(evaluate_every)}), got {milestones}")
        self._milestones = set(milestones)
        # Reproducibility: apply the run's seed (if any) and record it on a
        # Process.training so the run can be replayed. Done first, before any
        # dataset iteration consumes randomness.
        self._begin_reproducible_run(steps=steps, evaluate_every=evaluate_every)

        ckpt_mgr = self.checkpoint_manager
        ckpt = self.checkpoint

        start_step = int(ckpt.step.numpy())
        # Resumed runs leave the pre-resume checkpoint files orphaned (no
        # manager's manifest tracks them) — sweep both tracks so member dirs
        # stop doubling across timeout+resubmit cycles.
        prune_orphaned_checkpoints(ckpt_mgr.directory)
        prune_orphaned_checkpoints(self.loss_checkpoint_manager.directory)
        # The degenerate-basin detector measures "steps since the last new
        # best PSNR" — anchor it at the resume point so a resumed run isn't
        # instantly "stalled" (best_step would otherwise read 0).
        self._psnr_best_step = start_step
        self._gap_streak = 0
        # Surface resume to the structured stream too — restore() only prints to
        # stdout, so without this the WebUI gives no sign a run picked up from a
        # checkpoint (it looks like a fresh start).
        if start_step > 0 and warn_callback is not None:
            warn_callback(f"resumed from checkpoint at step {start_step}")

        os.makedirs(ckpt_mgr.directory, exist_ok=True)
        # The structured, resume-continuous metrics CSV lives with the
        # checkpoint and owns its own schema + stale-header rotation.
        train_log = TrainingLog(
            os.path.join(ckpt_mgr.directory, TRAINING_LOG_FILENAME),
            TRAINING_LOG_COLUMNS,
        )
        if train_log.rotated_backup:
            tqdm.write(
                f"  ↻ Rotated training log with stale header → "
                f"{os.path.basename(train_log.rotated_backup)} (new columns)"
            )

        # Resume handling (save-best mode, resumed run only — a fresh run has
        # nothing to validate and starts from the checkpoint's initial
        # ``psnr`` sentinel).
        #
        #   compute_resume_baseline=True  (default): measure the RESTORED
        #     checkpoint's score under *this* run's validation setup and seed
        #     the save-best threshold with it — instead of force-saving on the
        #     first eval. The previous checkpoint stays the best until
        #     genuinely beaten; the log gets one ``is_baseline`` row the plot
        #     draws as a dashed "bar to beat" line.
        #
        #   compute_resume_baseline=False: ignore the restored best entirely
        #     (e.g. the architecture changed, so its score is meaningless or
        #     incomparable). Reset the threshold to -inf so this run's first
        #     eval saves and overwrites the previous best. No baseline row.
        if save_best_only and start_step > 0:
            if compute_resume_baseline:
                b = self._validate(valid_dataset, validate_images)
                ckpt.psnr.assign(b["psnr_str"])
                # Seed BOTH bars from the restored checkpoint's measured
                # held-out metrics, so neither track force-saves on resume.
                if np.isfinite(b["combined_loss"]):
                    ckpt.best_loss.assign(float(b["combined_loss"]))
                base_row = {
                    "step":               int(start_step),
                    "wall_time":          time.time(),
                    # No training step has run yet → loss columns blank.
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

        # Honest, step-based loop: a rollback rewinds the model AND ckpt.step to
        # the restored checkpoint, and the run keeps going until the model has
        # done ``steps`` *actual* forward steps — rolled-back steps don't count
        # toward progress. The training dataset repeats infinitely, so iterate
        # it directly and stop on the step count; the progress bar is driven
        # manually (its position moves backwards on a rollback, and the rate/ETA
        # in job_status skips the negative interval rather than going negative).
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
        # Accepted post-warmup window peaks: the member's own ordinary |g| level.
        recent_peaks: deque[float] = deque(maxlen=GRAD_SPIKE_BASELINE_WINDOWS)
        # A resumed run starts from the member's own recent peaks, not the
        # flat absolute bar (see resume_peak_seeds).
        recent_peaks.extend(resume_peak_seeds(train_log.path, start_step))
        if recent_peaks:
            tqdm.write(f"  spike baseline seeded from the training log: "
                       f"{len(recent_peaks)} peaks, bar "
                       f"{spike_threshold(recent_peaks):.3g}")
        # ``ckpt.step`` is advanced inside the compiled step; the loop mirrors
        # it in Python so nothing is read back from the device between steps
        # (a per-step read made the GPU and the Python loop take turns).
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
                    # Follow the LR schedule (× the guard's halving scale).
                    # No-op for a constant LR with no halvings yet; assigns in
                    # place otherwise.
                    if self._lr_schedule is not None or self._lr_scale != 1.0:
                        self._apply_lr(step + 1)
                    self.train_step(*next(batches))
                else:
                    # Each step's own LR, set inside the call before its step.
                    self.train_steps(batches, tf.constant(
                        [self._lr_at(s) for s in range(step + 1, step + n + 1)], tf.float32))
            except (StopIteration, tf.errors.OutOfRangeError):
                # A finite training dataset ran out (the live pipelines
                # repeat forever): stop where the model is.
                step = int(ckpt.step.numpy())
                pbar.n = max(0, step)
                pbar.refresh()
                break
            step += n
            pbar.update(n)

            # External progress callback (e.g. the JSONL events file).
            # Cadence-gated so a 200k-step run doesn't write 200k JSONL
            # lines; the first step always fires so "did training start?"
            # is answerable immediately.
            if step_callback is not None and (
                step == start_step + 1 or step % step_callback_every == 0
            ):
                step_callback(int(step), int(steps))

            if step % evaluate_every != 0:
                continue
            window = self._read_window()

            # Divergence rollback, checked once per window BEFORE validation
            # and before either track can save, so a spiked model is never
            # checkpointed. A post-warmup spike means a bad batch / Adam-v→0
            # step is dragging the model toward the collapse basin; skipping
            # it would only FREEZE a diverged model, so restore the last good
            # checkpoint (model + optimiser state) and continue from there.
            # Checking per window instead of per step costs at most one
            # window of re-trained steps on a spike.
            # Until a window has been accepted there is no baseline. Warmup
            # (2000) is shorter than a window (5000), so the first window
            # straddles it: its warmup steps' peak is the member's own early
            # gradient scale and stands in for the baseline. Against the flat
            # absolute bar alone, an ICNR member's ordinary early |g| (70-110,
            # 250-480 with the real-sky equivariance penalty) was a 'spike';
            # a rolled-back window seeds nothing, so the run went back to
            # step 0 until its LR was halved away (members 263-267, 11-19).
            threshold = spike_threshold(
                recent_peaks if recent_peaks or window["warmup_peak"] <= 0.0
                else [window["warmup_peak"]])
            if _is_grad_spike(window["spike_norm"], step, threshold):
                n_rollbacks += 1
                msg = (f"⚠ gradient spike |g|={window['spike_norm']:.3g} in steps "
                       f"{step - evaluate_every + 1}–{step} — restored last "
                       f"checkpoint (rollback {n_rollbacks}/"
                       f"{GRAD_SPIKE_MAX_ROLLBACKS})")
                tqdm.write("  " + msg)
                if warn_callback is not None:
                    warn_callback(msg)
                if ckpt_mgr.latest_checkpoint:
                    # ``restore`` rewinds the model, ckpt.step AND the optimiser
                    # LR to the checkpoint. We KEEP the rewound step (honest: the
                    # run re-trains the rolled-back steps so it still does
                    # ``steps`` real forward steps), and re-assert the intended
                    # (possibly halved) LR.
                    restore_keeping_loss_bar(
                        self.checkpoint, ckpt_mgr.latest_checkpoint)
                step = int(ckpt.step.numpy())   # rewound model step
                self._apply_lr(step)
                # Move the progress bar back to the model's real step. The
                # rate/ETA in job_status skips the negative interval (it never
                # folds Δsteps ≤ 0), so this doesn't poison speed/ETA.
                pbar.n = max(0, step)
                pbar.refresh()
                if step_callback is not None:
                    step_callback(step, int(steps))
                # Discard the current eval window — its samples came from the
                # now rolled-back model state, so they'd skew the next mean.
                self._reset_window()
                # A rollback rewinds ckpt.step, so forget the plateau guard's
                # stall history — otherwise ``step - best_step`` goes negative
                # and the guard silently disarms until the step catches back up.
                if self._plateau is not None:
                    self._plateau.reset(step)
                self._psnr_best_step = min(self._psnr_best_step, step)
                self._gap_streak = 0
                # Repeated divergence ⇒ the LR is too hot ⇒ HALVE it and keep
                # going, rather than aborting. Give up only after too many
                # halvings (LR cut to a useless fraction of the original).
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
                continue   # skip validation for the rolled-back window

            loss_value  = window["loss"]
            gnorm_avg   = window["gnorm_avg"]
            gnorm_peak  = window["gnorm_max"]
            if step in self._milestones:
                self._save_milestone(step)

            # An accepted, fully post-warmup window's peak joins the baseline
            # the next windows' spike bar is measured against. A warmup
            # window (never rolled back) seeds it with its pre-clip peak, the
            # member's own gradient scale: without seeds the first post-warmup
            # windows faced the flat GRAD_SPIKE_SKIP_NORM, and a member whose
            # ordinary peaks run higher (knee tilt -0.25, member_242: |g|
            # 70-130) was rolled back until it aborted. Post-warmup peaks
            # push the seeds out within GRAD_SPIKE_BASELINE_WINDOWS windows.
            if step - evaluate_every >= GRAD_SPIKE_SKIP_WARMUP_STEPS:
                recent_peaks.append(float(window["spike_norm"]))
            else:
                recent_peaks.append(float(window["gnorm_max"]))

            # Validation (same code path as the resume baseline, so the
            # two are directly comparable).
            v = self._validate(valid_dataset, validate_images)
            psnr_str = v["psnr_str"]
            psnr_raw = v["psnr_raw"]
            # Second save-best key: the held-out VALIDATION loss (lower =
            # better), computed in _validate (NOT the training window) —
            # the held-out analogue of the optimised loss.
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
            # Host RSS per window: the job's memory trend (sacct only keeps
            # the peak). After the duration, so log parsers keyed on the
            # loss/PSNR/duration fields read the line as before.
            rss_mb = read_process_rss_mb()
            if rss_mb is not None:
                status += f", host RSS {rss_mb / 1024:.1f} GB"
            if self._isotropy is not None:
                status += (f", isotropy penalty {window['isotropy']:.4f} (moving average "
                           + " ".join(f"{band} {float(e):.4f}" for band, e in
                                      zip(Config.HR_TARGET_BAND_NAMES, self._isotropy.excess(),
                                          strict=False))
                           + (f"; {self._isotropy.summary()}"
                              if isinstance(self._isotropy, MultiScaleIsotropy) else "") + ")")
            if self._brightness is not None:
                status += f", brightness penalty {window['brightness']:.4g}"
            if self._equivariance is not None:
                lam = float(ramp_weight(step, self._equivariance_weight, *self._equivariance_ramp))
                status += f", equivariance penalty {window['equivariance']:.4g} (λ {lam:.3g})"
            tqdm.write(status)

            # Persist for later plotting. Append-only CSV so each row
            # is durable the moment ``evaluate_every`` fires — a job
            # OOM-killed mid-training still leaves a complete log.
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

            # TWO independent save-best tracks, each with its own
            # checkpoint set. ``ckpt.psnr`` / ``ckpt.best_loss`` are the
            # checkpointed bars (seeded by the baseline eval on resume).
            #   - PSNR track  (higher = better) → ``ckpt_mgr`` (root dir)
            #   - LOSS track  (lower  = better) → ``loss_mgr`` (loss_best/)
            # ``save_best_only=False`` (save-every) makes both fire each
            # eval.
            psnr_improved = (
                not save_best_only or psnr_str > ckpt.psnr)
            loss_improved = (
                not save_best_only or combined_loss < float(ckpt.best_loss))

            # Emit this evaluate's metrics to the structured event stream
            # BEFORE any ``continue`` so every eval reaches the WebUI.
            # ``saved`` is true if EITHER track saved a checkpoint.
            if eval_callback is not None:
                eval_callback({**row, "total": int(steps),
                               "saved": bool(psnr_improved or loss_improved)})

            # ``.assign`` keeps the bars tf.Variables (checkpoint-tracked
            # across resumes, expose .numpy()) rather than replacing them
            # with bare tensors.
            if psnr_improved:
                ckpt.psnr.assign(psnr_str)
                ckpt_mgr.save()
                self._psnr_best_step = step
                self._gap_streak = 0
                tqdm.write(
                    f"  ✓ Checkpoint saved [best PSNR] "
                    f"(PSNR str={psnr_str:.3f}, raw={psnr_raw:.3f} dB)"
                )
                # Plateau cuts are provisional: a NEW best at the reduced
                # LR proves the stall broke, so hand back one cut (raise
                # the LR ×1/factor toward the schedule value). Only in
                # save-best mode — save-every "improves" each eval.
                if (save_best_only and self._plateau_lr_recovery
                        and self._plateau_cuts > 0):
                    before = self._apply_lr(step)
                    self._lr_scale, self._plateau_cuts = \
                        _plateau_recovery_step(
                            self._lr_scale, self._plateau_lr_factor,
                            self._plateau_cuts)
                    after = self._apply_lr(step)
                    # A recovery is proof of progress — re-arm the stall
                    # counter, so the loss watcher can't cut the LR back
                    # in the very same eval (the ↑…↓ churn at the end of
                    # job 27315806).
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

            # Stamp the checkpoint dir with its model identity whenever a
            # track saved, so SR outputs can later tell this model apart
            # from a stale one. Best-effort; never raises.
            if psnr_improved or loss_improved:
                self._emit_checkpoint_provenance()

            # ── Degenerate-basin detector (PSNR-based). The basin's
            # signature lives in PSNR, not the loss: the score sits FLAT
            # and well below the run's best (the frozen ~43.5 dB skip-only
            # floor) while combined_loss micro-creeps. Fire only when the
            # PSNR has made no new best for ``patience`` steps AND the
            # gap persisted for ``PLATEAU_ROLLBACK_MIN_EVALS`` consecutive
            # evals (a single noisy validation dip must not trigger).
            # Response: restore the best-PSNR checkpoint and cool — an
            # in-place cut would only polish the collapsed solution.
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
                    # Same mechanics as the gradient-spike rollback:
                    # weights + optimizer + step rewind to the best-PSNR
                    # checkpoint; the eval-window stats came from the
                    # collapsed model, so discard them; re-arm both
                    # watchers at the rewound step.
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

            # ── Converged plateau (the watched metric, combined_loss by
            # default, flat for ``patience`` steps with a RELATIVE
            # min-delta): cut the LR in place via the SAME ``_lr_scale``
            # the spike guard uses. Skip once at the ``min_lr`` floor.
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
        tqdm.write(f"  ✓ Checkpoint saved [final] → final/ (step {int(self.checkpoint.step.numpy())})")

    def _save_milestone(self, step: int) -> str:
        """Keep the state at ``step`` for good: ``milestones/step_<step>/``
        under the checkpoint dir, a checkpoint dir of its own (``ckpt-<step>``
        + its ``checkpoint`` index), so it loads like any member's."""
        directory = os.path.join(self.checkpoint_manager.directory, "milestones", f"step_{int(step):09d}")
        path = tf.train.CheckpointManager(self.checkpoint, directory=directory,
                                          max_to_keep=1).save(checkpoint_number=int(step))
        tqdm.write(f"  ✓ Milestone kept → {os.path.relpath(path, self.checkpoint_manager.directory)}")
        return path

    @tf.function
    def train_step(self, lr, hr, real=None):
        """
        Perform one supervised training step (pure-supervised API).

        Returns
        -------
        loss_value : tf.Tensor
            Loss for this batch.
        gnorm : tf.Tensor
            Global L2 norm of the gradient *before* clipping (useful for
            monitoring; ``GRAD_CLIP_NORM`` is the rescaled magnitude actually
            applied).
        """
        return self._train_step_impl(lr, hr, real)

    @tf.function(reduce_retracing=True)
    def train_steps(self, batches, learning_rates):
        """``len(learning_rates)`` training steps in one call, each on the
        next batch of the ``batches`` iterator, after setting its learning
        rate (what :meth:`_apply_lr` sets per step on the one-step path)."""
        for i in tf.range(tf.shape(learning_rates)[0]):
            # One step at a time: a step never starts before the last ends.
            tf.autograph.experimental.set_loop_options(parallel_iterations=1)
            batch = next(batches)
            self.checkpoint.optimizer.learning_rate.assign(learning_rates[i])
            self._train_step_impl(*batch)

    def _train_step_impl(self, lr, hr, real=None):
        """One step's graph: the gradient step, the step counter and the
        window statistics → ``(loss, pre-clip gradient norm)``. ``real``: the
        batch's real LR crops (raw electrons) for the equivariance penalty."""
        # The D4 element is read here, outside the (possibly XLA-compiled)
        # gradient step: the int32 step counter lives in host memory, which an
        # XLA step on a GPU cannot read.
        code = step_code(self.checkpoint.step)
        lam = ramp_weight(self.checkpoint.step, self._equivariance_weight, *self._equivariance_ramp)
        if self._equivariance is not None and real is not None:
            # Two compiled steps, chosen here outside XLA (which cannot
            # compile the model call inside a cond): before the ramp the
            # penalty's forward pass is skipped.
            outputs = tf.cond(lam > 0.0,
                              lambda: self._gradient_step(lr, hr, real, code, lam),
                              lambda: self._gradient_step(lr, hr, None, code, lam))
        else:
            outputs = self._gradient_step(lr, hr, real, code, lam)
        loss_value, gnorm, isotropy, brightness, equivariance = outputs

        # Step counter and window statistics stay on the device; the training
        # loop reads them once per validation window. The counter waits for
        # the step itself, so a batch that never came (a finite dataset ending
        # inside a multi-step call) never counts.
        with tf.control_dependencies([loss_value, gnorm]):
            step = self.checkpoint.step.assign_add(1)
        self._update_window(loss_value, gnorm, step, isotropy, brightness, equivariance)
        return loss_value, gnorm

    def _update_window(self, loss_value, gnorm, step, isotropy=0.0, brightness=0.0,
                       equivariance=0.0):
        """Fold one step into the window statistics."""
        self._win_loss_sum.assign_add(loss_value)
        self._win_equivariance_sum.assign_add(equivariance)
        self._win_isotropy_sum.assign_add(isotropy)
        self._win_brightness_sum.assign_add(brightness)
        self._win_gnorm_sum.assign_add(gnorm)
        self._win_gnorm_max.assign(tf.maximum(self._win_gnorm_max, gnorm))
        self._win_steps.assign_add(1.0)
        # Spike watch: post-warmup pre-clip |g|, non-finite counted as inf
        # (NaN would otherwise vanish inside tf.maximum).
        watched = tf.where(tf.math.is_finite(gnorm), gnorm, float("inf"))
        watched = tf.where(step > GRAD_SPIKE_SKIP_WARMUP_STEPS, watched, 0.0)
        self._win_spike_norm.assign(tf.maximum(self._win_spike_norm, watched))
        # The member's own early gradient scale: the spike bar of a first
        # window that straddles the warmup (see the train loop).
        early = tf.where(tf.math.is_finite(gnorm) & (step <= GRAD_SPIKE_SKIP_WARMUP_STEPS),
                         gnorm, 0.0)
        self._win_warmup_peak.assign(tf.maximum(self._win_warmup_peak, early))

    def _gradient_step_impl(self, lr, hr, real=None, code=None, lam=None):
        """Forward, loss, backward, global-norm clip and the Adam update →
        ``(loss, pre-clip gradient norm, isotropy penalty, brightness
        penalty, equivariance penalty)``; the loss excludes the penalties,
        the gradient includes them. ``real`` (raw-electron real LR crops)
        feeds the equivariance penalty with the D4 element ``code``
        (:func:`step_code`) at weight ``lam`` (:func:`ramp_weight`);
        ``real=None`` skips it."""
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
        """Add ``λ · mean(relu(-SR))`` to ``loss_value`` (no-op when λ=0).

        SR is the model's single output; the term penalises negativity in
        asinh space; ``relu(-sr)`` is 0 where sr ≥ 0 and grows linearly
        with how negative it is, a constant upward push on negative pixels.
        ``λ`` is a Python float, so this resolves at trace time.
        """
        if self.nonneg_sr_weight > 0:
            penalty = tf.reduce_mean(tf.nn.relu(-sr))
            return loss_value + self.nonneg_sr_weight * penalty
        return loss_value

    def evaluate(self, dataset):
        """
        Evaluate the model on a dataset.

        Parameters:
        -----------
        dataset : tf.data.Dataset
            Dataset to evaluate on.

        Returns:
        --------
        metrics : dict
            See ``models.common.evaluate`` — keys are ``psnr_stretched``,
            ``psnr_raw``, ``mae_stretched`` and ``psnr_band_stretched``
            (plus ``psnr_knee`` for a multi-knee member).
        """
        if self._knees:
            return evaluate(self.checkpoint.model, dataset, knees=self._knees,
                            output_knee=self._output_knee,
                            output_electrons=self._output_electrons)
        return evaluate(self.checkpoint.model, dataset, knee=self._asinh_knee)

    def restore(self, track: str = "latest"):
        """Resume from a checkpoint.

        ``track="latest"`` (default): the MOST RECENT checkpoint across both
        save-best tracks. The PSNR track (root dir) and the LOSS track
        (``loss_best/``) wrap the same checkpoint object but save on different
        triggers, so the higher ``step`` is whichever metric improved most
        recently.

        ``track="psnr"``: the PSNR-best track ONLY — the model evaluation
        actually uses. Continue-mode training resumes here: after a degenerate
        stretch (skip-only collapse) the loss track holds the collapsed
        weights at a HIGHER step, so max-step resume would continue from the
        wrong model.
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
            # Restore is cheap (small model); read the authoritative step the
            # same way the rollback path does, then keep the latest one.
            self.checkpoint.restore(path).expect_partial()
            s = int(self.checkpoint.step.numpy())
            if s >= best_step:
                best, best_step = path, s
        if best != candidates[-1]:
            self.checkpoint.restore(best).expect_partial()
        print(f"Model restored from checkpoint at step {self.checkpoint.step.numpy()}.")
