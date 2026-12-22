"""One run of the training loop: steps, validations, checkpoints and what the guards decide."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from euclid_polish.observability.resource_sampler import read_process_rss_mb
from euclid_polish.observability.training_log import TrainingLog
from euclid_polish.training.checkpoints import RunCheckpoints
from euclid_polish.training.learning_rate import LearningRate
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.plateau import PlateauGuard
from euclid_polish.training.progress import Progress, RunCallbacks
from euclid_polish.training.run_record import RunRecord
from euclid_polish.training.spike_guard import SpikeGuard, SpikeLimits, resume_peak_seeds
from euclid_polish.training.steps import TrainingSteps, call_length
from euclid_polish.training.validation import Scores, log_row
from euclid_polish.training.window import Window, WindowStatistics


@dataclass(frozen=True, kw_only=True)
class RunPlan:
    """How long a run is, and when it validates and saves.

    Parameters
    ----------
    steps : int
        Last step, counted with those of a restored checkpoint.
    evaluate_every : int
        Steps between validations.
    save_best_only : bool
        Save only at a new best score.
    milestones : sequence of int
        Steps whose state is kept for good.

    Raises
    ------
    ValueError
        If a milestone is not a positive multiple of ``evaluate_every``.
    """

    steps: int
    evaluate_every: int
    save_best_only: bool
    milestones: Sequence[int]

    def __post_init__(self) -> None:
        steps = sorted({int(m) for m in self.milestones})
        if any(m <= 0 or m % int(self.evaluate_every) for m in steps):
            raise ValueError(f"milestones must be positive multiples of evaluate_every "
                             f"({int(self.evaluate_every)}), got {steps}")


@dataclass(frozen=True, kw_only=True)
class RunParts:
    """The parts of a trainer that a run drives."""

    training: TrainingSteps
    window: WindowStatistics
    learning_rate: LearningRate
    checkpoints: RunCheckpoints
    penalties: Penalties
    plateau: PlateauGuard | None
    spike_limits: SpikeLimits
    record: RunRecord
    band_names: tuple[str, ...]


def open_training_log(folder: str, columns: Sequence[str]) -> TrainingLog:
    """Open the log of the run in ``folder``, which is made if needed."""
    os.makedirs(folder, exist_ok=True)
    log = TrainingLog(os.path.join(folder, TrainingLog.FILENAME), columns)
    if log.rotated_backup:
        tqdm.write(f"  ↻ Rotated training log with stale header → "
                   f"{os.path.basename(log.rotated_backup)} (new columns)")
    return log


def score_restored_checkpoint(checkpoints: RunCheckpoints, validate: Callable[[], Scores],
                              log: TrainingLog, record: RunRecord) -> None:
    """Log the score of the restored checkpoint, and make sure that new ones are compared on the same images.

    The complete state in ``last/`` holds the scores to beat. They stay, unless they are not those of the best
    checkpoints: because the restored network now scores differently, so that the validation set or the full
    loss has changed, or because the run was killed between the saves of one validation. The checkpoints are
    then scored again (:func:`_rank_again`). Without ``last/`` the score of the restored checkpoint is the
    one to beat; if the full loss decides, another checkpoint can have a lower one, so they are scored too.
    """
    scores = validate()
    step = checkpoints.step
    log.append(log_row(step, scores, None, None))
    score = (f"PSNR str={scores.psnr_stretched:.3f} dB" if scores.full_loss is None
             else scores.full_loss.describe())
    if not checkpoints.resumed_complete and not checkpoints.by_full_loss:
        checkpoints.set_bars(psnr=scores.psnr_stretched,
                             loss=scores.combined_loss if np.isfinite(scores.combined_loss) else None)
        tqdm.write(f"  ▏baseline (restored ckpt @ step {step}): {score} — bar to beat, no save")
        return
    tqdm.write(f"  ▏baseline (restored ckpt @ step {step}): {score}")
    same = checkpoints.resumed_complete and checkpoints.scored_like_restored(scores)
    if same and not checkpoints.missed_a_save:
        tqdm.write("  ▏the scores to beat are those of the interrupted run")
        return
    if same:
        reason = "the run was killed while it saved a validation"
    elif checkpoints.resumed_complete:
        reason = "the validation has changed since the interrupted run"
    else:
        reason = "the full loss decides, and these checkpoints do not hold theirs"
    tqdm.write(f"  ▏{reason} — the best checkpoints are scored again and give the bars to beat")
    _rank_again(checkpoints, validate, scores, record, highest_psnr=checkpoints.best_psnr if same else None)


def _rank_again(checkpoints: RunCheckpoints, validate: Callable[[], Scores], restored: Scores,
                record: RunRecord, *, highest_psnr: float | None) -> None:
    """Score the checkpoints of both best tracks, and save the restored network where it beats them.

    So the scores to beat are always those of the checkpoints on disk. ``highest_psnr`` is that of the run so
    far, if it still counts.
    """
    found = []
    for track in (checkpoints.best, checkpoints.loss_best):
        if track.latest_checkpoint is None:
            found.append(None)
            continue
        with checkpoints.weights_of(track):
            found.append(validate())
    best, lowest = found
    psnrs = [scores.psnr_stretched for scores in ((best, restored) if checkpoints.by_full_loss else (best,))
             if scores is not None]
    if checkpoints.by_full_loss and highest_psnr is not None:
        psnrs.append(highest_psnr)
    full = best.full_loss.total if best is not None and best.full_loss is not None else float("inf")
    loss = float("inf") if lowest is None else lowest.combined_loss
    # A checkpoint whose score is not finite loses to any other.
    checkpoints.set_bars(psnr=max((psnr for psnr in psnrs if np.isfinite(psnr)), default=float("-inf")),
                         loss=loss if np.isfinite(loss) else float("inf"),
                         full_loss=full if np.isfinite(full) else float("inf"))
    improved = checkpoints.is_new_best(restored)
    loss_improved = restored.combined_loss < checkpoints.best_loss
    if improved:
        checkpoints.save_best(restored)
    if loss_improved:
        checkpoints.save_best_loss(restored.combined_loss)
    if improved or loss_improved:
        record.stamp_checkpoints()
        places = [*(["the run folder"] if improved else []), *(["loss_best/"] if loss_improved else [])]
        tqdm.write(f"  ✓ Checkpoint saved: the restored network (step {checkpoints.step}) is now in "
                   + " and ".join(places))


def forget_restored_scores(checkpoints: RunCheckpoints) -> None:
    """Let the first validation save, whatever the restored checkpoint scored."""
    checkpoints.set_bars(psnr=float("-inf"), loss=float("inf"), full_loss=float("inf"))
    tqdm.write("  ▏resume baseline disabled — save-best threshold reset; "
               "this run overwrites the previous best on its first eval")


class TrainingRun:
    """Train from the state of the checkpoints to the last step of a plan.

    Parameters
    ----------
    parts : RunParts
    plan : RunPlan
    callbacks : RunCallbacks
    validate : callable
        Scores the network.
    log : TrainingLog
    """

    def __init__(self, parts: RunParts, plan: RunPlan, callbacks: RunCallbacks,
                 validate: Callable[[], Scores], log: TrainingLog) -> None:
        self._parts = parts
        self._plan = plan
        self._callbacks = callbacks
        self._validate = validate
        self._log = log
        # The compiled step advances the counter of the checkpoint. The run counts along in Python, because
        # reading the counter after every step would make the GPU and Python take turns.
        self._step = self._start_step = parts.checkpoints.step
        self._progress = Progress(callbacks, self._start_step, plan.steps)
        for line in parts.penalties.describe():
            tqdm.write(line)
        self._clock = time.perf_counter()
        self._spikes = SpikeGuard(parts.spike_limits,
                                  resume_peak_seeds(log.path, self._start_step, parts.spike_limits))
        source = "training log"
        if parts.checkpoints.resumed_complete:
            self._restore_guards(parts.checkpoints.guards.values)
            source = "last checkpoint"
        spike_bar = self._spikes.describe(source)
        if spike_bar is not None:
            tqdm.write(spike_bar)
        parts.window.reset()

    def _guards(self) -> dict[str, Any]:
        """What the guards remember, for the complete checkpoints of ``last/``."""
        plateau = self._parts.plateau
        return {"learning_rate_scale": self._parts.learning_rate.scale, "spikes": self._spikes.state(),
                "plateau": None if plateau is None else plateau.state()}

    def _restore_guards(self, guards: dict[str, Any]) -> None:
        """Go on with the guards of the interrupted run."""
        rate, plateau = self._parts.learning_rate, self._parts.plateau
        rate.scale = float(guards["learning_rate_scale"])
        self._spikes.restore(guards["spikes"])
        if plateau is not None and guards["plateau"] is not None:
            plateau.restore(guards["plateau"])
        if rate.scale != 1.0:
            tqdm.write(f"  learning rate: the guards of the interrupted run cut it to {rate.scale:g} of the "
                       "schedule")

    def run(self, batches: Iterator[Any]) -> int | None:
        """Train on ``batches``; return what :meth:`Trainer.train
        <euclid_polish.training.trainer.Trainer.train>` returns."""
        go_on = True
        while go_on and self._step < self._plan.steps:
            go_on = self._advance(batches)
            if go_on and self._step % self._plan.evaluate_every == 0:
                go_on = self._finish_window()
        self._progress.close()
        return self._outcome(self._parts.checkpoints.save_final())

    def _outcome(self, last_step: int) -> int | None:
        """Return None if the run finished, else the step at which it ended."""
        plan = self._plan
        if last_step < plan.steps:
            return last_step
        if self._parts.checkpoints.best.latest_checkpoint is None:
            if plan.steps >= plan.evaluate_every:
                return last_step
            tqdm.write(f"  no validation ran (steps={plan.steps} < evaluate_every={plan.evaluate_every}), so "
                       "there is no best checkpoint; only final/ was saved")
        return None

    def _advance(self, batches: Iterator[Any]) -> bool:
        """Make the next call into TensorFlow. Return False if the batches ended."""
        training = self._parts.training
        n = call_length(self._step, start_step=self._start_step, steps=self._plan.steps,
                        per_call=training.per_call, evaluate_every=self._plan.evaluate_every,
                        callback_every=self._progress.callback_every)
        try:
            training.advance(batches, self._step, n)
        except (StopIteration, tf.errors.OutOfRangeError):
            self._step = self._parts.checkpoints.step
            self._progress.move_to(self._step)
            return False
        self._step += n
        self._progress.advance(n, self._step)
        return True

    def _finish_window(self) -> bool:
        """Judge the steps since the last validation, validate and save. Return False if the run gives up.

        The spike guard comes before validation, so that a network after a spike is never saved.
        """
        window = self._parts.window.read()
        if self._spikes.sees_spike(window, self._step):
            return self._answer_spike(window)
        if self._step in self._plan.milestones:
            self._parts.checkpoints.save_milestone(self._step)
        self._spikes.accept(window, self._step - self._plan.evaluate_every)
        scores = self._validate()
        duration_s = time.perf_counter() - self._clock
        self._print_status(window, scores, duration_s)
        row = log_row(self._step, scores, window, duration_s)
        self._log.append(row)
        self._save_best(scores, row)
        restored = False
        if self._parts.plateau is not None:
            restored = self._answer_collapse(self._parts.plateau, scores)
            self._answer_stall(self._parts.plateau, scores)
        # Last, so that it holds what this validation decided. A network without a finite score is unhealthy.
        # After a collapse, the state is no longer the network that was validated, but the best checkpoint.
        checkpoints = self._parts.checkpoints
        score = checkpoints.score_to_beat if restored else checkpoints.score_of(scores)
        if np.isfinite(score):
            checkpoints.save_last(self._guards(), score)
        self._clock = time.perf_counter()
        return True

    def _go_back(self, *, to_best: bool = False) -> None:
        """Restore the last healthy validation, or the best checkpoint, and take the run back to its step."""
        parts = self._parts
        if to_best:
            parts.checkpoints.go_back_to_best()
        else:
            parts.checkpoints.go_back()
        self._step = parts.checkpoints.step
        parts.learning_rate.apply(self._step)
        self._progress.go_back(self._step)
        parts.window.reset()

    def _answer_spike(self, window: Window) -> bool:
        """Roll back, and halve the learning rate if spikes repeat. Return False if that has not helped."""
        parts, limits, spikes = self._parts, self._parts.spike_limits, self._spikes
        spikes.count_rollback()
        outcome = ("restored last checkpoint" if parts.checkpoints.can_go_back
                   else "no checkpoint to restore")
        self._callbacks.announce(
            f"⚠ gradient spike |g|={window.spike_norm:.3g} in steps "
            f"{self._step - self._plan.evaluate_every + 1}–{self._step} — {outcome} "
            f"(rollback {spikes.rollbacks}/{limits.max_rollbacks})")
        self._go_back()
        if parts.plateau is not None:
            parts.plateau.rolled_back(self._step)
        go_on = self._halve_after_repeated_spikes()
        # A run that is killed before its next validation must not forget the spike.
        if parts.checkpoints.resumed_complete:
            parts.checkpoints.save_last(self._guards())
        return go_on

    def _halve_after_repeated_spikes(self) -> bool:
        """Halve the learning rate if spikes repeat. Return False if that has not helped."""
        parts, limits, spikes = self._parts, self._parts.spike_limits, self._spikes
        if not spikes.halving_is_due():
            return True
        parts.learning_rate.scale *= 0.5
        rate = parts.learning_rate.apply(self._step)
        self._callbacks.announce(
            f"↓ {limits.max_rollbacks} rollbacks — halved learning rate to {rate:.3g} "
            f"(halving {spikes.halvings}/{limits.max_lr_halvings}) and continuing")
        if not spikes.gives_up():
            return True
        self._callbacks.announce(
            f"✗ {spikes.halvings} LR halvings and still diverging — aborting. The setup is unstable; "
            f"check the data/loss scale.")
        return False

    def _print_status(self, window: Window, scores: Scores, duration_s: float) -> None:
        """Print the line of a validation, which log parsers read."""
        self._progress.show(loss=f"{window.loss:.3f}", PSNRs=f"{scores.psnr_stretched:.2f}",
                            PSNRr=f"{scores.psnr_raw:.2f}")
        status = (
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Step {self._step}/{self._plan.steps}: loss = {window.loss:.4f}, "
            f"PSNR(str/raw) = {scores.psnr_stretched:.3f}/{scores.psnr_raw:.3f} dB"
            f", |g| avg/max = {window.gnorm_avg:.3g}/{window.gnorm_max:.3g} "
            f"({duration_s:.2f}s)"
        )
        # Memory of the process, to see a leak. It comes after the fields that log parsers read.
        rss_mb = read_process_rss_mb()
        if rss_mb is not None:
            status += f", host RSS {rss_mb / 1024:.1f} GB"
        status += self._parts.penalties.status(window, self._step, self._parts.band_names)
        if scores.full_loss is not None:
            status += f", {scores.full_loss.describe()} (validation, final weights)"
        tqdm.write(status)

    def _save_best(self, scores: Scores, row: dict[str, Any]) -> None:
        """Save the state on the tracks whose best score it beats, and report the validation."""
        checkpoints, keep_all = self._parts.checkpoints, not self._plan.save_best_only
        checkpoints.note_psnr(scores.psnr_stretched)
        improved = keep_all or checkpoints.is_new_best(scores)
        loss_improved = keep_all or scores.combined_loss < checkpoints.best_loss
        if self._callbacks.validation is not None:
            self._callbacks.validation({**row, "total": self._plan.steps,
                                        "saved": improved or loss_improved})
        if improved:
            checkpoints.save_best(scores)
            name, value = "PSNR", f"PSNR str={scores.psnr_stretched:.3f}, raw={scores.psnr_raw:.3f} dB"
            if scores.full_loss is not None:
                name, value = "full loss", f"full_loss={scores.full_loss.total:.6g}"
            tqdm.write(f"  ✓ Checkpoint saved [best {name}] ({value})")
            self._note_new_best()
        if loss_improved and np.isfinite(scores.combined_loss):
            checkpoints.save_best_loss(scores.combined_loss)
            tqdm.write(f"  ✓ Checkpoint saved [best LOSS] → loss_best/ "
                       f"(combined_loss={scores.combined_loss:.5f})")
        if improved or loss_improved:
            self._parts.record.stamp_checkpoints()

    def _note_new_best(self) -> None:
        """Take back one plateau cut at a new best checkpoint, which shows that the stall is over."""
        plateau, rate = self._parts.plateau, self._parts.learning_rate
        if plateau is None:
            return
        plateau.new_best(self._step)
        # Without ``save_best_only`` every validation would count as a new best.
        if not self._plan.save_best_only:
            return
        scale = plateau.recover(rate.scale, self._step)
        if scale is None:
            return
        before = rate.apply(self._step)
        rate.scale = scale
        after = rate.apply(self._step)
        self._callbacks.announce(
            f"↑ new best at reduced LR — raised learning rate back {before:.3g} → {after:.3g} "
            f"({plateau.cuts} plateau cut(s) still applied)")

    def _answer_collapse(self, plateau: PlateauGuard, scores: Scores) -> bool:
        """Restore the best checkpoint and cut the learning rate if the PSNR stays far below the best one.

        Return whether that happened.
        """
        checkpoints, rate = self._parts.checkpoints, self._parts.learning_rate
        if not self._plan.save_best_only:
            return False
        before = rate.apply(self._step)
        best = checkpoints.best_psnr
        collapsed = (plateau.has_collapsed(scores.psnr_stretched, best, self._step)
                     and checkpoints.best.latest_checkpoint is not None)
        if not collapsed or rate.is_floor(before):
            return False
        rate.scale = plateau.cut(rate.scale)
        # The last validation is the collapsed network.
        self._go_back(to_best=True)
        plateau.restored(self._step)
        self._callbacks.announce(
            f"↺ degenerate plateau (PSNR stalled ≥{plateau.patience} steps at {scores.psnr_stretched:.3f} vs "
            f"best {best:.3f}) — restored best{'' if checkpoints.by_full_loss else '-PSNR'} checkpoint "
            f"@ step {self._step} and reduced "
            f"learning rate {before:.3g} → {rate.at(self._step):.3g}")
        return True

    def _answer_stall(self, plateau: PlateauGuard, scores: Scores) -> None:
        """Cut the learning rate, down to its minimum, if the watched metric has stalled."""
        rate = self._parts.learning_rate
        metric = scores.combined_loss if plateau.metric == "combined_loss" else scores.psnr_stretched
        if not plateau.has_stalled(self._step, metric):
            return
        before = rate.apply(self._step)
        if rate.is_floor(before):
            return
        rate.scale = plateau.cut(rate.scale)
        after = rate.apply(self._step)
        self._callbacks.announce(
            f"↓ plateau ({plateau.metric} flat for ≥{plateau.patience} steps) — reduced learning rate "
            f"{before:.3g} → {after:.3g}")
