"""The checkpoints of a training run: what they hold, when each is kept, and how a run goes back."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import tensorflow as tf
from tqdm import tqdm

from euclid_polish.training.inference import checkpoint_step
from euclid_polish.training.validation import Scores

#: Folder of the rolling checkpoints with the complete state of a run, inside its checkpoint folder.
LAST_TRACK = "last"
#: Relative difference up to which two scores of one checkpoint count as equal. Another kind of GPU rounds
#: differently; another validation set moves the score by far more.
_SAME_SCORE = 1e-4


def last_state_step(folder: str) -> int | None:
    """Return the step at which a resumed run goes on from ``last/`` of its checkpoint folder.

    None if there is no such checkpoint, as in runs of older versions, or if the best checkpoint is newer,
    because the run was killed between the two saves. The run then goes on from the tracks of the best ones.
    """
    last = checkpoint_step(os.path.join(folder, LAST_TRACK))
    if last is None:
        return None
    best = checkpoint_step(folder)
    return None if best is not None and best > last else last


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


def restore_keeping_loss_bar(checkpoint: tf.train.Checkpoint, path: str) -> None:
    """Restore weights, optimizer and step from ``path``, but keep the lower ``best_loss``.

    The checkpoint of the PSNR track has an older ``best_loss``. With it, worse weights could replace those in
    ``loss_best/``.
    """
    best_loss = float(checkpoint.best_loss.numpy())
    checkpoint.restore(path).expect_partial()
    checkpoint.best_loss.assign(
        min(best_loss, float(checkpoint.best_loss.numpy())))


class SavedGuards(tf.train.experimental.PythonState):
    """What the guards of a run remember, as JSON inside a checkpoint.

    Attributes
    ----------
    values : dict
        What :meth:`RunCheckpoints.save_last` got, or what the restored checkpoint holds.
    """

    def __init__(self) -> None:
        super().__init__()
        self.values: dict[str, Any] = {}

    def serialize(self) -> str:
        """Return the values as text."""
        return json.dumps(self.values)

    def deserialize(self, string_value: str | bytes) -> None:
        """Take over the values of a checkpoint."""
        self.values = json.loads(string_value)


class RunCheckpoints:
    """Save and restore the state of a training run.

    The names of the objects in the checkpoint (``step``, ``psnr``, ``best_loss``, ``optimizer``, ``model``,
    ``isotropy``) are the format of the files on disk. ``psnr`` and ``best_loss`` are the scores that a new
    checkpoint has to beat. A run that selects by its full loss only keeps its highest PSNR in ``psnr``. The
    checkpoints of ``last/`` also hold the lowest full loss, their own score, the state of the guards and the
    number of saved checkpoints.

    Parameters
    ----------
    folder : str
        The best checkpoint is saved here, the lowest mean absolute error in ``loss_best/``, the two last
        healthy validations in ``last/``, the end of the run in ``final/`` and the milestones in
        ``milestones/``.
    model : tf.keras.Model
    optimizer : tf.keras.optimizers.Optimizer
    isotropy : tf.Module, optional
        The isotropy penalty, whose moving average has to resume and roll back with the network.
    by_full_loss : bool
        The best checkpoint has the lowest full loss. False: the highest PSNR.

    Attributes
    ----------
    state : tf.train.Checkpoint
    best, loss_best, last, final : tf.train.CheckpointManager
        The tracks. Loaders use ``best`` unless asked. A run resumes and rolls back to ``last``. ``final``
        exists because the best ones stop when validation stops improving, and the rest of the run would be
        lost.
    guards : SavedGuards
        What the guards remembered at the checkpoint that the run resumed from.
    """

    def __init__(self, folder: str, model: tf.keras.Model, optimizer: tf.keras.optimizers.Optimizer,
                 isotropy: tf.Module | None, *, by_full_loss: bool = False) -> None:
        self.by_full_loss = by_full_loss
        objects = {
            "step": tf.Variable(tf.constant(0)),
            "psnr": tf.Variable(tf.constant(-1.0)),
            "best_loss": tf.Variable(tf.constant(float("inf"))),
            "optimizer": optimizer,
            "model": model,
            **({} if isotropy is None else {"isotropy": isotropy}),
        }
        self.state = tf.train.Checkpoint(**objects)
        self.guards = SavedGuards()
        self._best_full_loss = tf.Variable(tf.constant(float("inf")))
        self._score = tf.Variable(tf.constant(float("nan")))
        # The counter names the checkpoints of the best tracks, so a resumed run has to go on counting.
        self._complete = tf.train.Checkpoint(
            **objects, best_full_loss=self._best_full_loss, score=self._score, guards=self.guards,
            saved=self.state.save_counter)
        self.last = tf.train.CheckpointManager(
            self._complete, directory=os.path.join(folder, LAST_TRACK), max_to_keep=2)
        # Whether ``last`` holds this run: not if it resumed from another track, until it saves there.
        self._last_is_mine = False
        self.best = tf.train.CheckpointManager(self.state, directory=folder, max_to_keep=3)
        self.loss_best = tf.train.CheckpointManager(
            self.state, directory=os.path.join(folder, "loss_best"), max_to_keep=3)
        self.final = tf.train.CheckpointManager(
            self.state, directory=os.path.join(folder, "final"), max_to_keep=1)

    @property
    def step(self) -> int:
        """The step counter."""
        return int(self.state.step.numpy())

    @property
    def best_psnr(self) -> float:
        """The highest PSNR so far, in dB, which a new checkpoint has to beat unless the full loss decides."""
        return float(self.state.psnr.numpy())

    @property
    def best_loss(self) -> float:
        """The mean absolute error that a new checkpoint in ``loss_best/`` has to beat."""
        return float(self.state.best_loss.numpy())

    @property
    def best_full_loss(self) -> float:
        """The full loss that a new checkpoint has to beat, if the full loss decides."""
        return float(self._best_full_loss.numpy())

    @property
    def resumed_complete(self) -> bool:
        """Whether the run goes on from ``last/``, with the state of the guards and the scores to beat."""
        return self._last_is_mine

    def set_bars(self, *, psnr: float, loss: float | None, full_loss: float | None = None) -> None:
        """Set the scores that a new checkpoint has to beat. ``loss`` or ``full_loss`` None keeps the one it
        has."""
        self.state.psnr.assign(psnr)
        if loss is not None:
            self.state.best_loss.assign(loss)
        if full_loss is not None:
            self._best_full_loss.assign(full_loss)

    def score_of(self, scores: Scores) -> float:
        """Return the score that decides which checkpoint is the best one."""
        return scores.psnr_stretched if scores.full_loss is None else scores.full_loss.total

    def is_new_best(self, scores: Scores) -> bool:
        """Say whether a validation beats the best checkpoint. A score that is not finite never does."""
        if self.by_full_loss:
            return self.score_of(scores) < self.best_full_loss
        return scores.psnr_stretched > self.best_psnr

    def save_best(self, scores: Scores) -> None:
        """Save the state as the best one."""
        if self.by_full_loss:
            self._best_full_loss.assign(self.score_of(scores))
        else:
            self.state.psnr.assign(scores.psnr_stretched)
        self.best.save()

    def note_psnr(self, psnr: float) -> None:
        """Keep the highest PSNR of a run whose full loss decides; the guard against a collapse reads it."""
        if self.by_full_loss and psnr > self.best_psnr:
            self.state.psnr.assign(psnr)

    def save_last(self, guards: Mapping[str, Any], score: float | None = None) -> None:
        """Save the complete state in ``last/``, under its step.

        Parameters
        ----------
        guards : mapping
            What the guards remember, as JSON types.
        score : float, optional
            The score of this state. None keeps that of the restored checkpoint.
        """
        self.guards.values = dict(guards)
        if score is not None:
            self._score.assign(score)
        self.last.save(checkpoint_number=self.step)
        self._last_is_mine = True

    def save_best_loss(self, loss: float) -> None:
        """Save the state as the one with the lowest mean absolute error."""
        self.state.best_loss.assign(loss)
        self.loss_best.save()

    def save_final(self) -> int:
        """Save the state at the end of the run and return its step."""
        self.final.save()
        step = self.step
        tqdm.write(f"  ✓ Checkpoint saved [final] → final/ (step {step})")
        return step

    def save_milestone(self, step: int) -> str:
        """Keep the state at ``step`` in a checkpoint folder of its own, and return its path."""
        directory = os.path.join(self.best.directory, "milestones", f"step_{int(step):09d}")
        path = tf.train.CheckpointManager(self.state, directory=directory,
                                          max_to_keep=1).save(checkpoint_number=int(step))
        tqdm.write(f"  ✓ Milestone kept → {os.path.relpath(path, self.best.directory)}")
        return path

    def prune(self) -> None:
        """Delete what interrupted runs left in the folders of the rolling tracks."""
        for track in (self.best, self.loss_best, self.last):
            if os.path.isdir(track.directory):
                prune_orphaned_checkpoints(track.directory)

    @property
    def can_go_back(self) -> bool:
        """Whether :meth:`go_back` has a checkpoint to restore."""
        return self._last_is_mine or self.best.latest_checkpoint is not None

    def go_back(self) -> None:
        """Restore the last healthy validation, if there is one.

        A run that resumed from the best checkpoint has none before its first validation, and restores that
        one. The scores to beat stay as they are.
        """
        if not self._last_is_mine:
            self.go_back_to_best()
            return
        bars = (self.state.psnr, self.state.best_loss, self._best_full_loss)
        values = [bar.numpy() for bar in bars]
        self._complete.restore(self.last.latest_checkpoint).expect_partial()
        for bar, value in zip(bars, values, strict=True):
            bar.assign(value)

    def go_back_to_best(self) -> None:
        """Restore the best checkpoint, if there is one."""
        if self.best.latest_checkpoint:
            restore_keeping_loss_bar(self.state, self.best.latest_checkpoint)

    def scored_like_restored(self, scores: Scores) -> bool:
        """Say whether a validation gives the restored state of ``last/`` the score it was saved with.

        Otherwise the validation set, or what the score counts, is not that of the interrupted run.
        """
        return math.isclose(self.score_of(scores), float(self._score.numpy()), rel_tol=_SAME_SCORE)

    @contextmanager
    def best_weights(self) -> Iterator[None]:
        """Give the network the weights of the best checkpoint for a while."""
        model = self.state.model
        weights = model.get_weights()
        tf.train.Checkpoint(model=model).restore(self.best.latest_checkpoint).expect_partial()
        try:
            yield
        finally:
            model.set_weights(weights)

    def resume(self, track: str) -> None:
        """Continue from a saved checkpoint, if there is one.

        Parameters
        ----------
        track : {"latest", "psnr"}
            ``"latest"`` takes the last healthy validation in ``last/``. A folder without it, or whose best
            checkpoint is newer, gives the newest checkpoint of the two best tracks. ``"psnr"`` takes the best
            checkpoint: after a collapse, the newest ones can hold the collapsed network.
        """
        if track != "psnr" and last_state_step(self.best.directory) is not None:
            self._complete.restore(self.last.latest_checkpoint).expect_partial()
            self._last_is_mine = True
            print(f"Model restored from checkpoint at step {self.step}.")
            return
        managers = (self.best,) if track == "psnr" else (self.best, self.loss_best)
        candidates = [m.latest_checkpoint for m in managers if m.latest_checkpoint]
        if not candidates:
            return
        newest, newest_step = candidates[0], -1
        for path in candidates:
            self.state.restore(path).expect_partial()
            if self.step >= newest_step:
                newest, newest_step = path, self.step
        if newest != candidates[-1]:
            self.state.restore(newest).expect_partial()
        print(f"Model restored from checkpoint at step {self.step}.")
