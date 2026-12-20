"""The checkpoints of a training run: what they hold, when each is kept, and how a run goes back."""

from __future__ import annotations

import os
import re

import tensorflow as tf
from tqdm import tqdm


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


class RunCheckpoints:
    """Save and restore the state of a training run.

    The names of the objects in the checkpoint (``step``, ``psnr``, ``best_loss``, ``optimizer``, ``model``,
    ``isotropy``) are the format of the files on disk. ``psnr`` and ``best_loss`` are the scores that a new
    checkpoint has to beat.

    Parameters
    ----------
    folder : str
        The best PSNR is saved here, the best validation loss in ``loss_best/``, the last state in ``final/``
        and the milestones in ``milestones/``.
    model : tf.keras.Model
    optimizer : tf.keras.optimizers.Optimizer
    isotropy : tf.Module, optional
        The isotropy penalty, whose moving average has to resume and roll back with the network.

    Attributes
    ----------
    state : tf.train.Checkpoint
    best, loss_best, final : tf.train.CheckpointManager
        The tracks. Loaders use ``best`` unless asked. ``final`` exists because the two others stop when
        validation stops improving, and the rest of the run would be lost.
    """

    def __init__(self, folder: str, model: tf.keras.Model, optimizer: tf.keras.optimizers.Optimizer,
                 isotropy: tf.Module | None) -> None:
        self.state = tf.train.Checkpoint(
            step=tf.Variable(tf.constant(0)),
            psnr=tf.Variable(tf.constant(-1.0)),
            best_loss=tf.Variable(tf.constant(float("inf"))),
            optimizer=optimizer,
            model=model,
            **({} if isotropy is None else {"isotropy": isotropy}),
        )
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
        """The PSNR that a new checkpoint has to beat, in dB."""
        return float(self.state.psnr.numpy())

    @property
    def best_loss(self) -> float:
        """The validation loss that a new checkpoint has to beat."""
        return float(self.state.best_loss.numpy())

    def set_bars(self, *, psnr: float, loss: float | None) -> None:
        """Set the scores that a new checkpoint has to beat. ``loss`` None keeps the one it has."""
        self.state.psnr.assign(psnr)
        if loss is not None:
            self.state.best_loss.assign(loss)

    def save_best_psnr(self, psnr: float) -> None:
        """Save the state as the one with the best PSNR."""
        self.state.psnr.assign(psnr)
        self.best.save()

    def save_best_loss(self, loss: float) -> None:
        """Save the state as the one with the lowest validation loss."""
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
        """Delete what interrupted runs left in the folders of the two best tracks."""
        prune_orphaned_checkpoints(self.best.directory)
        prune_orphaned_checkpoints(self.loss_best.directory)

    def go_back(self) -> None:
        """Restore the checkpoint with the best PSNR, if there is one."""
        if self.best.latest_checkpoint:
            restore_keeping_loss_bar(self.state, self.best.latest_checkpoint)

    def resume(self, track: str) -> None:
        """Continue from a saved checkpoint, if there is one.

        Parameters
        ----------
        track : {"latest", "psnr"}
            ``"latest"`` takes the newest checkpoint of both tracks. ``"psnr"`` takes the one with the best
            PSNR: after a collapse, the newest one by loss can hold the collapsed network.
        """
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
