"""A run that is interrupted goes on where it was: the complete checkpoints in ``last/``."""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.model import Model
from euclid_polish.training import run_setup
from euclid_polish.training.checkpoints import LAST_TRACK, RunCheckpoints, complete_the_end, last_state_step
from euclid_polish.training.full_loss import FullLoss
from euclid_polish.training.inference import checkpoint_step
from euclid_polish.training.run_setup import TrainSettings, build_plateau_guard
from euclid_polish.training.trainer import Trainer, stream_seed
from tests.golden.make_trainer_golden import PLATEAU
from tests.golden.make_trainer_golden import _run as run_scripted
from tests.test_full_loss import KNEES, LOSS, NETWORK, REAL, fields, network, penalties, stretch
from tests.test_training_api import pairs

STEPS, EVERY = 20, 4


class Killed(BaseException):
    """Stands for the end of the job's time."""


def batches(first: int = 0) -> tf.data.Dataset:
    """Batches in electrons that depend on the step alone."""
    def batch(step: np.int64) -> tuple[np.ndarray, ...]:
        rng = np.random.default_rng(int(step))
        hr = rng.gamma(0.4, 20.0, (2, 32, 32, 4)).astype(np.float32)
        lr = hr.reshape(2, 16, 2, 16, 2, 4).sum(axis=(2, 4)) + rng.normal(0, 5, (2, 16, 16, 4))
        return lr.astype(np.float32), hr, REAL[step % 5][None]

    def shaped(step: tf.Tensor) -> tuple[tf.Tensor, ...]:
        lr, hr, real = tf.numpy_function(batch, [step], [tf.float32] * 3)
        return (tf.ensure_shape(lr, (2, 16, 16, 4)), tf.ensure_shape(hr, (2, 32, 32, 4)),
                tf.ensure_shape(real, (1, 16, 16, 4)))

    return tf.data.Dataset.range(first, 10**6).map(shaped)


def validation(shift: float = 0.0) -> tf.data.Dataset:
    _sr, hr = fields(4)
    electrons = KNEES[0] * tf.sinh(hr[..., :4]) + shift
    lr = tf.nn.avg_pool2d(electrons, 2, 2, "VALID") * 4.0
    return tf.data.Dataset.from_tensor_slices(stretch(lr, electrons)).batch(2)


def trainer(folder: Path, *, full: bool = True) -> Trainer:
    net, terms = network(), penalties()
    settings = TrainSettings(plateau_lr_enabled=True, plateau_lr_patience=6, plateau_lr_cooldown=4,
                             plateau_lr_min_lr=1e-6, plateau_rollback_min_gap=50.0)
    return Trainer(net, loss=LOSS, learning_rate=lambda step: 3e-3 * (1 - tf.cast(step, tf.float32) / 40),
                   checkpoint_dir=str(folder), penalties=terms, knees=KNEES, plateau=build_plateau_guard(settings),
                   batch_stretch=stretch, band_names=("VIS", "Y_E", "J_E", "H_E"),
                   full_loss=FullLoss(net, LOSS, terms, knees=KNEES, held_out=REAL) if full else None)


def go(folder: Path, *, kill_at: int | None = None, **options: Any) -> Trainer:
    """Make a trainer in ``folder`` as a new job does, and train until ``kill_at`` or the end."""
    run = trainer(folder, **options)

    def at_a_step(step: int, _steps: int) -> None:
        if step == kill_at:
            raise Killed

    try:
        run.train(batches(int(run.checkpoint.step)), validation(), steps=STEPS, evaluate_every=EVERY,
                  step_callback=at_a_step, step_callback_every=1)
    except Killed:
        assert kill_at is not None
    return run


def state(folder: Path) -> dict[str, Any]:
    """Everything the newest checkpoint of ``last/`` holds. TensorFlow's own counters count files, not steps."""
    latest = tf.train.latest_checkpoint(str(folder / LAST_TRACK))
    return {re.sub("/.ATTRIBUTES/.*", "", name): tf.train.load_variable(latest, name)
            for name, _ in tf.train.list_variables(latest) if not name.startswith(("_", "save_counter"))}


def log(folder: Path) -> list[dict[str, str]]:
    """The rows of the validations that end a window, without the clock."""
    with (folder / "training_log.csv").open(newline="") as handle:
        return [{name: value for name, value in row.items() if name not in ("wall_time", "duration_s")}
                for row in csv.DictReader(handle) if not row["is_baseline"]]


def test_a_run_interrupted_twice_is_the_run_in_one_go(tmp_path):
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    go(whole)
    go(parts, kill_at=10)                                               # two steps after a validation
    assert last_state_step(str(parts)) == 8
    go(parts, kill_at=17)
    assert last_state_step(str(parts)) == 16
    go(parts)

    one, other = state(whole), state(parts)
    assert one["step"] == STEPS and one.keys() == other.keys()
    assert any(name.startswith("optimizer/") for name in one)
    assert any(name.startswith("isotropy/") for name in one)
    for name, value in one.items():
        assert np.array_equal(value, other[name]), name
    assert log(whole) == log(parts)
    assert checkpoint_step(str(whole)) == checkpoint_step(str(parts))


def test_the_best_checkpoint_has_the_lowest_full_loss_across_restarts(tmp_path):
    for kill_at in (6, 11, 18):
        go(tmp_path, kill_at=kill_at)
    run = go(tmp_path)
    rows = log(tmp_path)
    best = min(rows, key=lambda row: float(row["full_loss"]))
    assert checkpoint_step(str(tmp_path)) == int(best["step"])
    assert run.checkpoints.best_full_loss == pytest.approx(float(best["full_loss"]), rel=1e-6)
    assert run.checkpoints.best_psnr == pytest.approx(max(float(row["psnr_stretched"]) for row in rows), rel=1e-6)


def test_two_complete_checkpoints_are_kept_and_the_other_tracks_hold_what_they_did(tmp_path):
    go(tmp_path)
    kept = tf.train.get_checkpoint_state(str(tmp_path / LAST_TRACK))
    assert kept is not None
    assert [Path(path).name for path in kept.all_model_checkpoint_paths] == ["ckpt-16", "ckpt-20"]
    names = {name.split("/")[0] for track in ("", "loss_best", "final")
             for name, _ in tf.train.list_variables(str(tmp_path / track))}
    assert names == {"_CHECKPOINTABLE_OBJECT_GRAPH", "save_counter", "step", "psnr", "best_loss", "optimizer",
                     "model", "isotropy"}


def _final(folder: Path) -> tuple[int | None, dict[str, np.ndarray]]:
    reader = tf.train.load_checkpoint(str(folder / "final"))
    names = [name for name in reader.get_variable_to_shape_map() if name.startswith(("model/", "step/"))]
    return checkpoint_step(str(folder / "final")), {name: reader.get_tensor(name) for name in names}


@pytest.mark.parametrize("left", ["nothing", "an earlier end"])
def test_a_run_killed_before_its_last_save_gets_its_end_from_the_last_validation(tmp_path, left):
    go(tmp_path / "run")
    final = tmp_path / "run" / "final"
    step, weights = _final(tmp_path / "run")
    assert step == STEPS and not complete_the_end(str(tmp_path / "run"), STEPS)
    shutil.rmtree(final)
    if left != "nothing":                       # the end of a run of fewer steps, which was continued
        shutil.copytree(tmp_path / "run" / LAST_TRACK, final)
        (final / "checkpoint").write_text(f'model_checkpoint_path: "ckpt-{STEPS - EVERY}"\n')
        assert checkpoint_step(str(final)) == STEPS - EVERY
    assert not complete_the_end(str(tmp_path / "run"), STEPS + EVERY)         # the run has not ended
    assert complete_the_end(str(tmp_path / "run"), STEPS)
    again = _final(tmp_path / "run")
    assert again[0] == STEPS and again[1].keys() == weights.keys()
    for name, value in weights.items():
        np.testing.assert_array_equal(again[1][name], value)
    assert len(list(final.glob("*.index"))) == 1
    assert not complete_the_end(str(tmp_path / "run"), STEPS)


def test_a_folder_without_complete_checkpoints_goes_on_as_before(tmp_path):
    go(tmp_path, kill_at=14, full=False)
    best, loss_best = checkpoint_step(str(tmp_path)), checkpoint_step(str(tmp_path / "loss_best"))
    assert best is not None and loss_best is not None
    shutil.rmtree(tmp_path / LAST_TRACK)
    assert last_state_step(str(tmp_path)) is None
    old = trainer(tmp_path, full=False)
    assert (old.checkpoints.step, old.checkpoints.resumed_complete) == (max(best, loss_best), False)
    run = go(tmp_path, full=False)
    assert last_state_step(str(tmp_path)) == run.checkpoints.step == STEPS


def cut_the_rate_twice(folder: Path) -> None:
    """Write into ``last/`` that the spike guard has halved the learning rate twice."""
    run = trainer(folder)
    guards = run.checkpoints.guards.values
    run.checkpoints.save_last({**guards, "learning_rate_scale": 0.25, "spikes": {**guards["spikes"], "halvings": 2}})


def go_until_a_save_is_missed(folder: Path, step: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train until the job is killed at ``step``, after the best checkpoints are saved and before ``last/`` is."""
    save_last = RunCheckpoints.save_last

    def killed(self: RunCheckpoints, *args: Any) -> None:
        if self.step == step:
            raise Killed
        save_last(self, *args)

    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(RunCheckpoints, "save_last", killed)
        trainer(folder).train(batches(8), validation(), steps=STEPS, evaluate_every=EVERY)


def test_a_run_killed_between_the_saves_of_one_validation_repeats_its_window(tmp_path, monkeypatch, capsys):
    whole, killed = tmp_path / "whole", tmp_path / "killed"
    go(whole, kill_at=10)
    cut_the_rate_twice(whole)
    shutil.copytree(whole, killed)
    go(whole)

    go_until_a_save_is_missed(killed, 12, monkeypatch)
    assert (checkpoint_step(str(killed)), checkpoint_step(str(killed / LAST_TRACK))) == (12, 8)
    assert last_state_step(str(killed)) == 8
    assert run_setup.seed_of_examples(str(killed), TrainSettings(), 7) == stream_seed(7, 8)
    capsys.readouterr()
    run = go(killed)
    assert "killed while it saved" in capsys.readouterr().out
    assert run.parts.learning_rate.scale == 0.25
    assert json.loads(state(killed)["guards"])["spikes"]["halvings"] == 2

    one, other = state(whole), state(killed)
    assert one.keys() == other.keys()
    for name in one.keys() - {"saved"}:                                 # the number of the next file, not its content
        assert np.array_equal(one[name], other[name]), name
    assert checkpoint_step(str(whole)) == checkpoint_step(str(killed))


def test_the_checkpoints_of_a_missed_save_are_never_written_over(tmp_path, monkeypatch):
    go(tmp_path, kill_at=10)
    go_until_a_save_is_missed(tmp_path, 12, monkeypatch)
    newest = tf.train.latest_checkpoint(str(tmp_path))
    run = trainer(tmp_path)
    run.checkpoints.best.save()
    assert tf.train.latest_checkpoint(str(tmp_path)) != newest


def scores_of(folder: Path, data: tf.data.Dataset) -> tuple[float, float]:
    """The full loss of the best checkpoint and the mean absolute error of that in ``loss_best/``."""
    run, found = trainer(folder), []
    for track in (run.checkpoints.best, run.checkpoints.loss_best):
        run.checkpoint.restore(track.latest_checkpoint).expect_partial()
        found.append(run._validate(data, 10))
    assert found[0].full_loss is not None
    return found[0].full_loss.total, found[1].combined_loss


def spoil_the_best(folder: Path, factor: float) -> None:
    """Replace the checkpoints of the best tracks by a network of step 4 whose weights are ``factor`` times those."""
    run = trainer(folder)
    run.model.set_weights([factor * weights for weights in run.model.get_weights()])
    run.checkpoint.step.assign(4)
    run.checkpoints.best.save()
    run.checkpoints.loss_best.save()


@pytest.mark.parametrize("full", [True, False], ids=["another validation set", "another metric"])
def test_the_best_checkpoint_is_the_one_that_set_the_bar(tmp_path, capsys, full):
    """The restored network beats the best one on the new scores, so it has to take its place."""
    go(tmp_path, kill_at=14, full=full)
    spoil_the_best(tmp_path, 1.5)
    data = validation(shift=5.0 if full else 0.0)
    run = trainer(tmp_path)
    run.train(batches(12), data, steps=12, evaluate_every=EVERY)
    assert "the validation has changed" in capsys.readouterr().out
    assert [checkpoint_step(str(tmp_path / track)) for track in ("", "loss_best")] == [12, 12]
    assert (run.checkpoints.best_full_loss, run.checkpoints.best_loss) == pytest.approx(
        scores_of(tmp_path, data), rel=1e-5)


def test_a_better_best_checkpoint_stays_and_gives_the_bar(tmp_path):
    go(tmp_path, kill_at=6)
    spoil_the_best(tmp_path, 1.0)
    good = tmp_path / "good"
    shutil.copytree(tmp_path, good)
    run = trainer(tmp_path)                                             # now ``last/`` gets the worse network
    run.model.set_weights([1.5 * weights for weights in run.model.get_weights()])
    run.checkpoints.save_last(run.checkpoints.guards.values)
    data = validation(shift=5.0)
    expected = scores_of(tmp_path, data)
    run = trainer(tmp_path)
    run.train(batches(4), data, steps=4, evaluate_every=EVERY)
    assert scores_of(tmp_path, data) == expected
    assert (run.checkpoints.best_full_loss, run.checkpoints.best_loss) == pytest.approx(expected, rel=1e-5)


def test_a_run_goes_on_from_the_older_checkpoint_if_the_newest_is_damaged(tmp_path, capsys):
    """A job that is killed while it writes a rollback leaves new data beside the index of the old ones."""
    go(tmp_path, kill_at=10)
    index = tmp_path / LAST_TRACK / "ckpt-8.index"
    before = index.read_bytes()
    run = trainer(tmp_path)
    run.checkpoints.save_last({**run.checkpoints.guards.values, "note": "a longer state" * 20})
    index.write_bytes(before)
    capsys.readouterr()

    assert last_state_step(str(tmp_path)) == 4
    run = trainer(tmp_path)
    assert "ckpt-8 cannot be read" in capsys.readouterr().out
    assert (run.checkpoints.step, run.checkpoints.resumed_complete) == (4, True)
    run.checkpoints.go_back()                                           # a spike before the next validation
    assert run.checkpoints.step == 4
    go(tmp_path)
    assert last_state_step(str(tmp_path)) == STEPS


def test_a_run_restored_from_a_collapse_resumes_with_the_score_of_that_checkpoint(tmp_path):
    init = {**PLATEAU, "schedule": True}
    first = run_scripted(tmp_path / "run", tmp_path, norms=[1.0] * 15, ends=True, init=init,
                         scores=[(30, 0.5), (29, 0.49), (28, 0.45)], train={"steps": 30, "evaluate_every": 5})
    assert any("degenerate plateau" in line for line in first["printed"]) and first["step"] == 5
    second = run_scripted(tmp_path / "run", tmp_path, norms=[1.0], init=init, scores=[(30, 0.5)],
                          train={"steps": 5, "evaluate_every": 5})
    assert not any("the validation has changed" in line for line in second["printed"])
    assert second["best"] == first["best"] == ["30", "0.45"]


def test_forgetting_the_scores_forgets_the_full_loss_too(tmp_path):
    go(tmp_path, kill_at=10)
    run = trainer(tmp_path)
    run.train(batches(8), validation(), steps=12, evaluate_every=EVERY, compute_resume_baseline=False)
    assert checkpoint_step(str(tmp_path)) == 12


# -- the examples after a restart -- #

def test_the_seed_of_the_examples_changes_with_the_step_and_repeats():
    assert stream_seed(7, 0) == 7                                       # a new run draws as it always did
    seeds = [stream_seed(7, step) for step in range(1000, 100_000, 1000)] + [stream_seed(8, 1000), 7]
    assert len(set(seeds)) == len(seeds)
    assert stream_seed(7, 5000) == stream_seed(7, 5000)
    assert all(0 <= seed < 2**32 for seed in seeds)                     # what numpy.random.seed takes


@pytest.fixture
def drawn(monkeypatch) -> Iterator[list[int | None]]:
    """The seeds that the examples of each call of ``Model.train`` are drawn with."""
    seeds: list[int | None] = []
    source = type(pairs())
    original = source.train_dataset

    def train_dataset(self: Any, *, batch_size: int, seed: int | None) -> tf.data.Dataset:
        seeds.append(seed)
        return original(self, batch_size=batch_size, seed=seed)

    monkeypatch.setattr(source, "train_dataset", train_dataset)
    yield seeds


def test_a_continued_run_does_not_see_the_first_examples_again(tmp_path, drawn):
    def run(steps: int, **options: Any) -> None:
        Model(str(tmp_path), **NETWORK).train(steps=steps, data=pairs(), batch_size=2, evaluate_every=2,
                                              loss_norm="l2", **options)

    run(2)
    run(4)
    run(6, resume_track="psnr")
    shutil.rmtree(tmp_path / LAST_TRACK)
    run(8)                                                              # a folder of an older version
    assert drawn == [5, stream_seed(5, 2), 5, 5]


def test_the_real_crops_after_a_restart_are_new_ones(tmp_path):
    tiles = tmp_path / "tiles.npy"
    np.save(tiles, np.random.default_rng(0).normal(5, 5, (40, 24, 24, 4)).astype(np.float32))
    settings = TrainSettings(real_equivariance=0.3, real_equivariance_tiles=str(tiles), batch_size=2)

    def first() -> np.ndarray:
        made = run_setup.with_real_sky(tf.data.Dataset.from_tensors((0.0, 0.0)).repeat(), settings, lr_crop=8,
                                       folder=str(tmp_path / "run"), pixel_scale_arcsec=0.1, stretch=stretch,
                                       seed=None, kind="EuclidPOLISH")
        return next(iter(made.train))[2].numpy()

    new = first()
    assert np.array_equal(new, first())
    go(tmp_path / "run", kill_at=6)
    again = first()
    assert not np.array_equal(new, again) and np.array_equal(again, first())
