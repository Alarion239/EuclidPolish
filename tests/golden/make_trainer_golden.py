"""Golden cases of ``Trainer.train``: what it prints, logs, saves and decides.

A network with one weight trains on batches that set the norm of every gradient, and validation returns scores
from a list, so each case drives the guards on purpose: gradient spikes, NaN, collapse, plateaus, a resumed
run, a data set that ends. Job files, the console and resumed runs rely on these decisions and lines.

:data:`REFERENCE` is from before runs kept the complete state of their last validations in ``last/``, and stays as it
is. ``python -m tests.golden.make_trainer_golden`` writes :data:`LAST_REFERENCE`, which holds the runs with ``last/``;
do it only when a change is intended.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np
import tensorflow as tf
import tf_keras

from euclid_polish.provenance.store import ProvStore
from euclid_polish.training import trainer as trainer_module
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.run_setup import TrainSettings, build_plateau_guard
from euclid_polish.training.spike_guard import SpikeLimits
from euclid_polish.training.trainer import Trainer

REFERENCE = Path(__file__).with_name("trainer.json")
LAST_REFERENCE = Path(__file__).with_name("trainer_last.json")

NAN = float("nan")
_DIGITS = 5
#: What depends on the clock or the machine.
_VOLATILE = ((re.compile(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]"), "[<time>]"), (re.compile(r"\(\d+\.\d\ds\)"), "(<s>)"),
             (re.compile(r", host RSS \d+\.\d GB"), ""), (re.compile(r"training_log\.\d+[\w.-]*\.bak"), "<backup>"),
             (re.compile(r"Temporary data file .*"), "<temporary file>"))
_CLOCK_COLUMNS = ("wall_time", "duration_s")

#: The guard in these small runs: 5 steps of warmup, spikes from |g| = 20 or 10 times the recent ones.
LIMITS = SpikeLimits(skip_norm=20.0, warmup_steps=5, max_rollbacks=2, max_lr_halvings=2, relative=10.0)
PLATEAU = {"plateau_lr_enabled": True, "plateau_lr_factor": 0.5, "plateau_lr_patience": 10,
           "plateau_lr_min_delta": 0.0, "plateau_lr_min_delta_rel": 0.01, "plateau_lr_cooldown": 5,
           "plateau_lr_min_lr": 2e-4, "plateau_rollback_min_gap": 0.5}

#: Every case is a list of runs in one folder. ``norms`` holds the gradient norm of every batch and
#: ``scores`` the ``(PSNR, loss)`` of every validation; the last entry of both repeats.
CASES: dict[str, list[dict[str, Any]]] = {
    "improves_then_stalls": [{"norms": [1.0], "scores": [(30, 0.5), (31, 0.6), (31, 0.4), (30.5, 0.45)],
                              "train": {"steps": 20, "evaluate_every": 5, "milestones": (10, 5, 20, 40),
                                        "step_callback_every": 3}}],
    "several_steps_per_call": [{"norms": [1.0, 2.0, 4.0], "scores": [(30, 0.5), (31, 0.4), (29, 0.6)],
                                "init": {"steps_per_call": 4, "schedule": True},
                                "train": {"steps": 17, "evaluate_every": 7, "step_callback_every": 5}}],
    "saves_every_validation": [{"norms": [1.0], "scores": [(30, 0.5), (29, NAN), (28, 0.7)],
                                "train": {"steps": 6, "evaluate_every": 2, "save_best_only": False}}],
    "too_short_to_validate": [{"norms": [1.0], "scores": [], "train": {"steps": 3, "evaluate_every": 5}}],
    "data_ends": [{"norms": [1.0] * 7, "ends": True, "scores": [(30, 0.5)],
                   "train": {"steps": 20, "evaluate_every": 5}}],
    "data_ends_in_a_long_call": [{"norms": [1.0] * 7, "ends": True, "scores": [(30, 0.5)],
                                  "init": {"steps_per_call": 4}, "train": {"steps": 20, "evaluate_every": 5}}],
    "one_spike": [{"norms": [1.0] * 12 + [500.0] + [1.0], "scores": [(30, 0.5), (31, 0.6), (32, 0.4), (33, 0.3)],
                   "train": {"steps": 20, "evaluate_every": 5}}],
    "a_spike_keeps_the_loss_to_beat": [{
        "norms": [1.0] * 17 + [500.0] + [1.0], "scores": [(30, 0.5), (29, 0.2), (28, 0.3), (31, 0.4), (32, 0.1)],
        "train": {"steps": 20, "evaluate_every": 5}}],
    "a_spike_in_a_long_call": [{"norms": [1.0] * 12 + [500.0] + [1.0], "init": {"steps_per_call": 25, "schedule": True},
                                "scores": [(30, 0.5), (31, 0.6), (32, 0.4), (33, 0.3)],
                                "train": {"steps": 20, "evaluate_every": 5, "step_callback_every": 4}}],
    "nan_before_any_checkpoint": [{"norms": [1.0] * 7 + [NAN] + [1.0], "scores": [],
                                   "train": {"steps": 100, "evaluate_every": 10}}],
    "nan_after_a_checkpoint": [{"norms": [1.0] * 13 + [NAN] + [1.0], "scores": [(30, 0.5), (31, 0.4), (32, 0.3)],
                                "init": {"schedule": True}, "train": {"steps": 15, "evaluate_every": 5}}],
    "spikes_until_it_gives_up": [{"norms": [1.0] * 5 + [500.0], "scores": [(30, 0.5)], **{
        "init": {"schedule": True, **PLATEAU}, "train": {"steps": 40, "evaluate_every": 5}}}],
    "two_spikes_halve_the_rate": [{"norms": [1.0] * 5 + [500.0] * 10 + [1.0], "init": {"schedule": True},
                                   "scores": [(30, 0.5), (31, 0.4), (32, 0.3)],
                                   "train": {"steps": 15, "evaluate_every": 5}}],
    "large_ordinary_gradients_of_the_warmup": [{
        "norms": [40.0] * 12 + [500.0] * 8 + [60.0], "scores": [(30, 0.5), (31, 0.4), (32, 0.3), (33, 0.2)],
        "train": {"steps": 20, "evaluate_every": 8}}],
    "resumes": [
        {"norms": [1.0], "scores": [(30, 0.5), (29, 0.4)], "train": {"steps": 10, "evaluate_every": 5}},
        {"norms": [30.0], "scores": [(29.5, 0.45), (29.2, 0.5), (31, 0.44)], "spoil": "orphan",
         "train": {"steps": 20, "evaluate_every": 5}}],
    "resumes_the_psnr_track_without_a_baseline": [
        {"norms": [1.0], "scores": [(30, 0.5), (29, 0.4)], "train": {"steps": 10, "evaluate_every": 5}},
        {"norms": [1.0], "scores": [(10, 5.0), (9, 4.0)], "init": {"resume_track": "psnr"},
         "train": {"steps": 15, "evaluate_every": 5, "compute_resume_baseline": False}}],
    "resumes_after_the_end": [
        {"norms": [1.0], "scores": [(30, 0.5)], "train": {"steps": 5, "evaluate_every": 5}},
        {"norms": [1.0], "scores": [(30, NAN)], "spoil": "no last", "train": {"steps": 5, "evaluate_every": 5}}],
    "resumes_with_the_peaks_of_the_log": [
        {"norms": [15.0], "scores": [(30, 0.5), (31, 0.4), (32, 0.3)], "train": {"steps": 15, "evaluate_every": 5}},
        {"norms": [100.0] * 5 + [200.0] * 2 + [1.0], "scores": [(32, 0.3), (33, 0.2), (34, 0.1), (35, 0.09)],
         "spoil": "no last", "train": {"steps": 30, "evaluate_every": 5}}],
    "goes_on_from_the_last_validation": [
        {"norms": [1.0], "scores": [(30, 0.5), (29, 0.4), (28, 0.6)], "train": {"steps": 15, "evaluate_every": 5}},
        {"norms": [1.0], "scores": [(28, 0.6), (29.5, 0.45), (31, 0.3)], "init": {"seed": 3},
         "train": {"steps": 25, "evaluate_every": 5}}],
    "goes_on_with_another_validation_set": [
        {"norms": [1.0], "scores": [(30, 0.5), (28, 0.6)], "train": {"steps": 10, "evaluate_every": 5}},
        # The scores of the restored network, of the best checkpoint and of loss_best/, then those of the run.
        {"norms": [1.0], "scores": [(20, 0.8), (22, 0.7), (22, 0.7), (21, 0.75), (23, 0.6)],
         "train": {"steps": 20, "evaluate_every": 5}}],
    "goes_on_with_the_halved_rate": [
        {"norms": [1.0] * 5 + [500.0] * 10 + [1.0], "init": {"schedule": True, **PLATEAU},
         "scores": [(30, 0.5), (29.9, 0.5)], "train": {"steps": 10, "evaluate_every": 5}},
        {"norms": [1.0], "init": {"schedule": True, **PLATEAU}, "scores": [(29.9, 0.5), (31, 0.4)],
         "train": {"steps": 15, "evaluate_every": 5}}],
    "a_log_with_other_columns": [{"norms": [1.0], "scores": [(30, 0.5)], "spoil": "old log",
                                  "train": {"steps": 5, "evaluate_every": 5}}],
    "plateau_cuts_down_to_the_floor": [{
        "norms": [1.0], "init": {**PLATEAU, "plateau_lr_recovery": False},
        "scores": [(30, 0.5), *[(29.9, 0.5)] * 11], "train": {"steps": 60, "evaluate_every": 5}}],
    "plateau_on_the_psnr_and_recovery": [{
        "norms": [1.0], "init": {**PLATEAU, "plateau_lr_metric": "psnr_stretched", "schedule": True},
        "scores": [(30, 0.5), *[(29.9, 0.5)] * 5, (31, 0.4), (30.9, 0.4), (32, 0.3), *[(31.9, 0.3)] * 3],
        "train": {"steps": 60, "evaluate_every": 5}}],
    "collapse_restores_the_best": [{
        "norms": [1.0], "init": {**PLATEAU, "schedule": True},
        "scores": [(30, 0.5), (29, 0.49), (28, 0.45), (28, 0.44), (28, 0.43), (30.4, 0.4), (31, 0.3), (31.5, 0.2)],
        "train": {"steps": 30, "evaluate_every": 5, "step_callback_every": 5}}],
    "collapse_at_the_floor": [{
        "norms": [1.0], "init": {**PLATEAU, "plateau_lr_min_lr": 1.0},
        "scores": [(30, 0.5), *[(28, 0.5)] * 4], "train": {"steps": 25, "evaluate_every": 5}}],
    "no_rollback_without_a_best": [{
        "norms": [1.0], "init": PLATEAU, "scores": [(30, 0.5), *[(28, 0.5)] * 4],
        "train": {"steps": 25, "evaluate_every": 5, "save_best_only": False}}],
    "a_spike_restarts_the_plateau_guard": [{
        "norms": [1.0] * 22 + [500.0] + [1.0], "init": PLATEAU,
        "scores": [(30, 0.5), *[(29.9, 0.5)] * 11], "train": {"steps": 30, "evaluate_every": 5}}],
    "seed_and_provenance": [{"norms": [1.0], "scores": [(30, 0.5)],
                             "init": {"seed": 3, "provenance_fields": {"noise_model": "test"}},
                             "train": {"steps": 5, "evaluate_every": 5}}],
    "isotropy_and_equivariance": [{"norms": [1.0], "scores": [(30, 0.5), (31, 0.4)], "penalties": True,
                   "init": {"band_names": ("VIS",)}, "train": {"steps": 10, "evaluate_every": 5}}],
    "bands_and_knees": [{"norms": [1.0], "scores": [(30, 0.5)], "bands": (31.0, 29.0), "knee_scores": (28.0, 32.0),
                         "init": {"band_names": ("g", "r"), "knees": (0.1, 10.0)},
                         "train": {"steps": 5, "evaluate_every": 5}}],
}


class _Weight(tf_keras.layers.Layer):
    """Multiply the input by one weight, 1 at the start."""

    def build(self, input_shape: Any) -> None:
        self.weight = self.add_weight(name="weight", shape=(), initializer="ones")

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return self.weight * x


class _Isotropy(tf.Module):
    """Stands in for the isotropy penalty, with a state that checkpoints hold."""

    knee_e, decay, tolerance = 0.5, 0.9, 0.05

    def __init__(self) -> None:
        super().__init__()
        self.calls = tf.Variable(0.0)

    def penalty(self, sr: tf.Tensor, hr: tf.Tensor) -> tf.Tensor:
        self.calls.assign_add(1.0)
        return tf.reduce_mean(tf.square(sr - hr))

    def excess(self) -> np.ndarray:
        return np.array([float(self.calls.numpy())])

    def describe(self) -> str:
        return "stand-in isotropy"


class _Equivariance:
    """Stands in for the real-sky penalty."""

    def penalty(self, net: Any, real: tf.Tensor, code: tf.Tensor) -> tf.Tensor:
        return self.penalty_of(real, self.outputs(net, real, code), code)

    def outputs(self, net: Any, real: tf.Tensor, code: tf.Tensor, pasted_e: Any = None) -> tf.Tensor:
        return net(real, training=True)

    def penalty_of(self, real: tf.Tensor, both: tf.Tensor, code: tf.Tensor, pasted_e: Any = None) -> tf.Tensor:
        return tf.reduce_mean(tf.square(both))

    def describe(self) -> str:
        return "stand-in equivariance"


def _loss(sr: tf.Tensor, hr: tf.Tensor) -> tf.Tensor:
    """A loss whose gradient is ``hr``, or NaN once the weight is NaN."""
    return tf.reduce_mean(sr * hr) + 0.0 * tf.reduce_mean(tf.square(sr))


def _penalties() -> dict[str, Any]:
    return {"penalties": Penalties(isotropy=cast(Any, _Isotropy()), isotropy_weight=0.5,
                                   equivariance=cast(Any, _Equivariance()), equivariance_weight=0.25,
                                   equivariance_ramp=(3, 8)),
            "batch_stretch": lambda lr, hr: (lr, hr), "knees": (0.1, 10.0)}


def _schedule(step: tf.Tensor) -> tf.Tensor:
    """A learning rate that falls at every step, in numbers that binary fractions hold."""
    return 1e-3 * (1.0 - tf.cast(step, tf.float32) / 128.0)


def _batches(norms: Iterable[float], *, ends: bool, real: bool) -> tf.data.Dataset:
    """Batches whose gradient has these norms; the last norm goes on forever unless the data ``ends``."""
    norms = np.float32(list(norms))

    def batch(norm: tf.Tensor) -> tuple[tf.Tensor, ...]:
        pair = tf.ones((1, 1, 1, 1)), tf.reshape(norm, (1, 1, 1, 1))
        return (*pair, tf.ones((1, 1, 1, 1))) if real else pair

    data = tf.data.Dataset.from_tensor_slices(norms)
    return (data if ends else data.concatenate(tf.data.Dataset.from_tensors(norms[-1]).repeat())).map(batch)


def _spoil(folder: Path, how: str | None) -> None:
    """Leave in the folder what an interrupted or an older run leaves."""
    if how in ("orphan", "no last"):                # versions before the track last/
        shutil.rmtree(folder / "last")
    if how == "orphan":
        (folder / "ckpt-77.index").touch()
        (folder / "ckpt-77.data-00000-of-00001").touch()
    elif how == "old log":
        folder.mkdir()
        (folder / "training_log.csv").write_text("step,loss\n1,0.5\n")


def _rounded(value: Any) -> Any:
    """``value`` as JSON has it, with the digits that all machines agree on."""
    if isinstance(value, Mapping):
        return {key: "<clock>" if key in _CLOCK_COLUMNS and item != "" else _rounded(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{_DIGITS}g}"
    return value


def _csv(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None                             # no validation ran
    with path.open(newline="") as handle:
        header, *rows = list(csv.reader(handle))
    return {"header": header, "rows": [
        ["<clock>" if name in _CLOCK_COLUMNS and item else item if "." not in item else _rounded(float(item))
         for name, item in zip(header, row, strict=True)] for row in rows]}


def _value(stored: Any) -> Any:
    """What a checkpoint holds under one name: numbers, or the state of the guards as JSON."""
    return json.loads(stored) if isinstance(stored, bytes) else stored.tolist()


def _checkpoints(folder: Path) -> dict[str, Any]:
    """The files of the run, what every checkpoint index lists, and the weight and step of every checkpoint."""
    files = sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file())
    states = {}
    for index in sorted(folder.rglob("checkpoint")):
        state = tf.train.get_checkpoint_state(str(index.parent))
        assert state is not None
        states[str(index.parent.relative_to(folder))] = {
            Path(path).name: {re.sub("/.ATTRIBUTES/(VARIABLE_VALUE|PYTHON_STATE)$", "", name):
                              _rounded(_value(tf.train.load_variable(path, name)))
                              for name, _ in tf.train.list_variables(path) if not name.startswith("_")}
            for path in state.all_model_checkpoint_paths}
    return {"files": [re.sub(r"training_log\..*\.bak", "<backup>", name) for name in files], "states": states}


def _run(folder: Path, root: Path, *, norms: list[float], scores: list[tuple[float, float]], train: dict[str, Any],
         init: Mapping[str, Any] = {}, ends: bool = False, spoil: str | None = None, penalties: bool = False,
         bands: tuple[float, ...] | None = None, knee_scores: tuple[float, ...] | None = None) -> dict[str, Any]:
    """Make a trainer in ``folder``, train it, and describe everything that can be seen from outside."""
    _spoil(folder, spoil)
    init = dict(init)
    rate = _schedule if init.pop("schedule", False) else 1e-3
    settings = TrainSettings(**{name: init.pop(name) for name in list(init) if name.startswith("plateau_")})
    remaining = [tuple(map(float, score)) for score in scores]

    def scripted(_dataset: tf.data.Dataset) -> dict[str, tf.Tensor]:
        psnr, loss = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        metrics = {"psnr_stretched": psnr, "psnr_raw": psnr + 10.0, "mae_stretched": loss}
        if bands is not None:
            metrics["psnr_band_stretched"] = bands
        if knee_scores is not None:
            metrics["psnr_knee"] = knee_scores
        return {name: tf.constant(value) for name, value in metrics.items()}

    network = tf_keras.Sequential([tf_keras.Input((1, 1, 1)), _Weight()])
    calls: list[Any] = []
    printed = io.StringIO()
    with mock.patch.object(trainer_module, "SPIKE_LIMITS", LIMITS), contextlib.redirect_stdout(printed):
        trainer = Trainer(network, loss=_loss, learning_rate=rate,
                          checkpoint_dir=str(folder), min_learning_rate=settings.plateau_lr_min_lr,
                          plateau=build_plateau_guard(settings),
                          provenance_store=ProvStore(str(root / "store")), **(_penalties() if penalties else {}),
                          **init)
        with mock.patch.object(trainer, "evaluate", scripted):
            result = trainer.train(
                _batches(norms, ends=ends, real=penalties), tf.data.Dataset.range(1), **train,
                step_callback=lambda step, total: calls.append(["step", step, total]),
                eval_callback=lambda row: calls.append(["eval", _rounded(row)]),
                warn_callback=lambda message: calls.append(["warn", message]))
    lines = printed.getvalue()
    for pattern, text in _VOLATILE:
        lines = pattern.sub(text, lines)
    return {"returned": result, "printed": lines.replace(str(root), "<root>").splitlines(), "calls": calls,
            "scores_left": len(remaining), "learning_rate": _rounded(float(trainer.checkpoint.optimizer.learning_rate)),
            "step": int(trainer.checkpoint.step), "best": _rounded([float(trainer.checkpoint.psnr),
                                                                    float(trainer.checkpoint.best_loss)]),
            "log": _csv(folder / "training_log.csv"), **_checkpoints(folder)}


def run_case(name: str, root: Path) -> list[dict[str, Any]]:
    """Run one case in an empty folder; return one description per run."""
    seen = [_run(root / "run", root, **options) for options in CASES[name]]
    return json.loads(json.dumps(seen))


def main() -> None:
    """Write the reference of the runs with ``last/``."""
    cases = {}
    for name in CASES:
        with tempfile.TemporaryDirectory() as folder:
            cases[name] = run_case(name, Path(folder))
    text = ",\n".join(f"{json.dumps(name)}: [\n" + ",\n".join(
        " {" + ",\n  ".join(f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}"
                            for key, value in run.items()) + "}" for run in runs) + "]" for name, runs in cases.items())
    LAST_REFERENCE.write_text("{" + text + "}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
