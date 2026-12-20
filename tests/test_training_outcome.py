"""What a training run says about its end, and what the spike guard says about a checkpoint."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.training import trainer as trainer_module
from euclid_polish.training.models.wdsr import wdsr
from euclid_polish.training.trainer import Trainer


def _dataset(*, endless: bool) -> tf.data.Dataset:
    rng = np.random.default_rng(0)
    batch = (rng.normal(size=(1, 8, 8, 4)).astype(np.float32), rng.normal(size=(1, 16, 16, 1)).astype(np.float32))
    dataset = tf.data.Dataset.from_tensors(batch)
    return dataset.repeat() if endless else dataset


@pytest.fixture
def trainer(tmp_path) -> Trainer:
    net = wdsr(scale=2, nchan_in=4, nchan_out=1, num_res_blocks=1, num_filters=4)
    return Trainer(net, checkpoint_dir=str(tmp_path / "ckpt"), learning_rate=1e-4)


def _train(trainer: Trainer, steps: int, warnings: list[str] | None = None, *, endless: bool = True) -> int | None:
    return trainer.train(_dataset(endless=endless), _dataset(endless=False), steps=steps, evaluate_every=2,
                         warn_callback=None if warnings is None else warnings.append)


@pytest.fixture
def spikes(monkeypatch) -> set[int]:
    """Steps whose window counts as a spike; empty means that every window does."""
    chosen: set[int] = set()
    monkeypatch.setattr(trainer_module, "_is_grad_spike",
                        lambda _norm, step, _threshold: not chosen or step in chosen)
    return chosen


def test_a_finished_run_returns_none(trainer):
    assert _train(trainer, 4) is None


def test_a_run_that_keeps_diverging_returns_the_step_at_which_it_gave_up(trainer, spikes, monkeypatch):
    monkeypatch.setattr(trainer_module, "GRAD_SPIKE_MAX_ROLLBACKS", 1)
    monkeypatch.setattr(trainer_module, "GRAD_SPIKE_MAX_LR_HALVINGS", 1)
    spikes.add(4)
    warnings: list[str] = []
    assert _train(trainer, 10, warnings) == 2       # back at the checkpoint of step 2
    assert "still diverging" in warnings[-1]


def test_a_run_without_a_best_checkpoint_did_not_finish(trainer, spikes):
    assert _train(trainer, 2) == 2


def test_a_run_too_short_for_a_validation_finished(trainer, capsys):
    assert _train(trainer, 1) is None
    assert "no validation ran (steps=1 < evaluate_every=2)" in capsys.readouterr().out


def test_a_run_whose_data_ended_did_not_finish(trainer):
    assert _train(trainer, 4, endless=False) == 1


def test_the_spike_guard_says_whether_it_restored_a_checkpoint(trainer, spikes):
    spikes.update({2, 6})
    warnings: list[str] = []
    _train(trainer, 8, warnings)
    assert warnings[0].startswith("⚠ gradient spike") and "— no checkpoint to restore (rollback 1/" in warnings[0]
    assert "— restored last checkpoint (rollback 2/" in warnings[1]
