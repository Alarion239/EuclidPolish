"""The trainer writes a checkpoint identity sidecar, and a resumed run keeps it.

Targeted at the emission method so it needs no full training loop.
"""

from __future__ import annotations

import pytest
import tensorflow as tf

from euclid_polish.provenance.checkpoint import read_checkpoint_provenance
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training import run_record
from euclid_polish.training.trainer import Trainer


@pytest.fixture(autouse=True)
def _tmp_store(tmp_path, monkeypatch):
    """Mint checkpoint ids through a store under tmp, not the live data dir."""
    store = ProvStore(str(tmp_path / "prov"))
    monkeypatch.setattr(run_record, "default_store", lambda: store)
    return store


def _tiny_model():
    inp = tf.keras.Input(shape=(None, None, 1))
    out = tf.keras.layers.Conv2D(1, 3, padding="same")(inp)
    return tf.keras.Model(inp, out)


def test_trainer_emits_checkpoint_id(tmp_path):
    ckpt = str(tmp_path / "ckpt")
    tr = Trainer(_tiny_model(), checkpoint_dir=ckpt)
    tr.parts.record.stamp_checkpoints()
    stamp = read_checkpoint_provenance(ckpt)
    assert stamp is not None
    assert not stamp.id.is_sentinel


def test_resumed_trainer_keeps_the_same_id(tmp_path):
    ckpt = str(tmp_path / "ckpt")
    tr = Trainer(_tiny_model(), checkpoint_dir=ckpt)
    tr.parts.record.stamp_checkpoints()
    first = read_checkpoint_provenance(ckpt).id

    # A fresh Trainer over the same dir simulates resuming a run.
    tr2 = Trainer(_tiny_model(), checkpoint_dir=ckpt)
    tr2.parts.record.stamp_checkpoints()
    assert read_checkpoint_provenance(ckpt).id == first


def test_emit_is_best_effort_and_never_raises(tmp_path, monkeypatch):
    ckpt = str(tmp_path / "ckpt")
    tr = Trainer(_tiny_model(), checkpoint_dir=ckpt)

    # Force the write to fail; the trainer must swallow it, not crash training.
    monkeypatch.setattr(run_record, "write_checkpoint_provenance",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    tr.parts.record.stamp_checkpoints()   # must not raise
