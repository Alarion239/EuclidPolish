"""Loading a stored network by its label, and the runner that keeps the loaded ones."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from euclid_polish.training.models.wdsr import wdsr
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble import EnsembleModel
from euclid_polish_lab.eval.stored_models import locations, milestones, networks, prediction
from tests._model_fixtures import write_member

KNEES = [0.1, 10.0, 1000.0]


@pytest.fixture
def base(tmp_path, monkeypatch):
    """170 to 172 are active (171 without stars, 172 half copied), 279 and 280 are universal models
    (280 without its recipe), 290 is archived."""
    folder = str(tmp_path / "ensemble")
    ensemble_registry.add_universal_entry(folder, "279")
    ensemble_registry.add_universal_entry(folder, "280")
    registry = ensemble_registry.registry_path(folder)
    with open(registry) as handle:
        content = json.load(handle)
    with open(registry, "w") as handle:
        json.dump({**content, "archived": [{"name": "member_290"}]}, handle)
    write_member(folder, 170)
    write_member(folder, 171, origin={"starless": True})
    os.remove(os.path.join(write_member(folder, 172), "ckpt-5.index"))
    write_member(folder, 279)
    os.remove(os.path.join(write_member(folder, 280), "origin.json"))
    write_member(folder, 290)
    monkeypatch.setattr(locations, "ensemble_dir", lambda: folder)
    return folder


@pytest.mark.parametrize("label", ["279", "279·psnr", "member_279"])
def test_a_label_names_the_folder_of_a_registered_network(base, label):
    assert networks.network_folder(label) == os.path.join(base, "member_279")
    assert networks.network_folder("170·psnr") == os.path.join(base, "member_170")


@pytest.mark.parametrize(("label", "reason"), [
    ("280", "no origin.json"), ("171", "neither an active STARFULL"), ("290", "neither an active STARFULL"),
    ("172", "no checkpoint")])
def test_a_network_that_cannot_run_is_refused_with_the_reason(base, label, reason):
    with pytest.raises(ValueError, match=reason):
        networks.network_folder(label)


def test_a_milestone_label_names_a_folder_made_for_it(tmp_path, monkeypatch):
    monkeypatch.setattr(milestones, "materialize", lambda member, step: f"{tmp_path}/{member}/{step}")
    assert networks.network_folder("257@200000") == f"{tmp_path}/member_257/200000/member_257"


def test_a_loaded_network_gives_the_output_of_the_old_loader(base):
    """A real small network: the same floats as through :class:`EnsembleModel`."""
    import tensorflow as tf

    folder = os.path.join(base, "member_279")
    tf.keras.utils.set_random_seed(4)
    network = wdsr(scale=2, num_res_blocks=2, nchan_in=4 * len(KNEES), nchan_out=4, input_knees=len(KNEES),
                   learned_output_knee=0.1)
    checkpoint = tf.train.Checkpoint(step=tf.Variable(5), psnr=tf.Variable(1.0), model=network)
    tf.train.CheckpointManager(checkpoint, directory=folder, max_to_keep=1).save(checkpoint_number=7)
    with open(os.path.join(folder, "origin.json"), "w") as handle:
        json.dump({"asinh_knees": KNEES, "num_res_blocks": 2}, handle)
    lr = np.random.default_rng(1).exponential(40.0, (12, 10, 4))
    loaded = networks.load_network("279")
    out = loaded.super_resolve(lr)
    assert out.dtype == np.float32 and out.shape == (24, 20, 4)
    assert loaded.fingerprint == ensemble_registry.member_fingerprint(folder)
    old = EnsembleModel(base, labels=["279"], include_universal=True)
    np.testing.assert_array_equal(out, old.member_arrays(lr.astype(np.float32))[0])


def test_a_network_described_by_polish_json_alone_loads_like_everywhere_else(base):
    """The network classes read the knees from ``polish.json`` if there is no ``origin.json``."""
    folder = os.path.join(base, "member_280")
    with pytest.raises(ValueError, match="no origin.json"):
        networks.network_folder("280")
    with open(os.path.join(folder, "polish.json"), "w") as handle:
        handle.write("{}")
    assert networks.network_folder("280") == folder


def test_the_runner_loads_a_network_once_when_it_is_first_asked_for():
    class Scaled:
        def __init__(self, label):
            self.factor = float(label.split("·")[0])

        def super_resolve(self, lr):
            return lr * self.factor

    loaded: list[str] = []
    runner = prediction.CheckpointRunner(lambda label: loaded.append(label) or Scaled(label))
    lr = np.ones((2, 2, 4), np.float32)
    assert loaded == []
    for label, factor in (("4·psnr", 4.0), ("2·psnr", 2.0), ("4·psnr", 4.0)):
        np.testing.assert_array_equal(runner.predict(lr, label), lr * factor)
    assert loaded == ["4·psnr", "2·psnr"]


def test_a_network_that_did_not_load_is_tried_again(base):
    """The checkpoint of a network can arrive while the console runs."""
    runner = prediction.CheckpointRunner(lambda label: networks.network_folder(label) and _Echo())
    with pytest.raises(ValueError, match="no origin.json"):
        runner.predict(np.ones((2, 2, 4), np.float32), "280·psnr")
    write_member(base, 280)
    assert runner.predict(np.ones((2, 2, 4), np.float32), "280·psnr").shape == (2, 2, 4)


class _Echo:
    def super_resolve(self, lr):
        return lr


def test_the_lists_of_models_and_tiles_need_no_tensorflow():
    modules = [f"euclid_polish_lab.eval.{name}" for name in (
        "stored_models.checkpoints", "stored_models.milestones", "stored_models.model_details",
        "stored_models.model_list", "stored_models.output_store", "stored_models.score_store",
        "stored_models.sr_cache", "stored_models.training_time", "real_tiles.listing")]
    program = ("import importlib, sys\n"
               f"for name in {modules!r}:\n"
               "    importlib.import_module(name)\n"
               "    assert 'tensorflow' not in sys.modules, name\n")
    subprocess.run([sys.executable, "-c", program], check=True, timeout=300)
