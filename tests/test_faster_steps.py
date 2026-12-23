"""The settings that make a training run cheaper: ``real_equivariance_every`` and ``optimizer``."""

from __future__ import annotations

import json

import numpy as np
import pytest
import tensorflow as tf
from tf_keras.optimizers import Adam

from euclid_polish.training.muon import MUON_RMS, Muon, orthogonalized
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.recipe import TrainingRecipe, recorded_settings
from euclid_polish.training.steps import GRAD_CLIP_NORM, clipped, equivariance_turn

ON = {"real_equivariance_every": 4, "optimizer": "muon"}


# --------------------------------------------------------------------------- #
# the real-sky penalty at every n-th step
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("every", [1, 2, 4, 7])
def test_the_weight_is_n_times_as_large_at_every_nth_step_and_the_same_on_average(every):
    penalties = Penalties(equivariance_weight=0.3, equivariance_ramp=(0, 0), equivariance_every=every)
    weights = np.array([float(penalties.equivariance_weight_at(s)) for s in range(1, 1 + 4 * every)])
    np.testing.assert_allclose(weights[weights > 0], 0.3 * every, rtol=1e-6)
    assert (weights > 0).sum() == 4
    assert weights.mean() == pytest.approx(0.3)


def test_the_ramp_still_starts_from_nothing():
    penalties = Penalties(equivariance_weight=0.3, equivariance_ramp=(100, 200), equivariance_every=4)
    assert all(float(penalties.equivariance_weight_at(s)) == 0.0 for s in range(101))
    assert float(penalties.equivariance_weight_at(152)) == pytest.approx(4 * 0.3 * 0.52)


@pytest.mark.parametrize("every", [1, 2, 4, 7, 14])
def test_every_turn_of_the_sky_comes_equally_often(every):
    used = [int(equivariance_turn(tf.constant(s), every)) for s in range(0, 14 * every, every)]
    assert sorted(used) == sorted(2 * list(range(1, 8)))


def test_the_steps_between_must_be_a_positive_whole_number():
    with pytest.raises(ValueError, match="equivariance_every"):
        Penalties(equivariance_every=0)


# --------------------------------------------------------------------------- #
# Muon
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("shape", [(5, 8, 40), (3, 40, 8), (1, 6, 6)])
def test_the_directions_are_nearly_orthogonal_and_have_one_size(shape):
    matrices = np.random.default_rng(1).normal(0, 1e-6, shape).astype(np.float32)
    out = orthogonalized(tf.constant(matrices)).numpy()
    singular = np.linalg.svd(out, compute_uv=False)
    assert singular.min() > 0.5 and singular.max() < 1.3


SHAPES = ((3, 3, 4, 8), (8,), (1, 1, 8, 4), (3, 3, 4, 8))


def _weights():
    rng = np.random.default_rng(2)
    return [tf.Variable(tf.constant(rng.normal(0, 1, s), tf.float32)) for s in SHAPES]


def _gradients(seed):
    rng = np.random.default_rng(seed)
    return [tf.constant(rng.normal(0, 1e-3, s), tf.float32) for s in SHAPES]


@pytest.mark.parametrize("jit", [False, True])
def test_kernels_move_by_a_fixed_size_and_the_rest_exactly_as_with_adam(jit):
    muon_weights, adam_weights = _weights(), _weights()
    muon, adam = Muon(1e-3), Adam(1e-3)

    @tf.function(jit_compile=jit)
    def step(*gradients):
        muon.apply_gradients(zip(gradients, muon_weights, strict=True))

    before = [w.numpy() for w in muon_weights]
    muon.build(muon_weights)
    for seed in range(3):
        step(*_gradients(seed))
        adam.apply_gradients(zip(_gradients(seed), adam_weights, strict=True))
        moved = muon_weights[0].numpy() - before[0]
        assert np.sqrt(np.mean(moved ** 2)) == pytest.approx(1e-3 * MUON_RMS, rel=0.35)
        before = [w.numpy() for w in muon_weights]
    np.testing.assert_allclose(muon_weights[1], adam_weights[1], rtol=0, atol=1e-7)
    assert int(muon.iterations) == 3


def test_the_size_of_the_gradient_does_not_matter_for_a_kernel():
    small, large = _weights(), _weights()
    first, second = Muon(1e-3), Muon(1e-3)
    first.apply_gradients(zip(_gradients(0), small, strict=True))
    second.apply_gradients(zip([1000 * g for g in _gradients(0)], large, strict=True))
    np.testing.assert_allclose(small[2], large[2], rtol=0, atol=1e-6)


def test_a_checkpoint_brings_the_momentum_back(tmp_path):
    weights, muon = _weights(), Muon(1e-3)
    for seed in range(2):
        muon.apply_gradients(zip(_gradients(seed), weights, strict=True))
    path = tf.train.Checkpoint(optimizer=muon, w=weights).write(str(tmp_path / "c"))
    again, other = _weights(), Muon(1e-3)
    other.build(again)
    tf.train.Checkpoint(optimizer=other, w=again).restore(path).expect_partial()
    for pair in ((muon, weights), (other, again)):
        pair[0].apply_gradients(zip(_gradients(7), pair[1], strict=True))
    for a, b in zip(weights, again, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_large_array_shrinks_the_others_only_with_adam():
    kernel, bias = tf.constant([[0.3, -0.4]]), tf.constant([300.0, 400.0])
    alone, norm = clipped([kernel, None, bias], each=True)
    np.testing.assert_array_equal(alone[0], kernel)
    assert alone[1] is None
    np.testing.assert_allclose(np.asarray(alone[2]), [3.0, 4.0], rtol=1e-6)
    together, same_norm = clipped([kernel, bias], each=False)
    assert float(tf.linalg.global_norm(together)) == pytest.approx(GRAD_CLIP_NORM)
    assert float(tf.norm(together[0])) < 0.01
    assert float(norm) == pytest.approx(float(same_norm)) == pytest.approx(500.0, rel=1e-5)


# --------------------------------------------------------------------------- #
# the settings
# --------------------------------------------------------------------------- #

def test_the_recipe_leaves_them_off_and_records_them_when_on():
    recipe = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy")
    off = recipe.to_origin()
    assert off["real_equivariance_every"] == 1 and "optimizer" not in off
    origin = json.loads(json.dumps(recipe.replace(**ON).to_origin()))
    assert {name: origin[name] for name in ON} == ON
    assert {name: recorded_settings(origin)[name] for name in ON} == ON
    assert TrainingRecipe.from_origin(origin).schedule.optimizer == "muon"
    assert TrainingRecipe.from_origin(recipe.to_origin()).schedule.optimizer is None


@pytest.mark.parametrize("wrong", [{"optimizer": "adamw"}, {"real_equivariance_every": 0}])
def test_other_values_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy").replace(**wrong)
