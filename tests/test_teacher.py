"""The averaged network that real crops are compared with (training/teacher.py)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.instrument import EUCLID
from euclid_polish.model import Model
from euclid_polish.training import teacher as teacher_module
from euclid_polish.training.checkpoints import RunCheckpoints
from euclid_polish.training.equivariance import dihedral, dihedral_inverse, pre_head_view
from euclid_polish.training.models.output_knee import learned_output_head
from euclid_polish.training.models.wdsr import initialize_weight_norms
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.recipe import TrainingRecipe, check_crop
from euclid_polish.training.settings import TEACHER_PATCH_PX
from euclid_polish.training.steps import GradientStep
from euclid_polish.training.teacher import AVERAGED_STEPS, Teacher
from tests import test_full_loss
from tests.test_full_loss import KNEES, LOSS, fields, penalties, stretch
from tests.test_training_api import pairs

SIDE = 32
CROPS = np.random.default_rng(2).gamma(3.0, 20.0, (3, SIDE, SIDE, 4)).astype(np.float32)


def network() -> tf.keras.Model:
    """A small network whose weight norms are set, as in a run, and not by its first batch."""
    net = test_full_loss.network()
    initialize_weight_norms(net)
    return net


def floats(net: tf.keras.Model) -> list[tf.Variable]:
    return [w for w in net.weights if w.dtype.is_floating]


def teacher(**options) -> Teacher:
    return Teacher(network(), lambda lr: stretch(lr, lr)[0], crop=SIDE, **options)


def with_teacher(judge: Teacher | None) -> Penalties:
    return replace(penalties(), isotropy=None, equivariance_ramp=(0, 0), teacher=judge)


# --------------------------------------------------------------------------- #
# the average of the weights
# --------------------------------------------------------------------------- #

def test_the_teacher_starts_as_the_network_and_then_remembers_many_steps():
    judge, net = teacher(), network()
    before = [w.numpy() for w in floats(judge.network)]
    judge.follow(net, 1)
    for old, new in zip(before, floats(judge.network), strict=True):
        np.testing.assert_allclose(new, old, atol=1e-7)                    # the same network
    for w in floats(net):
        w.assign_add(tf.ones_like(w))
    judge.follow(net, 8)
    for old, new in zip(before, floats(judge.network), strict=True):
        np.testing.assert_allclose(new, old + 0.5, rtol=1e-4, atol=1e-5)
    middle = [w.numpy() for w in floats(judge.network)]
    judge.follow(net, 10 ** 7)
    for old, new, now in zip(before, middle, floats(judge.network), strict=True):
        np.testing.assert_allclose(now, new + (old + 1 - new) / AVERAGED_STEPS, atol=1e-5)


def test_the_first_weights_are_forgotten_before_the_penalty_starts():
    kept = np.prod([1 - max(1 / AVERAGED_STEPS, 9 / (10 + step)) for step in range(1, 2000)])
    assert kept < 1e-9


# --------------------------------------------------------------------------- #
# what the teacher and the network see
# --------------------------------------------------------------------------- #

def test_the_teacher_turns_with_the_sky():
    judge = teacher()
    for code in range(8):
        turned = dihedral_inverse(judge.target(dihedral(tf.constant(CROPS), code)), code)
        np.testing.assert_allclose(turned, judge.target(tf.constant(CROPS)), atol=2e-5)


def test_networks_with_equal_electrons_agree_whatever_their_output_knees():
    judge, net, real = teacher(), network(), tf.constant(CROPS)
    head, own = learned_output_head(net), learned_output_head(judge.network)
    assert head is not None and own is not None
    own.output_knee_logit.assign_add(tf.constant([0.2, -0.2, 0.4, 0.0]))
    ratio = (own.knees() / head.knees()).numpy()
    assert ratio.max() > 1.05 and ratio.min() < 0.97
    at_own, at_net = judge.target(real), judge.target(real, net)
    np.testing.assert_allclose(own.knees() * tf.sinh(at_own), head.knees() * tf.sinh(at_net), rtol=2e-4)
    apart = np.abs(at_net.numpy() - at_own.numpy()).max(axis=(0, 1, 2))
    assert apart[:3].min() > 0.02 and apart[3] < 1e-5


def test_harder_views_add_the_noise_of_a_mosaic(monkeypatch):
    monkeypatch.setattr(teacher_module, "PATCH_PROB", 0.0)
    judge, ones = teacher(), tf.ones((64, SIDE, SIDE, 4)) * 100.0
    added = judge.harder_views(ones, tf.constant(3)).numpy() - 100.0
    assert added.shape == (128, SIDE, SIDE, 4)
    # The size is uniform between 0 and ADDED_NOISE, so its mean square is a third of that squared.
    for k, band in enumerate(EUCLID.bands):
        median = np.std(teacher_module.noise_fields(64, EUCLID.bands, 5)[..., k])
        assert added[..., k].std() == pytest.approx(teacher_module.ADDED_NOISE * median / np.sqrt(3), rel=0.15), band.name
    # NISP is resampled from larger pixels, so its neighbors share noise.
    neighbors = [np.corrcoef(added[:, 1:, :, k].ravel(), added[:, :-1, :, k].ravel())[0, 1] for k in (0, 2)]
    assert neighbors[1] > 0.6 > neighbors[0]


def test_every_draw_differs_and_a_seed_repeats_them():
    first, second, other = teacher(seed=1), teacher(seed=1), teacher(seed=2)
    x, code = tf.constant(CROPS), tf.constant(1)
    a, b = first.harder_views(x, code).numpy(), first.harder_views(x, code).numpy()
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(second.harder_views(x, code), a)
    assert not np.array_equal(other.harder_views(x, code), a)
    assert int(first.drawn) == 2


@pytest.mark.parametrize("code", range(1, 8))
def test_the_second_half_of_the_views_is_the_turned_crop(monkeypatch, code):
    for name in ("PATCH_PROB", "ADDED_NOISE"):
        monkeypatch.setattr(teacher_module, name, 0.0)
    x, turn = tf.constant(CROPS), tf.constant(code)
    np.testing.assert_array_equal(teacher().harder_views(x, turn), tf.concat([x, dihedral(x, turn)], axis=0))


def test_a_patch_is_a_rectangle_in_one_band_and_blank_pixels_stay_blank(monkeypatch):
    monkeypatch.setattr(teacher_module, "PATCH_PROB", 1.0)
    crops = np.full((200, SIDE, SIDE, 4), 1e4, np.float32)
    views = teacher().harder_views(tf.constant(crops), tf.constant(5)).numpy()
    blank = views == 0
    np.testing.assert_array_equal(blank.any(axis=(1, 2)).sum(axis=1), 1)
    assert set(np.flatnonzero(blank.any(axis=(0, 1, 2)))) == {0, 1, 2, 3}
    plane = blank.any(axis=3)
    heights, widths = plane.any(axis=2).sum(axis=1), plane.any(axis=1).sum(axis=1)
    np.testing.assert_array_equal(plane.sum(axis=(1, 2)), heights * widths)
    for sides in (heights, widths):
        assert (sides.min(), sides.max()) == TEACHER_PATCH_PX
    assert plane[:, 0].any() and plane[:, -1].any() and plane[:, :, 0].any() and plane[:, :, -1].any()
    monkeypatch.setattr(teacher_module, "PATCH_PROB", 0.0)
    crops[:, 3, 4, 2] = 0.0
    np.testing.assert_array_equal(teacher().harder_views(tf.constant(crops), tf.constant(1)).numpy()[:200] == 0,
                                  crops == 0)


def test_a_crop_smaller_than_a_patch_is_refused():
    with pytest.raises(ValueError, match="at least 16 LR pixels"):
        Teacher(network(), lambda lr: lr, crop=8)
    terms = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy").replace(
        real_equivariance_target="teacher", isotropy_scales=((16, 2, 8, 1),))
    check_crop(terms.penalties, 32, 2)
    with pytest.raises(ValueError, match="at least 16 LR pixels"):
        check_crop(terms.penalties, 28, 2)


# --------------------------------------------------------------------------- #
# the penalty
# --------------------------------------------------------------------------- #

def test_both_views_are_compared_with_the_teacher_and_not_with_each_other():
    judge, real, code = penalties().equivariance, tf.constant(CROPS), tf.constant(3)
    target = tf.random.stateless_normal((3, 2 * SIDE, 2 * SIDE, 4), (1, 2))
    exact = tf.concat([target, dihedral(target, code)], axis=0)
    assert judge is not None
    assert float(judge.penalty_of(real, exact, code, target)) == pytest.approx(0, abs=1e-12)
    # The two views agree with each other but are off by 2.
    assert float(judge.penalty_of(real, exact + 2.0, code)) == pytest.approx(0, abs=1e-10)
    assert float(judge.penalty_of(real, exact + 2.0, code, target)) == pytest.approx(4.0, rel=1e-5)
    only_second = exact + tf.concat([tf.zeros_like(target), 2 * tf.ones_like(target)], axis=0)
    assert float(judge.penalty_of(real, only_second, code, target)) == pytest.approx(2.0, rel=1e-5)


@pytest.mark.parametrize("jit", [False, True])
def test_a_step_trains_the_network_and_only_follows_with_the_teacher(jit):
    net, judge = network(), teacher()
    step = GradientStep(net, tf.keras.optimizers.SGD(0.1), LOSS, with_teacher(judge), None, jit_compile=False)
    run = tf.function(step.run, jit_compile=jit)
    _, hr = fields(1)
    lr = tf.constant(np.random.default_rng(0).normal(size=(1, 16, 16, 8)), tf.float32)
    before = [w.numpy() for w in floats(judge.network)]
    real, code, same, terms = tf.constant(CROPS), tf.constant(1), teacher(), penalties().equivariance
    assert terms is not None

    def penalty() -> tf.Tensor:
        output = terms.outputs_of(pre_head_view(net), same.harder_views(real, code))
        return terms.penalty_of(real, output, code, same.target(real, net))

    # Compiled as the step is: XLA draws other random numbers.
    expected = float(tf.function(penalty, jit_compile=jit)())
    result = run(lr, hr, real, code, tf.constant(0.3))
    assert expected > 0 and float(result.equivariance) == pytest.approx(expected, rel=1e-5)
    for old, new in zip(before, floats(judge.network), strict=True):
        np.testing.assert_array_equal(new, old)
    assert any(np.abs(w.numpy() - old).max() > 0 for w, old in zip(floats(net), before, strict=True))
    step.teach(tf.constant(1))
    assert any(np.abs(w.numpy() - old).max() > 0 for w, old in zip(floats(judge.network), before, strict=True))


def test_the_penalty_pulls_the_network_to_the_teacher(monkeypatch):
    for name in ("PATCH_PROB", "ADDED_NOISE"):
        monkeypatch.setattr(teacher_module, name, 0.0)
    net, judge = network(), teacher()
    for w in net.trainable_weights:
        w.assign(w * 1.02)
    terms, real, code = with_teacher(judge), tf.constant(CROPS), tf.constant(2)
    view, target, optimizer = pre_head_view(net), judge.target(real), tf.keras.optimizers.Adam(1e-4)

    def cost() -> tf.Tensor:
        assert terms.equivariance is not None
        output = terms.equivariance.outputs_of(view, judge.harder_views(real, code))
        return terms.equivariance.penalty_of(real, output, code, target)

    first = float(cost())
    for _ in range(30):
        with tf.GradientTape() as tape:
            value = cost()
        gradients = tape.gradient(value, view.trainable_variables)
        optimizer.apply_gradients([(g, v) for g, v in zip(gradients, view.trainable_variables, strict=True)
                                   if g is not None])
    assert float(cost()) < 0.8 * first


def test_the_teacher_needs_the_penalty():
    with pytest.raises(ValueError, match="teacher"):
        Penalties(teacher=teacher())


# --------------------------------------------------------------------------- #
# in a run
# --------------------------------------------------------------------------- #

def test_the_checkpoints_hold_the_teacher_and_bring_it_back(tmp_path):
    def run(folder) -> tuple[Teacher, RunCheckpoints]:
        judge = teacher()
        return judge, RunCheckpoints(str(folder), network(), tf.keras.optimizers.Adam(), None, teacher=judge)

    judge, tracks = run(tmp_path)
    for w in floats(judge.network):
        w.assign_add(tf.ones_like(w))
    judge.drawn.assign(7)
    tracks.save_last({})
    saved = [w.numpy() for w in floats(judge.network)]
    again, other = run(tmp_path)
    other.resume("latest")
    for old, new in zip(saved, floats(again.network), strict=True):
        np.testing.assert_array_equal(new, old)
    assert int(again.drawn) == 7


@pytest.mark.parametrize("back", ["resume", "go_back", "go_back_to_best"])
def test_a_checkpoint_without_a_teacher_gives_a_new_one(tmp_path, back):
    """One step that is not finite reaches the teacher as well, and going back must repair both."""
    net = network()
    old = RunCheckpoints(str(tmp_path), net, tf.keras.optimizers.Adam(), None)
    old.save_last({})
    old.best.save()
    judge, now = teacher(), network()
    tracks = RunCheckpoints(str(tmp_path), now, tf.keras.optimizers.Adam(), None, teacher=judge)
    if back != "resume":
        tracks.resume("latest")
    for w in floats(now) + floats(judge.network):
        w.assign(tf.fill(w.shape, np.nan))
    if back == "resume":
        tracks.resume("latest")
    else:
        getattr(tracks, back)()
    for w, mean, saved in zip(floats(now), floats(judge.network), floats(net), strict=True):
        np.testing.assert_array_equal(w, saved)
        np.testing.assert_array_equal(mean, saved)


def test_the_setting_is_off_and_recorded_when_on():
    recipe = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy")
    assert recipe.to_origin()["real_equivariance_target"] == "turned"
    origin = json.loads(json.dumps(recipe.replace(real_equivariance_target="teacher").to_origin()))
    assert TrainingRecipe.from_origin(origin).penalties.real_equivariance_target == "teacher"
    del origin["real_equivariance_target"]
    assert TrainingRecipe.from_origin(origin).penalties.effective("real_equivariance_target") == "turned"
    with pytest.raises(ValueError, match="real_equivariance_target"):
        recipe.replace(real_equivariance_target="student")


def stored(folder: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the weights of the network and of its teacher in a checkpoint, by name."""
    file = tf.train.load_checkpoint(tf.train.latest_checkpoint(str(folder)) or str(folder))
    end = "/.ATTRIBUTES/VARIABLE_VALUE"
    net, mean = ({name.removeprefix(start).removesuffix(end): file.get_tensor(name)
                  for name in file.get_variable_to_shape_map() if name.startswith(start) and name.endswith(end)
                  and "OPTIMIZER_SLOT" not in name} for start in ("model/", "teacher/network/"))
    assert net.keys() == mean.keys() and len(net) > 5
    return net, mean


@pytest.mark.parametrize("fast", [False, True])
def test_a_run_with_a_teacher_resumes_and_loads(tmp_path, fast, capsys):
    """Once plainly, and once as the long runs are: Muon, XLA, bfloat16, ``real_grid`` and several steps per call."""
    tiles = str(tmp_path / "tiles.npy")
    np.save(tiles, np.random.default_rng(4).gamma(0.4, 20.0, (40, 48, 48, 4)).astype(np.float32))
    settings: dict[str, Any] = {
        "real_equivariance": 0.3, "real_equivariance_tiles": tiles, "real_equivariance_batch": 2,
        "real_equivariance_ramp": (0.0, 0.0), "real_equivariance_every": 2, "batch_size": 2,
        "real_equivariance_target": "teacher", "jit_compile": fast, "mixed_precision": fast}
    if fast:
        settings |= {"steps_per_call": 2, "evaluate_every": 2, "optimizer": "muon", "real_grid": 0.01}
    else:
        settings |= {"evaluate_every": 1, "milestones": (3, 4)}
    folder, side = tmp_path / "net", 160 if fast else 64

    def model() -> Model:
        return Model(str(folder), asinh_knees=KNEES, num_res_blocks=1, learn_output_knee=True, seed=3)

    model().train(data=pairs(side=side), steps=4, **settings)
    printed = capsys.readouterr().out
    assert "compared with a teacher" in printed and "equivariance penalty" in printed
    assert ("grid penalty" in printed) == fast
    last = tf.train.load_checkpoint(str(folder / "last"))
    assert int(last.get_tensor("teacher/drawn/.ATTRIBUTES/VARIABLE_VALUE")) == 2
    net, mean = stored(folder / "last")
    assert max(np.abs(net[name] - mean[name]).max() for name in net if net[name].dtype.kind == "f") > 0
    if not fast:
        # The run itself moves the teacher, by the share of its step, to the weights after that step.
        _, before = stored(folder / "milestones" / "step_000000003")
        for name in (name for name in net if net[name].dtype.kind == "f"):
            np.testing.assert_allclose(mean[name], before[name] + 9 / 14 * (net[name] - before[name]),
                                       rtol=1e-5, atol=1e-6, err_msg=name)
    model().train(data=pairs(side=side), steps=6, **settings)
    assert Model.load(str(folder)).upsample_array(CROPS[0]).shape == (2 * SIDE, 2 * SIDE, 4)
