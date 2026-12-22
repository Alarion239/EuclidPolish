"""The setting ``scored_knees``: the network reads every input knee, the loss scores the named ones."""
from __future__ import annotations

import json

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish import model as model_module
from euclid_polish.model import Model, loss_floor_e
from euclid_polish.training.augmentation import asinh_stretch_multi_knee
from euclid_polish.training.losses import knee_floored_loss, reconstruction_loss
from euclid_polish.training.recipe import TrainingRecipe, recorded_settings
from scripts.train_ensemble import build_specs, parse_args
from tests.test_training_api import pairs

KNEES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
ONCE = KNEES[2:]


def _images(seed: int = 0, size: int = 64) -> tuple[tf.Tensor, tf.Tensor]:
    """A sky with faint stars in electrons, and an output that misses it by a twentieth of the noise floor,
    which is about the error of a trained network."""
    rng = np.random.default_rng(seed)
    floor = np.array(loss_floor_e(1.0))
    truth = np.zeros((1, size, size, 4))
    at = rng.integers(0, size, (60, 2))
    truth[0, at[:, 0], at[:, 1]] = rng.lognormal(3.0, 2.0, (60, 1))
    output = np.maximum(truth + 0.05 * floor * rng.standard_normal(truth.shape), 0.0)
    return tf.constant(output, tf.float32), tf.constant(truth, tf.float32)


def _loss(**kwargs):
    return reconstruction_loss("l2", n_bands=4, knees=KNEES, floor_e=loss_floor_e(1.0), **kwargs)


def test_with_the_noise_floor_the_three_lowest_knees_have_one_error_image():
    output, truth = (tf.cast(x, tf.float64) for x in _images(size=128))
    errors = knee_floored_loss(lambda pred, target: pred - target, KNEES, loss_floor_e(1.0), 4)(
        output, asinh_stretch_multi_knee(truth, KNEES)).numpy()
    per_knee = errors.reshape(*errors.shape[:-1], len(KNEES), 4)

    def correlation(knee: int, band: int) -> float:
        a, b = per_knee[..., 0, band].ravel(), per_knee[..., knee, band].ravel()
        return float(np.corrcoef(a, b)[0, 1])

    assert correlation(1, 0) > 0.99999999 and correlation(2, 0) > 0.99999999     # VIS
    for band in (1, 2, 3):                       # NISP has a floor ten times lower, near the knee of 0.1 e-
        assert correlation(1, band) > 0.99999999 and correlation(2, band) > 0.9999
    assert 1 - correlation(6, 0) > 1e5 * (1 - correlation(2, 0))     # 1000 e-, above the floor: another image


def test_unset_and_all_knees_named_are_the_loss_of_today_bit_for_bit():
    output, truth = _images()
    target = asinh_stretch_multi_knee(truth, KNEES)
    variable = tf.Variable(output)
    values = []
    for loss in (_loss(), _loss(scored_knees=None), _loss(scored_knees=KNEES[::-1])):
        with tf.GradientTape() as tape:
            value = loss(variable, target)
        values.append((value.numpy(), tf.convert_to_tensor(tape.gradient(value, variable)).numpy()))
    for value, gradient in values[1:]:
        assert value == values[0][0]
        np.testing.assert_array_equal(gradient, values[0][1])


@pytest.mark.parametrize("floor_e", [None, loss_floor_e(1.0)])
def test_the_loss_is_the_balanced_loss_of_the_named_knees_only(floor_e):
    output, truth = _images()
    build = lambda knees, **kw: reconstruction_loss("l2", n_bands=4, knees=knees, floor_e=floor_e, **kw)  # noqa: E731
    chosen = build(KNEES, scored_knees=ONCE)(output, asinh_stretch_multi_knee(truth, KNEES))
    alone = build(ONCE)(output, asinh_stretch_multi_knee(truth, ONCE))
    assert float(chosen) == float(alone)
    assert float(chosen) != float(build(KNEES)(output, asinh_stretch_multi_knee(truth, KNEES)))


def test_a_knee_that_is_not_an_input_knee_is_refused():
    with pytest.raises(ValueError, match="not among the input knees"):
        _loss(scored_knees=(0.1, 3.0))
    with pytest.raises(ValueError, match="not among the input knees"):
        TrainingRecipe.euclid_polish().replace(scored_knees=(0.1, 3.0))
    with pytest.raises(ValueError, match="scored_knees"):
        TrainingRecipe.polish().replace(scored_knees=(0.1, 1.0))
    with pytest.raises(ValueError):
        reconstruction_loss("l1", n_bands=4, scored_knees=(0.1, 1.0))


def test_the_setting_is_recorded_only_when_set_and_read_back():
    recipe = TrainingRecipe.euclid_polish()
    assert "scored_knees" not in recipe.to_origin()
    chosen = recipe.replace(scored_knees=ONCE)
    origin = json.loads(json.dumps(chosen.to_origin()))
    assert origin["scored_knees"] == list(ONCE)
    assert recorded_settings(origin)["scored_knees"] == ONCE
    assert TrainingRecipe.from_origin(origin).loss.scored_knees == ONCE
    assert TrainingRecipe.from_origin(recipe.to_origin()).loss.scored_knees is None


def test_the_member_spec_and_the_flag_reach_the_job(tmp_path):
    member = {"asinh_knees": list(KNEES), "learn_output_knee": True, "loss": "l2", "loss_floor": 1.0}
    args = ["--count", "2", "--steps", "10", "--member-spec",
            json.dumps([member, {**member, "scored_knees": list(ONCE)}])]
    control, test = build_specs(parse_args(args), str(tmp_path / "a"))
    assert control.scored_knees is None and test.scored_knees == ONCE
    assert "scored_knees=0.1" in test.describe() and "scored_knees" not in control.describe()
    flags = ["--count", "1", "--steps", "10", "--asinh-knees", ",".join(map(str, KNEES)), "--learn-output-knee",
             "--loss", "l2", "--scored-knees", "0.1,1,10"]
    spec, = build_specs(parse_args(flags), str(tmp_path / "b"))
    assert spec.scored_knees == (0.1, 1.0, 10.0)
    with pytest.raises(SystemExit):
        build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec",
                                json.dumps([{**member, "scored_knees": [3, 30]}])]), str(tmp_path / "c"))


def test_model_train_gives_the_loss_its_knees_and_records_them(tmp_path, monkeypatch, capsys):
    seen = []
    build = model_module.reconstruction_loss

    def spy(*args, **kwargs):
        seen.append(kwargs["scored_knees"])
        return build(*args, **kwargs)

    monkeypatch.setattr(model_module, "reconstruction_loss", spy)
    network = {"asinh_knees": (0.1, 1.0, 100.0), "learn_output_knee": True, "output_knee": 1.0}
    model = Model(str(tmp_path / "run"), num_res_blocks=1, seed=1, **network)
    model.train(data=pairs(), steps=2, batch_size=2, evaluate_every=1, loss_norm="l2", loss_floor=1.0,
                scored_knees=(1.0, 100.0))
    assert seen == [(1.0, 100.0)]
    assert json.loads((tmp_path / "run" / "origin.json").read_text())["scored_knees"] == [1.0, 100.0]
    scores = [line for line in capsys.readouterr().out.splitlines() if "per-knee PSNR" in line]
    assert scores and all(f" {knee} e⁻" in scores[-1] for knee in ("0.1", "1", "100"))   # all knees scored
