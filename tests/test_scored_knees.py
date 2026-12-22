"""The setting ``scored_knees``: the network reads every input knee, and of those below the noise floor of a
band the loss scores one."""
from __future__ import annotations

import json

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish import model as model_module
from euclid_polish.model import Model, loss_floor_e
from euclid_polish.training.augmentation import asinh_stretch_multi_knee
from euclid_polish.training.losses import (
    channel_balanced_loss,
    knee_floored_loss,
    reconstruction_loss,
    scored_knees,
)
from euclid_polish.training.recipe import TrainingRecipe, recorded_settings
from scripts.train_ensemble import build_specs, parse_args
from tests.test_training_api import pairs

KNEES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
ONE = "one_below_floor"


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


def _errors_per_knee(size: int = 128) -> np.ndarray:
    output, truth = (tf.cast(x, tf.float64) for x in _images(size=size))
    errors = knee_floored_loss(lambda pred, target: pred - target, KNEES, loss_floor_e(1.0), 4)(
        output, asinh_stretch_multi_knee(truth, KNEES)).numpy()
    return errors.reshape(*errors.shape[:-1], len(KNEES), 4)


def test_each_band_scores_exactly_one_knee_below_its_floor():
    floors = loss_floor_e(1.0)
    per_band = scored_knees(KNEES, floors)
    assert per_band[0] == KNEES[3:]                                       # VIS, floor 5.1 e-/HR px: 1 e- and up
    assert per_band[1:] == (KNEES[2:],) * 3                               # NISP, floor about 0.5: 0.1 e- and up
    for knees, floor in zip(per_band, floors, strict=True):
        assert sum(knee < floor for knee in knees) == 1
        assert set(KNEES) - set(knees) == {knee for knee in KNEES if knee < floor and knee != min(knees)}
    assert scored_knees((10.0, 100.0), floors) == ((10.0, 100.0),) * 4    # nothing below the floor: all


def test_the_knees_left_out_have_the_error_image_of_the_one_that_is_scored():
    errors = _errors_per_knee()
    for band, scored in enumerate(scored_knees(KNEES, loss_floor_e(1.0))):
        kept = KNEES.index(scored[0])
        for knee in range(kept):
            assert np.corrcoef(errors[..., knee, band].ravel(), errors[..., kept, band].ravel())[0, 1] > 0.9999
    # The knee of 1 e- is a copy in VIS and another image in NISP, whose floor lies below it.
    vis, nisp = (1 - np.corrcoef(errors[..., 0, b].ravel(), errors[..., 3, b].ravel())[0, 1] for b in (0, 1))
    assert nisp > 100 * vis


def test_unset_is_the_loss_of_all_knees_bit_for_bit():
    output, truth = _images()
    target = asinh_stretch_multi_knee(truth, KNEES)
    everywhere = knee_floored_loss(channel_balanced_loss, KNEES, loss_floor_e(1.0), 4)
    variable = tf.Variable(output)
    values = []
    for loss in (everywhere, _loss(), _loss(scored=None)):
        with tf.GradientTape() as tape:
            value = loss(variable, target)
        values.append((value.numpy(), tf.convert_to_tensor(tape.gradient(value, variable)).numpy()))
    for value, gradient in values[1:]:
        assert value == values[0][0]
        np.testing.assert_array_equal(gradient, values[0][1])


def test_the_loss_is_the_geometric_mean_over_the_scored_channels():
    output, truth = _images()
    rms = np.sqrt((_errors_per_knee(size=64) ** 2).mean(axis=(0, 1, 2)))              # knee, band
    chosen = [rms[j, b] for b, knees in enumerate(scored_knees(KNEES, loss_floor_e(1.0)))
              for j, knee in enumerate(KNEES) if knee in knees]
    assert len(chosen) == 5 + 3 * 6
    found = _loss(scored=ONE)(output, asinh_stretch_multi_knee(truth, KNEES))
    assert float(found) == pytest.approx(float(np.exp(np.mean(np.log(chosen)))), rel=1e-4)


def test_a_faint_pixel_pulls_less_than_with_all_knees_and_never_in_another_direction():
    output, truth = _images()
    target = asinh_stretch_multi_knee(truth, KNEES)
    gradients = []
    for loss in (_loss(), _loss(scored=ONE)):
        variable = tf.Variable(output)
        with tf.GradientTape() as tape:
            value = loss(variable, target)
        gradients.append(tf.convert_to_tensor(tape.gradient(value, variable)).numpy())
    everywhere, once = gradients
    faint = (truth.numpy() == 0) & (everywhere != 0)
    for band in range(4):
        ratio = once[..., band][faint[..., band]] / everywhere[..., band][faint[..., band]]
        assert 0.1 < np.median(ratio) < 0.7 and ratio.min() > 0


def test_the_setting_needs_a_noise_floor_and_a_known_word():
    with pytest.raises(ValueError, match="scored_knees"):
        reconstruction_loss("l2", n_bands=4, knees=KNEES, scored=ONE)
    with pytest.raises(ValueError):
        reconstruction_loss("l1", n_bands=4, scored=ONE)
    euclid = TrainingRecipe.euclid_polish()
    with pytest.raises(ValueError, match="loss_floor"):
        euclid.replace(scored_knees=ONE, loss_floor=None)
    with pytest.raises(ValueError, match="scored_knees"):
        euclid.replace(scored_knees=(0.1, 1.0))
    with pytest.raises(ValueError, match="scored_knees"):
        TrainingRecipe.polish().replace(scored_knees=ONE)


def test_the_setting_is_recorded_only_when_set_and_read_back():
    recipe = TrainingRecipe.euclid_polish()
    assert "scored_knees" not in recipe.to_origin()
    origin = json.loads(json.dumps(recipe.replace(scored_knees=ONE).to_origin()))
    assert origin["scored_knees"] == ONE
    assert recorded_settings(origin)["scored_knees"] == ONE
    assert TrainingRecipe.from_origin(origin).loss.scored_knees == ONE
    assert TrainingRecipe.from_origin(recipe.to_origin()).loss.scored_knees is None


def test_the_member_spec_and_the_flag_reach_the_job(tmp_path):
    member = {"asinh_knees": list(KNEES), "learn_output_knee": True, "loss": "l2", "loss_floor": 1.0}
    args = ["--count", "2", "--steps", "10", "--member-spec",
            json.dumps([member, {**member, "scored_knees": ONE}])]
    control, test = build_specs(parse_args(args), str(tmp_path / "a"))
    assert control.scored_knees is None and test.scored_knees == ONE
    assert f"scored_knees={ONE}" in test.describe() and "scored_knees" not in control.describe()
    flags = ["--count", "1", "--steps", "10", "--asinh-knees", ",".join(map(str, KNEES)), "--learn-output-knee",
             "--loss", "l2", "--loss-floor", "1", "--scored-knees", ONE]
    spec, = build_specs(parse_args(flags), str(tmp_path / "b"))
    assert spec.scored_knees == ONE
    with pytest.raises(SystemExit):
        build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec",
                                json.dumps([{**member, "scored_knees": [3, 30]}])]), str(tmp_path / "c"))


def test_model_train_gives_the_loss_its_knees_and_records_them(tmp_path, monkeypatch, capsys):
    seen = []
    build = model_module.reconstruction_loss

    def spy(*args, **kwargs):
        seen.append(kwargs["scored"])
        return build(*args, **kwargs)

    monkeypatch.setattr(model_module, "reconstruction_loss", spy)
    network = {"asinh_knees": (0.1, 1.0, 100.0), "learn_output_knee": True, "output_knee": 1.0}
    model = Model(str(tmp_path / "run"), num_res_blocks=1, seed=1, **network)
    model.train(data=pairs(), steps=2, batch_size=2, evaluate_every=1, loss_norm="l2", loss_floor=1.0,
                scored_knees=ONE)
    assert seen == [ONE]
    assert json.loads((tmp_path / "run" / "origin.json").read_text())["scored_knees"] == ONE
    printed = capsys.readouterr().out.splitlines()
    assert any("VIS 1, 100" in line and "0.1, 1, 100" in line for line in printed if "scores the knees" in line)
    scores = [line for line in printed if "per-knee PSNR" in line]
    assert scores and all(f" {knee} e⁻" in scores[-1] for knee in ("0.1", "1", "100"))   # all knees scored
