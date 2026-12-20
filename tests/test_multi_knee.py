"""EuclidPOLISH networks: the knees of input and target, the channels of a checkpoint, validation per knee,
the balanced loss, the CLI spec and the ``origin.json`` record."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish import ensemble as ens_mod
from euclid_polish.config import Config
from euclid_polish.ensemble import MemberTrainSpec, train_members
from euclid_polish.model import Model
from euclid_polish.training.augmentation import (
    asinh_stretch_hr,
    asinh_stretch_lr,
    asinh_stretch_multi_knee,
    stretch_pair,
)
from euclid_polish.training.inference import (
    infer_checkpoint_asinh_knees,
    infer_checkpoint_nchan_in,
    infer_checkpoint_nchan_out,
    load_model_from_checkpoint,
)
from euclid_polish.training.losses import channel_balanced_loss, l2_loss
from euclid_polish.training.models.common import evaluate
from euclid_polish.training.models.wdsr import wdsr
from scripts.train_ensemble import build_specs, parse_args
from tests._stand_ins import UntrainedModel

KNEES = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def test_multi_knee_stretch_is_knee_major():
    x = np.random.default_rng(0).normal(0.0, 300.0, (2, 5, 5, 4)).astype(np.float32)
    y = asinh_stretch_multi_knee(tf.constant(x), KNEES)
    assert y.shape == (2, 5, 5, 24)
    for k, q in enumerate(KNEES):
        np.testing.assert_allclose(y[..., 4 * k:4 * k + 4], np.arcsinh(x / q),
                                   rtol=1e-5, atol=1e-5)


def test_stretch_pair_keeps_the_single_knee_path():
    rng = np.random.default_rng(1)
    lr = tf.constant(rng.uniform(0, 500, (3, 3, 4)).astype(np.float32))
    hr = tf.constant(rng.uniform(0, 500, (6, 6, 4)).astype(np.float32))
    a, b = stretch_pair(lr, hr, knee=10.0)
    np.testing.assert_array_equal(a, asinh_stretch_lr(lr, knee=10.0))
    np.testing.assert_array_equal(b, asinh_stretch_hr(hr, knee=10.0))
    a, b = stretch_pair(lr, hr, knees=(1.0, 100.0))
    assert a.shape[-1] == 8 and b.shape[-1] == 8


def test_checkpoint_knees_come_from_origin_json(tmp_path):
    d = tmp_path / "member_195"
    (d / "loss_best").mkdir(parents=True)
    (d / "origin.json").write_text(json.dumps({"asinh_knee": None, "asinh_knees": list(KNEES)}))
    assert infer_checkpoint_asinh_knees(str(d)) == KNEES
    assert infer_checkpoint_asinh_knees(str(d / "loss_best")) == KNEES
    single = tmp_path / "member_170"
    single.mkdir()
    (single / "origin.json").write_text('{"asinh_knee": 10}')
    assert infer_checkpoint_asinh_knees(str(single)) is None


def test_validation_scores_each_knee_against_its_own_peak():
    offsets = [0.05 * (k + 1) for k in range(len(KNEES))]
    hr = tf.concat([tf.fill((1, 4, 4, 4), d) for d in offsets], axis=-1)
    metrics = evaluate(lambda _lr: tf.zeros((1, 4, 4, 4)), [(tf.zeros((1, 2, 2, 24)), hr)], knees=KNEES)
    expected = [10.0 * math.log10(math.asinh(Config.PSNR_PEAK_E / q) ** 2 / d ** 2)
                for q, d in zip(KNEES, offsets, strict=True)]
    np.testing.assert_allclose(metrics["psnr_knee"].numpy(), expected, rtol=1e-5)
    assert float(metrics["psnr_stretched"]) == pytest.approx(np.mean(expected), rel=1e-5)
    np.testing.assert_allclose(metrics["psnr_band_stretched"].numpy(),
                               [np.mean(expected)] * 4, rtol=1e-5)
    assert np.isfinite(float(metrics["psnr_raw"]))


def test_validation_averages_channel_psnrs_rather_than_pooling_bands():
    # One knee, VIS off by 0.1 and the NISP bands by 0.001: a pooled MSE would
    # be set by VIS alone; the metric averages the four bands' PSNRs.
    hr = tf.zeros((1, 4, 4, 4))
    sr = tf.concat([tf.fill((1, 4, 4, 1), 0.1), tf.fill((1, 4, 4, 3), 0.001)], axis=-1)
    electrons = 100.0 * tf.sinh(sr)
    metrics = evaluate(lambda _lr: electrons, [(tf.zeros((1, 2, 2, 4)), hr)], knees=(100.0,))
    peak = math.asinh(Config.PSNR_PEAK_E / 100.0)
    per_band = [10.0 * math.log10(peak ** 2 / d ** 2) for d in (0.1, 0.001, 0.001, 0.001)]
    assert float(metrics["psnr_stretched"]) == pytest.approx(np.mean(per_band), rel=1e-5)
    np.testing.assert_allclose(metrics["psnr_band_stretched"].numpy(), per_band, rtol=1e-4)


def test_balanced_loss_is_the_geometric_mean_of_the_channel_losses():
    # 24 channels (4 bands x 6 knees) with residuals spanning six decades.
    residuals = [10.0 ** -(i / 4.0) for i in range(24)]
    a = tf.zeros((1, 3, 3, 24))
    b = tf.concat([tf.fill((1, 3, 3, 1), r) for r in residuals], axis=-1)
    geometric = 10.0 ** -np.mean([i / 4.0 for i in range(24)])
    assert float(channel_balanced_loss(a, b)) == pytest.approx(geometric, rel=1e-4)
    # The plain loss is set almost entirely by the largest residuals.
    assert float(l2_loss(a, b)) == pytest.approx(
        math.sqrt(sum(r * r for r in residuals) / 24), rel=1e-4)
    # Balanced: scaling any one channel's error by 10 moves the loss equally.
    for i in (0, 23):
        scaled = [r * (10.0 if j == i else 1.0) for j, r in enumerate(residuals)]
        bi = tf.concat([tf.fill((1, 3, 3, 1), r) for r in scaled], axis=-1)
        assert float(channel_balanced_loss(a, bi)) == pytest.approx(geometric * 10.0 ** (1 / 24), rel=1e-4)


@pytest.mark.parametrize("member", [
    {"asinh_knee": 10, "asinh_knees": [1, 10], "learn_output_knee": True},
    {"asinh_knees": [10], "learn_output_knee": True},
    {"asinh_knees": [1, -1], "learn_output_knee": True},
    {"asinh_knees": [1, 10], "learn_output_knee": True, "knee_loss": "median"},
])
def test_member_spec_rejects_bad_multi_knee_settings(member, tmp_path):
    args = parse_args(["--count", "1", "--steps", "10", "--loss", "l2",
                       "--member-spec", json.dumps([member])])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))


def test_a_network_reads_every_knee_and_writes_one_image(tmp_path):
    m = Model(str(tmp_path / "m"), scale=2, num_res_blocks=1, asinh_knees=KNEES, learn_output_knee=True)
    assert m._tf_model.inputs[0].shape[-1] == 24
    assert m._tf_model.outputs[0].shape[-1] == 4
    with pytest.raises(ValueError, match="asinh_knee"):
        Model(str(tmp_path / "x"), num_res_blocks=1, asinh_knee=10.0, asinh_knees=KNEES, learn_output_knee=True)


def test_a_checkpoint_restores_its_per_band_skip_over_every_knee(tmp_path):
    model = wdsr(scale=2, num_res_blocks=1, nchan_in=24, nchan_out=4, input_knees=6, learned_output_knee=0.1)
    d = str(tmp_path / "ckpt")
    tf.train.Checkpoint(model=model).save(d + "/ckpt")
    assert infer_checkpoint_nchan_in(d) == 24
    assert infer_checkpoint_nchan_out(d, scale=2, nchan_in=24) == 4
    loaded = load_model_from_checkpoint(d, scale=2, num_res_blocks=1)
    x = tf.constant(np.random.default_rng(4).normal(size=(1, 6, 6, 24)).astype(np.float32))
    np.testing.assert_allclose(loaded(x).numpy(), model(x).numpy(), rtol=1e-5, atol=1e-5)
    # The skip of a band sees that band at every knee, so the channels must divide by the knees.
    with pytest.raises(ValueError):
        wdsr(scale=2, num_res_blocks=1, nchan_in=24, nchan_out=4, per_band_skip=True)


def test_member_spec_makes_a_euclid_polish_network(tmp_path):
    member = {"loss": "l2", "asinh_knees": list(KNEES), "learn_output_knee": True}
    args = parse_args(["--count", "2", "--steps", "10", "--member-spec", json.dumps([member, {}])])
    first, second = build_specs(args, str(tmp_path / "ens"))
    assert first.asinh_knees == KNEES and first.asinh_knee is None and first.learn_output_knee
    assert second.asinh_knees is None and not second.learn_output_knee
    run_wide = parse_args(["--count", "1", "--steps", "10", "--loss", "l2",
                           "--asinh-knees", "0.1,1,10", "--learn-output-knee"])
    assert build_specs(run_wide, str(tmp_path / "ens2"))[0].asinh_knees == (0.1, 1.0, 10.0)


def test_train_members_records_the_knees_in_origin_json(tmp_path, monkeypatch):
    monkeypatch.setattr(ens_mod, "Model", UntrainedModel)
    spec = MemberTrainSpec(name="member_195", seed=1, target_steps=10, run_steps=10,
                           loss="l2", asinh_knees=KNEES, learn_output_knee=True)
    train_members(str(tmp_path), "lr.tfrecord", "hr.tfrecord", [spec])
    origin = json.loads((tmp_path / "member_195" / "origin.json").read_text())
    assert origin["asinh_knees"] == list(KNEES) and origin["asinh_knee"] is None
    assert origin["knee_loss"] == "balanced"
    assert infer_checkpoint_asinh_knees(str(tmp_path / "member_195")) == KNEES
