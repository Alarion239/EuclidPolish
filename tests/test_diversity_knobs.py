"""What may differ between the networks of one run: loss, seed, depth and ICNR, with their CLI entries, and the
dihedral augmentation."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.tfio import tfrecord_path, write_images
from euclid_polish.model import Model
from euclid_polish.training.augmentation import random_dihedral
from euclid_polish.training.losses import l1_loss, l2_loss
from euclid_polish.training.models.common import ICNR
from scripts.train_ensemble import build_specs, parse_args


# --------------------------------------------------------------------------- #
# Losses                                                                       #
# --------------------------------------------------------------------------- #
def test_l1_is_mae():
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[1.5, 1.0], [3.0, 6.0]])
    assert float(l1_loss(a, b)) == pytest.approx(
        float(tf.reduce_mean(tf.abs(a - b))))


def test_l2_is_rmse():
    rng = np.random.default_rng(0)
    a = tf.constant(rng.normal(size=(8, 8)).astype(np.float32))
    b = tf.zeros_like(a)
    assert float(l2_loss(a, b)) == pytest.approx(
        float(np.sqrt(np.mean(a.numpy() ** 2))), rel=1e-5)


def test_l1_and_l2_share_the_units_of_the_residual():
    """Without the root, l2 would need another learning rate and another spike guard."""
    a = tf.constant(np.random.default_rng(1).normal(size=(32, 32)).astype(np.float32))
    b = tf.zeros_like(a)
    l1, l2 = float(l1_loss(a, b)), float(l2_loss(a, b))
    assert 0.5 * l2 < l1 <= l2 <= float(np.abs(a.numpy()).max())


# --------------------------------------------------------------------------- #
# ICNR sub-pixel init (checkerboard-free upsampler)                            #
# --------------------------------------------------------------------------- #
def test_icnr_upsampler_is_nearest_neighbor_at_init():
    """The whole point: a conv ICNR-initialised then pixel-shuffled must emit
    CONSTANT scale×scale output blocks at init (an exact nearest-neighbour
    resize) — i.e. zero checkerboard. This also pins the tile-vs-repeat channel
    layout: get it wrong and the sub-pixels of a block differ."""
    from tf_keras.initializers import GlorotUniform
    from tf_keras.layers import Conv2D

    scale, c_out = 2, 3
    conv = Conv2D(c_out * scale ** 2, 3, padding="same",
                  kernel_initializer=ICNR(scale, GlorotUniform(seed=0)))
    x = tf.random.stateless_normal([1, 6, 6, 4], seed=[1, 2])
    y = tf.nn.depth_to_space(conv(x), scale)               # [1, 12, 12, c_out]
    # variance WITHIN each 2×2 output block (across the sub-pixel offsets):
    blocks = tf.reshape(y, [1, 6, scale, 6, scale, c_out])
    within = tf.math.reduce_variance(blocks, axis=[2, 4])
    assert float(tf.reduce_max(within)) < 1e-10


def test_icnr_rejects_indivisible_channels():
    with pytest.raises(ValueError, match="not divisible"):
        ICNR(2)([3, 3, 4, 5])                              # 5 not divisible by 4


def test_icnr_survives_weightnorm():
    """Production wraps the sub-pixel conv in tfp WeightNorm (data_init=False).
    WeightNorm reparametrises W = g·v/‖v‖ with v = kernel, g = ‖kernel‖, so the
    EFFECTIVE weights at init still equal the ICNR kernel — the nearest-neighbour
    (checkerboard-free) property must hold through the wrapper too."""
    from euclid_polish.training.models.common import ICNR
    from euclid_polish.training.models.wdsr import conv2d_weightnorm

    scale, c_out = 2, 2
    conv = conv2d_weightnorm(c_out * scale ** 2, 3, padding="same",
                             kernel_initializer=ICNR(scale))
    x = tf.random.stateless_normal([1, 5, 5, 3], seed=[3, 4])
    y = tf.nn.depth_to_space(conv(x), scale)
    blocks = tf.reshape(y, [1, 5, scale, 5, scale, c_out])
    within = tf.math.reduce_variance(blocks, axis=[2, 4])
    assert float(tf.reduce_max(within)) < 1e-8


def test_wdsr_icnr_builds_and_upsamples():
    """The flag threads through the real network: builds, and the output is
    the scale-upsampled shape (4-band config)."""
    from euclid_polish.training.models.wdsr import wdsr
    model = wdsr(scale=2, num_res_blocks=1, nchan_in=4, nchan_out=4, icnr=True)
    y = model(tf.zeros([1, 8, 8, 4]))
    assert y.shape.as_list() == [1, 16, 16, 4]


def test_build_specs_icnr_flag_and_default(tmp_path):
    on = parse_args(["--count", "2", "--steps", "10", "--icnr"])
    assert all(s.icnr for s in build_specs(on, str(tmp_path / "a")))
    off = parse_args(["--count", "1", "--steps", "10"])
    assert build_specs(off, str(tmp_path / "b"))[0].icnr is False


def test_member_spec_icnr_override(tmp_path):
    args = parse_args(["--count", "2", "--steps", "10",
                       "--member-spec", '[{"icnr": true}, {}]'])
    specs = build_specs(args, str(tmp_path / "ens"))
    assert specs[0].icnr is True and specs[1].icnr is False


# --------------------------------------------------------------------------- #
# Plateau LR guard is L1-only (degenerate-basin escape)                        #
# --------------------------------------------------------------------------- #


def _write_train_val_records(tmp_path, n=4):
    """Minimal 4-band train+validate record pairs so ``Model.train`` can build
    both pipelines (it derives the validate path from the train path)."""
    size = Config.DEFAULT_HR_CROP_SIZE
    d = str(tmp_path)
    for split in ("train", "validate"):
        lrs, hrs = [], []
        for i in range(n):
            lrs.append(Image(
                data=np.full((size // 2, size // 2, 4), float(i), np.float32),
                pixel_scale_arcsec=0.10, band_names=Config.LR_INPUT_BAND_NAMES,
                is_clean=False, index=i))
            hrs.append(Image(
                data=np.full((size, size, 4), float(i), np.float32),
                pixel_scale_arcsec=0.05, band_names=Config.HR_TARGET_BAND_NAMES,
                is_clean=True, index=i))
        write_images(lrs, f"dirty_{split}", records_dir=d)
        write_images(hrs, f"clean_{split}", records_dir=d)
    return tfrecord_path(d, "dirty_train"), tfrecord_path(d, "clean_train")


class _CaptureTrainer:
    """Stand-in Trainer that records the kwargs it was built with; its train()
    is a no-op (writes no checkpoint, so Model.train's reload tail is skipped)."""
    last: dict = {}

    def __init__(self, *args, **kwargs):
        _CaptureTrainer.last = kwargs

    def train(self, *args, **kwargs):
        pass


@pytest.mark.parametrize("loss,guard_on",
                         [("l1", True), ("l2", False)])
def test_train_gates_plateau_guard_by_loss(tmp_path, monkeypatch, loss, guard_on):
    """model.train forces the plateau guard off for the large-residual losses
    even when plateau_lr_enabled=True — it is meaningful only for L1."""
    import euclid_polish.model as model_mod
    monkeypatch.setattr(model_mod, "Trainer", _CaptureTrainer)
    lr, hr = _write_train_val_records(tmp_path)
    m = Model(str(tmp_path / "ckpt"), scale=2, num_res_blocks=1)
    m.train(lr, hr, steps=1, batch_size=1, loss_norm=loss,
            plateau_lr_enabled=True)
    assert (_CaptureTrainer.last["plateau"] is not None) is guard_on


def test_train_respects_explicit_plateau_off_for_l1(tmp_path, monkeypatch):
    """The loss gate only ever DISABLES; an explicit off on L1 stays off."""
    import euclid_polish.model as model_mod
    monkeypatch.setattr(model_mod, "Trainer", _CaptureTrainer)
    lr, hr = _write_train_val_records(tmp_path)
    m = Model(str(tmp_path / "ckpt"), scale=2, num_res_blocks=1)
    m.train(lr, hr, steps=1, batch_size=1, loss_norm="l1",
            plateau_lr_enabled=False)
    assert _CaptureTrainer.last["plateau"] is None


# --------------------------------------------------------------------------- #
# Dihedral augmentation                                                        #
# --------------------------------------------------------------------------- #
def test_random_dihedral_applies_same_transform_to_both():
    """LR and HR receive the SAME orientation: an LR that equals the HR's
    2×2-average rebin still equals it after the transform (rebin commutes
    with the dihedral group on block-aligned squares)."""
    rng = np.random.default_rng(2)
    hr = rng.normal(size=(8, 8, 1)).astype(np.float32)
    lr = hr.reshape(4, 2, 4, 2, 1).mean(axis=(1, 3))
    tf.random.set_seed(0)
    for _ in range(16):                     # cover all 8 group elements
        lr_t, hr_t = random_dihedral(tf.constant(lr), tf.constant(hr))
        rebinned = hr_t.numpy().reshape(4, 2, 4, 2, 1).mean(axis=(1, 3))
        np.testing.assert_allclose(lr_t.numpy(), rebinned, rtol=1e-5)


def test_random_dihedral_covers_multiple_orientations():
    hr = np.arange(16, dtype=np.float32).reshape(4, 4, 1)
    lr = hr[::2, ::2]                       # any aligned array works here
    tf.random.set_seed(3)
    seen = {tuple(random_dihedral(tf.constant(lr), tf.constant(hr))[1]
                  .numpy().ravel()) for _ in range(64)}
    assert len(seen) >= 6                   # 8 orientations, allow collisions


# --------------------------------------------------------------------------- #
# CLI plumbing: the run-wide flags and the positional --member-spec            #
# --------------------------------------------------------------------------- #
def test_member_spec_entries_override_the_run_wide_flags_by_position(tmp_path):
    args = parse_args(["--mode", "add", "--count", "3", "--steps", "10", "--base-seed", "5",
                       "--loss", "l1", "--num-res-blocks", "32",
                       "--member-spec", '[{"loss":"l2"}, {"num_res_blocks":16,"seed":99}]'])
    specs = build_specs(args, str(tmp_path / "ens"))
    assert [(s.loss, s.num_res_blocks, s.seed) for s in specs] == [("l2", 32, 5), ("l1", 16, 99), ("l1", 32, 7)]


def test_member_spec_rejects_unknown_keys(tmp_path):
    args = parse_args(["--count", "1", "--steps", "10",
                       "--member-spec", '[{"lr_peak": 0.1}]'])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))


def test_member_spec_rejects_bad_json(tmp_path):
    args = parse_args(["--count", "1", "--steps", "10",
                       "--member-spec", "not json"])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))


def test_member_spec_rejects_bad_loss(tmp_path):
    args = parse_args(["--count", "1", "--steps", "10",
                       "--member-spec", '[{"loss":"l9"}]'])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))


def test_ensemble_train_step_forwards_icnr(monkeypatch):
    from euclid_polish_lab.web.steps.training import EnsembleTrainStep
    monkeypatch.setattr(
        "euclid_polish_lab.web.steps.training.next_member_names",
        lambda base, k: [f"member_{i:02d}" for i in range(k)])
    cmd = EnsembleTrainStep().build_command({
        "mode": "add", "count": "1", "steps": "1000", "icnr": "1"})
    assert "--icnr" in cmd
    off = EnsembleTrainStep().build_command({
        "mode": "add", "count": "1", "steps": "1000"})
    assert "--icnr" not in off


def test_ensemble_train_step_rejects_bad_member_spec(monkeypatch):
    from euclid_polish_lab.web.steps.training import EnsembleTrainStep
    monkeypatch.setattr(
        "euclid_polish_lab.web.steps.training.next_member_names",
        lambda base, k: ["member_00"])
    with pytest.raises(ValueError, match="not valid JSON"):
        EnsembleTrainStep().build_command({
            "mode": "add", "count": "1", "steps": "1000",
            "member_spec": "{oops"})
