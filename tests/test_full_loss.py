"""The full loss, which decides the best checkpoint: what it adds up, on which images, and what it leaves alone."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import tensorflow as tf
import tf_keras

from euclid_polish.model import Model
from euclid_polish.training import run_setup
from euclid_polish.training.augmentation import asinh_stretch_multi_knee
from euclid_polish.training.equivariance import (
    D4_ORDER,
    HELD_OUT_TILES,
    RealEquivariance,
    central_crops,
    hold_out,
    pre_head_view,
    real_crop_dataset,
    tile_positions,
)
from euclid_polish.training.full_loss import FullLoss, FullLossParts
from euclid_polish.training.isotropy import MultiScaleIsotropy
from euclid_polish.training.losses import reconstruction_loss
from euclid_polish.training.models.wdsr import wdsr
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.run_setup import TrainSettings
from euclid_polish.training.validation import FULL_LOSS_COLUMNS, TRAINING_LOG_COLUMNS
from tests.test_training_api import pairs

KNEES = (0.1, 10.0)
SCALES = ((16.0, 2.0, 4.0, 1.0), (16.0, 4.0, 8.0, 3.0))


def network() -> tf_keras.Model:
    tf.keras.utils.set_random_seed(3)
    return wdsr(scale=2, num_filters=4, num_res_blocks=1, res_block_expansion=2, nchan_in=8, nchan_out=4,
                input_knees=2, learned_output_knee=1.0)


def stretch(lr: tf.Tensor, hr: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    return asinh_stretch_multi_knee(lr, KNEES), asinh_stretch_multi_knee(hr, KNEES)


def fields(count: int = 3, side: int = 32) -> tuple[tf.Tensor, tf.Tensor]:
    """The output of a network and the stretched targets of ``count`` images."""
    rng = np.random.default_rng(1)
    hr = rng.gamma(0.4, 20.0, (count, side, side, 4)).astype(np.float32)
    sr = hr + rng.normal(0, 2.0, hr.shape).astype(np.float32) + 3 * np.float32(np.arange(side) % 2)[:, None]
    return tf.constant(sr), asinh_stretch_multi_knee(tf.constant(hr), KNEES)


def penalties(**options: float) -> Penalties:
    return Penalties(isotropy=MultiScaleIsotropy(SCALES, knee_e=0.1, n_bands=4, tolerance=0.05),
                     isotropy_weight=0.5, equivariance=RealEquivariance(lambda lr: stretch(lr, lr)[0], border=1),
                     equivariance_weight=0.3, equivariance_ramp=(1000, 2000), **options)


LOSS = reconstruction_loss("l2", n_bands=4, knees=KNEES, floor_e=(1.0,) * 4)
REAL = np.random.default_rng(2).gamma(0.4, 20.0, (5, 16, 16, 4)).astype(np.float32)


def test_the_parts_are_the_terms_of_the_objective_at_their_final_weights():
    net, terms, (sr, hr) = network(), penalties(nonneg_weight=0.1), fields()
    full = FullLoss(net, LOSS, terms, knees=KNEES, held_out=REAL)
    full.reset()
    full.add(sr[:2], hr[:2])
    full.add(sr[2:], hr[2:])
    parts = full.read()

    accuracy = np.mean([float(LOSS(sr[i:i + 1], hr[i:i + 1])) for i in range(3)])
    negative = float(tf.reduce_mean(tf.nn.relu(-sr)))
    assert terms.equivariance is not None
    view = pre_head_view(net)
    gaps = [float(terms.equivariance.penalty(view, tf.constant(REAL), tf.constant(code)))
            for code in range(1, D4_ORDER)]
    assert parts.accuracy == pytest.approx(accuracy, rel=1e-5)
    assert parts.nonneg == pytest.approx(0.1 * negative, rel=1e-5)
    assert parts.equivariance == pytest.approx(0.3 * np.mean(gaps), rel=1e-4)    # the ramp has not started
    assert parts.total == pytest.approx(sum(part for part in parts if part is not None))


def test_isotropy_is_the_penalty_of_the_spectrum_of_all_images():
    terms, (sr, hr) = penalties(), fields()
    assert isinstance(terms.isotropy, MultiScaleIsotropy)
    before = [scale.mean.numpy().copy() for scale in terms.isotropy.scales]
    full = FullLoss(network(), LOSS, terms, knees=KNEES, held_out=REAL)
    full.reset()
    full.add(sr, hr)
    found = full.read().isotropy

    first = terms.isotropy.scales[0]
    residual = first.residual(sr, 0.1 * tf.sinh(hr[..., :4]))           # the knee of the penalty is the first
    values = [float(tf.reduce_mean(scale.excess_of(tf.reduce_mean(scale.normalized_spectra(residual), axis=0))))
              for scale in terms.isotropy.scales]
    assert found == pytest.approx(0.5 * (values[0] + 3 * values[1]) / 4, rel=1e-4)
    assert values[0] > 0.1                                              # the stripes of ``fields``
    for scale, mean in zip(terms.isotropy.scales, before, strict=True):
        assert np.array_equal(scale.mean.numpy(), mean)                 # training goes on with its own average


def test_the_same_images_give_the_same_loss_whatever_the_batches():
    full, (sr, hr) = FullLoss(network(), LOSS, penalties(), knees=KNEES, held_out=REAL), fields(4)
    totals = []
    for size in (1, 2, 4, 1):
        full.reset()
        for i in range(0, 4, size):
            full.add(sr[i:i + size], hr[i:i + size])
        totals.append(full.read().total)
    assert totals[0] == totals[3]
    assert totals == pytest.approx([totals[0]] * 4, rel=1e-6)


def test_a_run_without_a_term_has_no_such_part():
    full, (sr, hr) = FullLoss(network(), LOSS, Penalties()), fields()
    full.reset()
    full.add(sr, hr)
    parts = full.read()
    assert parts[1:] == (None, None, None, None)
    assert parts.total == parts.accuracy
    assert parts.describe() == f"full loss {parts.accuracy:.6g} = accuracy {parts.accuracy:.5g}"
    assert math.isnan(FullLossParts(accuracy=1.0, isotropy=float("nan")).total)


def test_what_a_penalty_cannot_be_measured_without_is_an_error():
    with pytest.raises(ValueError, match="held-out"):
        FullLoss(network(), LOSS, penalties(), knees=KNEES)
    with pytest.raises(ValueError, match="knees"):
        FullLoss(network(), LOSS, penalties(), held_out=REAL)
    full, (sr, hr) = FullLoss(network(), LOSS, penalties(), knees=KNEES, held_out=REAL), fields(side=8)
    with pytest.raises(ValueError, match="no image"):
        full.read()
    with pytest.raises(ValueError, match="smaller than one 16-pixel window"):
        full.add(sr, hr)


# -- the real tiles that training never sees -- #

@pytest.mark.parametrize(("tiles", "held_out"), [(2, 1), (20, 1), (100, 5), (4000, HELD_OUT_TILES)])
def test_the_last_tiles_are_held_out(tiles, held_out):
    training, kept = hold_out(tiles)
    assert list(kept) == list(range(tiles - held_out, tiles))
    assert list(training) == list(range(tiles - held_out))


def test_a_tile_that_can_overlap_a_held_out_one_is_not_trained_on():
    side = 25.6 / 3600
    east = side / math.cos(math.radians(-50.0))
    positions = np.array([[10.0, -50.0], [10.0 + 1.2 * east, -50.0], [10.0 + 1.5 * east, -50.0], [359.9999, 0.0],
                          [10.0, -50.0 + 1.3 * side], [10.0, -50.0]])
    training, kept = hold_out(6, positions, side)
    assert (list(training), list(kept)) == ([2, 3], [5])
    wrapped, _ = hold_out(3, np.array([[359.9999, 0.0], [5.0, 0.0], [0.0001, 0.0]]), side)
    assert list(wrapped) == [1]
    with pytest.raises(ValueError, match="leaves none for training"):
        hold_out(1)


def test_training_never_draws_a_held_out_tile(tmp_path):
    tiles = np.arange(40, dtype=np.float32)[:, None, None, None] * np.ones((1, 8, 8, 4), np.float32)
    training, kept = hold_out(40)
    batches = real_crop_dataset(tiles, crop=4, batch_size=16, seed=0, indices=training).take(60)
    assert {int(tile) for batch in batches for tile in batch.numpy()[:, 0, 0, 0]} == set(range(38))
    assert central_crops(tiles, kept, 4)[:, 0, 0, 0].tolist() == [38.0, 39.0]
    # Without a choice, the crops are those of versions before the holdout.
    old = next(iter(real_crop_dataset(tiles, crop=4, batch_size=16, seed=0))).numpy()
    rng = np.random.default_rng(0)
    drawn = [(int(rng.integers(40)), int(rng.integers(3)), int(rng.integers(3)))[0] for _ in range(16)]
    assert old[:, 0, 0, 0].tolist() == drawn

    path = tmp_path / "tiles.npy"
    assert tile_positions(str(path), 2) is None
    path.with_suffix(".json").write_text(json.dumps({"tiles": [{"ra": 1.0, "dec": 2.0}, {"ra": 3.0, "dec": 4.0}]}))
    assert tile_positions(str(path), 2).tolist() == [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError, match="describes 2 tiles"):
        tile_positions(str(path), 3)


# -- a run -- #

NETWORK = {"num_res_blocks": 1, "asinh_knees": KNEES, "learn_output_knee": True, "output_knee": 1.0, "seed": 5}
RUN = {"loss_norm": "l2", "batch_size": 2, "evaluate_every": 2, "isotropy_penalty": 0.5, "isotropy_scales": SCALES}


def train(folder, **settings):
    """Train a small network on arrays; return its weights and the lines of its log."""
    model = Model(str(folder), **NETWORK)
    model.train(steps=4, data=pairs(), **{**RUN, **settings})
    header, *rows = (folder / "training_log.csv").read_text().splitlines()
    latest = tf.train.latest_checkpoint(str(folder / "final"))
    state = {name: tf.train.load_variable(latest, name) for name, _ in tf.train.list_variables(latest)
             if name.startswith(("model/", "optimizer/", "isotropy/"))}
    return state, [dict(zip(header.split(","), row.split(","), strict=True)) for row in rows]


def test_the_metric_does_not_change_the_training(tmp_path, monkeypatch, capsys):
    tiles = tmp_path / "tiles.npy"
    np.save(tiles, np.random.default_rng(0).normal(5, 5, (4, 24, 24, 4)).astype(np.float32))
    settings = {"real_equivariance": 0.3, "real_equivariance_tiles": str(tiles), "real_equivariance_batch": 2,
                "real_equivariance_mask": (2, 1), "real_equivariance_ramp": (0.0, 0.5)}
    by_psnr, old_rows = train(tmp_path / "psnr", checkpoint_metric="psnr", **settings)
    capsys.readouterr()
    # The held-out tiles would change the draws, so here training may see them.
    monkeypatch.setattr(run_setup, "hold_out", lambda n, *_, **_most: (np.arange(n), np.arange(n)))
    by_full_loss, rows = train(tmp_path / "full", **settings)
    printed = capsys.readouterr().out

    assert by_psnr.keys() == by_full_loss.keys()
    assert all(np.array_equal(by_psnr[name], by_full_loss[name]) for name in by_psnr)
    assert tuple(old_rows[0]) == TRAINING_LOG_COLUMNS
    assert tuple(rows[0]) == (*TRAINING_LOG_COLUMNS, *FULL_LOSS_COLUMNS)
    for old, new in zip(old_rows, rows, strict=True):
        assert all(old[name] == new[name] for name in old if name not in ("wall_time", "duration_s"))
        parts = [float(new[name]) for name in FULL_LOSS_COLUMNS[1:] if new[name]]
        assert len(parts) == 3 and new["full_loss_nonneg"] == ""
        assert float(new["full_loss"]) == pytest.approx(sum(parts))
    assert "full loss" in printed and "Checkpoint saved [best full loss]" in printed


def test_the_run_records_its_metric_and_its_holdout(tmp_path):
    tiles = tmp_path / "tiles.npy"
    np.save(tiles, np.random.default_rng(0).normal(5, 5, (40, 24, 24, 4)).astype(np.float32))
    train(tmp_path / "run", real_equivariance=0.3, real_equivariance_tiles=str(tiles),
          real_equivariance_mask=(1, 0))
    origin = json.loads((tmp_path / "run" / "origin.json").read_text())
    assert (origin["checkpoint_metric"], origin["real_equivariance_n_tiles"],
            origin["real_equivariance_n_held_out"]) == ("full_loss", 40, 2)


@pytest.mark.parametrize("positions", [None, [10.0] * 3 + [20.0] * 35 + [30.0, 10.0]], ids=["unknown", "known"])
@pytest.mark.parametrize("origin", [None, {"op": "add"}], ids=["library", "lab"])
def test_every_run_records_the_real_tiles_of_both_sides(tmp_path, capsys, positions, origin):
    tiles = tmp_path / "tiles.npy"
    np.save(tiles, np.random.default_rng(0).normal(5, 5, (40, 24, 24, 4)).astype(np.float32))
    if positions is not None:                                           # three tiles lie under the last one
        tiles.with_suffix(".json").write_text(json.dumps({"tiles": [{"ra": 5.0, "dec": dec} for dec in positions]}))
    train(tmp_path / "run", real_equivariance=0.3, real_equivariance_tiles=str(tiles),
          real_equivariance_mask=(1, 0), origin=origin)
    recorded = json.loads((tmp_path / "run" / "origin.json").read_text())
    known = positions is not None
    expected = (40, 2, 35, True) if known else (40, 2, 38, False)
    assert tuple(recorded[f"real_equivariance_{name}"]
                 for name in ("n_tiles", "n_held_out", "n_training", "overlap_checked")) == expected
    assert ("has no positions" in capsys.readouterr().out) is not known


def test_too_small_validation_images_are_refused_before_training():
    settings = TrainSettings(isotropy_penalty=0.5, isotropy_scales=((64.0, 4.0, 8.0, 1.0), (32.0, 2.0, 4.0, 1.0)))
    with pytest.raises(ValueError, match="windows of 64 px"):
        run_setup.check_validation_side(settings, 63)
    for allowed, side in ((settings, 64), (settings, None), (replace(settings, checkpoint_metric="psnr"), 63),
                          (replace(settings, isotropy_penalty=0.0), 63)):
        run_setup.check_validation_side(allowed, side)
