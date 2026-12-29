"""NISP artifacts that are pasted and not masked: into simulated observations (``nisp_artefacts="pasted"``) and into
the turned copy of real crops (``real_equivariance_artefacts="pasted"``)."""

from __future__ import annotations

import inspect
import json
from typing import Any

import numpy as np
import pytest
import tensorflow as tf
import tf_keras

from euclid_polish.inference import read_model_spec
from euclid_polish.model import Model
from euclid_polish.psf.psf_library import load_all_band_psf_sets
from euclid_polish.sky.observation import nisp_artefacts as na
from euclid_polish.training.equivariance import (
    ARTEFACT_REACH_PX,
    D4_ORDER,
    RealEquivariance,
    dihedral,
    dihedral_inverse,
    pre_head_view,
    real_crop_dataset,
    with_pasted_artefacts,
)
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.full_loss import FullLoss
from euclid_polish.training.origin import write_model_spec
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.steps import GradientStep
from tests.test_full_loss import KNEES, LOSS, fields, network, stretch
from tests.test_galaxy_blur import KW
from tests.test_nisp_artefacts import _sky
from tests.test_training_api import pairs

CODE = tf.constant(5)


def real_crops(count: int = 2, side: int = 128) -> np.ndarray:
    crops = np.stack([_sky(side, seed)[0] for seed in range(count)])
    crops[:, 60:66, 60:66, 2] = 0.0                         # a blank patch in J
    return crops


def with_arc(crops: np.ndarray) -> np.ndarray:
    pasted = crops.copy()
    pasted[:, 40:44, 50:54, 3] += 40.0
    return pasted


# -- simulated observations --

def test_pasted_gives_the_artefacts_of_real_without_the_mask():
    sets = load_all_band_psf_sets(psf_dir="/nonexistent_dir_for_test")
    lr = _sky(512)[0]
    forward = OnTheFlyForward(sets, nisp_artefacts_mode="pasted", **KW)
    pasted = forward._nisp_artefacts(lr, np.random.default_rng(5))
    assert np.array_equal(pasted, na.load_library().inject(lr, np.random.default_rng(5), masked=False))
    assert (pasted != lr).any() and (pasted != 0).all()
    both = OnTheFlyForward(sets, nisp_artefacts_mode="real", **KW)._nisp_artefacts(lr, np.random.default_rng(5))
    whole = na.load_library().inject(lr, np.random.default_rng(5))
    assert np.array_equal(both, na.mask_field(whole)[0]) and (both == 0).any()
    # The same stamps at the same places, less what was around them.
    assert not (pasted != lr)[whole == lr].any() and (pasted <= whole + 1e-3).all()


@pytest.mark.parametrize("sky", ["empty", "galaxy"])
def test_the_light_of_a_galaxy_does_not_make_the_artefacts_brighter(sky):
    """A galaxy that fills the crop raises the deviation of the pixels, but not the noise."""
    lr = _sky(128)[0]
    if sky == "galaxy":
        y, x = np.mgrid[:128, :128] - 64.0
        lr = lr + (30 * np.std(lr, axis=(0, 1)) * np.exp(-np.hypot(y, x) / 40)[..., None]).astype(np.float32)
        assert na.band_noise(lr[..., 3]) > 3 * na.band_noise(_sky(128)[0][..., 3])
    for band in range(4):
        # The noise here has no correlation, for which the factor of a real mosaic is 1.2 too large.
        assert 0.9 < na.sky_noise(lr[..., band]) / na.band_noise(_sky(128)[0][..., band]) < 1.4
    blank = lr[..., 3].copy()
    blank[:, 20:] = 0
    assert na.sky_noise(blank) > 0 and na.sky_noise(np.zeros((128, 128), np.float32)) == 0


def test_a_stamp_leaves_out_the_light_around_the_artefact():
    library = na.load_library()
    peaks = []
    for k in range(0, library.n, 50):
        whole, clean = library.stamp(k), library.stamp_above_surroundings(k)
        assert clean.shape == whole.shape and (clean >= 0).all() and (clean <= whole).all()
        assert not clean[whole == 0].any()
        inner = na.grow4(whole > na.ARTEFACT_SIGMA)
        assert (clean[na.grow4(inner) & ~inner] == 0).mean() >= 0.5
        peaks.append((whole.max(), clean.max()))
    before, after = np.array(peaks).T
    assert (after[before > 30] > 0.9 * before[before > 30]).all()       # an arc stays as bright as it was
    assert np.median(after[before < 6]) < 5                             # a peak on a plateau does not


@pytest.mark.parametrize(("mode", "version"), [("pasted", None), ("real", na.INPUT_VERSION),
                                               ("mask", na.INPUT_VERSION)])
def test_only_a_masked_training_asks_for_the_mask_at_inference(mode, version, tmp_path):
    recipe = TrainingRecipe().replace(forward_onthefly=True, nisp_artefacts=mode)
    write_model_spec(tmp_path, recipe)
    assert read_model_spec(tmp_path).artifact_mask == version
    origin = recipe.to_origin()
    assert origin["nisp_artefacts"] == mode
    assert origin.get("nisp_artefacts_input_version") == version
    assert TrainingRecipe.from_origin(json.loads(json.dumps(origin))).observation.nisp_artefacts == mode


# -- the crops --

def test_real_crops_get_their_artefacts_in_a_copy_and_stay_the_same_crops():
    tiles = real_crops(3, 160)
    plain = real_crop_dataset(tiles, crop=128, batch_size=2, seed=3)
    both = with_pasted_artefacts(real_crop_dataset(tiles, crop=128, batch_size=2, seed=3), seed=8)
    again = with_pasted_artefacts(real_crop_dataset(tiles, crop=128, batch_size=2, seed=3), seed=8)
    changed = 0
    for alone, (crops, pasted), (_, same) in zip(plain.take(4), both.take(4), again.take(4), strict=True):
        assert np.array_equal(alone, crops) and np.array_equal(pasted, same)
        assert crops.shape == pasted.shape == (2, 128, 128, 4)
        light = pasted.numpy() - crops.numpy()
        assert (light >= 0).all() and not light[..., 0].any()       # only added, never in VIS
        assert not pasted.numpy()[crops.numpy() == 0].any()         # blank pixels stay blank
        changed += int((light.sum(axis=(1, 2, 3)) > 0).sum())
    assert changed >= 4


# -- the penalty --

def test_the_turned_copy_is_compared_with_the_untouched_crop():
    view = pre_head_view(network())
    judge = RealEquivariance(lambda lr: stretch(lr, lr)[0], border=2, blank_margin=2)
    real = tf.constant(real_crops(side=64))
    pasted = tf.constant(real.numpy() + np.where(real.numpy() == 0, 0, [0, 0, 0, 5]).astype(np.float32))
    both = judge.outputs(view, real, CODE, pasted)
    alone = view(stretch(real, real)[0])
    turned = view(dihedral(stretch(pasted, pasted)[0], CODE))
    np.testing.assert_allclose(both, tf.concat([alone, turned], axis=0), rtol=1e-4, atol=1e-4)
    # With nothing pasted it is the penalty as it was, bit for bit.
    assert np.array_equal(judge.penalty(view, real, CODE), judge.penalty(view, real, CODE, real))
    assert float(judge.penalty(view, real, CODE, pasted)) != float(judge.penalty(view, real, CODE))


def test_near_an_artefact_only_the_result_with_it_is_pulled():
    judge = RealEquivariance(lambda lr: lr)
    crops = np.ones((1, 64, 64, 4), np.float32)
    pasted = crops.copy()
    pasted[0, 30, 34, 3] += 40.0
    rng = np.random.default_rng(0)
    both = tf.constant(rng.normal(size=(2, 128, 128, 4)).astype(np.float32))
    with tf.GradientTape() as tape:
        tape.watch(both)
        value = judge.penalty_of(tf.constant(crops), both, CODE, pasted_e=tf.constant(pasted))
    pull = tape.gradient(value, both)
    upright, turned = pull[0].numpy(), dihedral_inverse(pull[1:], CODE)[0].numpy()
    near = np.zeros((128, 128), bool)
    reach = ARTEFACT_REACH_PX
    near[2 * (30 - reach):2 * (30 + reach + 1), 2 * (34 - reach):2 * (34 + reach + 1)] = True
    assert not upright[near].any() and upright[~near].all()
    assert turned.all()
    np.testing.assert_allclose(upright[~near], -turned[~near], rtol=1e-6)
    gap = both[:1] - dihedral_inverse(both[1:], CODE)
    assert float(value) == pytest.approx(float(tf.reduce_mean(gap ** 2)), rel=1e-6)       # the value has no exception


def test_the_step_and_the_full_loss_use_the_pasted_crops():
    real, (sr, hr) = real_crops(side=64), fields(side=128)
    lr = tf.constant(np.stack([_sky(64, 9 + i)[0] for i in range(3)]))
    judge = RealEquivariance(lambda x: stretch(x, x)[0], border=1)
    terms = Penalties(equivariance=judge, equivariance_weight=0.3)
    pasted = with_arc(real)
    for compiled in (False, True):
        net = network()
        view = pre_head_view(net)
        expected = float(judge.penalty(view, tf.constant(real), CODE, tf.constant(pasted)))
        step = GradientStep(net, tf_keras.optimizers.Adam(1e-3), LOSS, terms,
                            lambda a, b: (stretch(a, a)[0], b), jit_compile=compiled)
        result = step.run(lr, hr, tf.constant(real), CODE, tf.constant(1.0), tf.constant(pasted))
        assert float(result.equivariance) == pytest.approx(expected, rel=1e-3)

    net = network()
    view = pre_head_view(net)
    full = FullLoss(net, LOSS, terms, knees=KNEES, held_out=real, held_out_pasted=pasted)
    full.reset()
    full.add(sr, hr)
    gaps = [float(judge.penalty(view, tf.constant(real), tf.constant(code), tf.constant(pasted)))
            for code in range(1, D4_ORDER)]
    assert full.read().equivariance == pytest.approx(0.3 * np.mean(gaps), rel=1e-4)


# -- the setting --

def test_the_setting_is_checked_and_recorded_only_when_on():
    recipe = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy")
    assert "real_equivariance_artefacts" not in recipe.to_origin()
    origin = json.loads(json.dumps(recipe.replace(real_equivariance_artefacts="pasted").to_origin()))
    assert origin["real_equivariance_artefacts"] == "pasted"
    assert TrainingRecipe.from_origin(origin).penalties.real_equivariance_artefacts == "pasted"
    with pytest.raises(ValueError, match="real_equivariance_artefacts"):
        recipe.replace(real_equivariance_artefacts="masked")
    with pytest.raises(ValueError, match="needs a positive real_equivariance"):
        TrainingRecipe().replace(real_equivariance_artefacts="pasted")
    with pytest.raises(ValueError, match="teacher"):
        recipe.replace(real_equivariance_artefacts="pasted", real_equivariance_target="teacher")


@pytest.mark.parametrize("fast", [False, True])
def test_a_run_with_pasted_artefacts_goes_through(tmp_path, capsys, monkeypatch, fast):
    # The functions run once when they are traced, so this sees whether the crops with artifacts reach them.
    got: dict[str, set[bool]] = {"outputs": set(), "squares_and_counts": set()}
    for name, seen in got.items():
        def watched(*args, _plain=getattr(RealEquivariance, name), _seen=seen, **options):
            _seen.add(inspect.signature(_plain).bind(*args, **options).arguments.get("pasted_e") is not None)
            return _plain(*args, **options)

        monkeypatch.setattr(RealEquivariance, name, watched)
    np.save(tmp_path / "tiles.npy", real_crops(24, 96))
    settings: dict[str, Any] = {
        "steps": 4, "evaluate_every": 2, "batch_size": 2, "real_equivariance": 0.3,
        "real_equivariance_ramp": (0.0, 0.0), "real_equivariance_every": 2,
        "real_equivariance_tiles": str(tmp_path / "tiles.npy"), "real_equivariance_artefacts": "pasted"}
    if fast:
        settings |= {"steps_per_call": 2, "optimizer": "muon", "real_grid": 0.01, "jit_compile": True}
    folder = tmp_path / "run"
    model = Model(str(folder), num_res_blocks=1, asinh_knees=KNEES, learn_output_knee=True, seed=4)
    model.train(data=pairs(side=160), **settings)
    assert got == {"outputs": {True}, "squares_and_counts": {True}}
    printed = capsys.readouterr().out
    assert "artefacts pasted into the turned copy" in printed and "equivariance penalty" in printed
    assert json.loads((folder / "origin.json").read_text())["real_equivariance_artefacts"] == "pasted"
    assert Model.load(str(folder)).upsample_array(real_crops(1, 32)[0] + 1.0).shape == (64, 64, 4)
