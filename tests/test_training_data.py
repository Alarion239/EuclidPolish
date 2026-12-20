"""The sources of training pairs: arrays, simulation and TFRecord files."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from astropy import units as u
from astropy.nddata import CCDData

from euclid_polish.forward.base import Observation, ObservationModel
from euclid_polish.image import Image
from euclid_polish.image.tfio import write_images
from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.sky.generation.sersic_scenes import SersicScenes
from euclid_polish.training.data import ArrayPairs, RecordPairs, SimulatedPairs, TrainingData
from euclid_polish.training.target_blur import blur_target_array

CAMERA = Instrument(
    name="Camera",
    bands=tuple(Band.simple(name, 0.3, 0.7, 28.0, 100.0) for name in ("g", "r")),
    lr_scale_arcsec=0.3,
    hr_scale_arcsec=0.1,
)


def rebin(hr, scale):
    """Sum blocks of the last three axes (H, W, C)."""
    *n, h, w, c = hr.shape
    return hr.reshape(*n, h // scale, scale, w // scale, scale, c).sum(axis=(-4, -2))


def numbered_fields(n, *, size=24, scale=2, channels=4):
    """Pairs that sum exactly, with 1000 times the number of the field in every HR pixel."""
    rng = np.random.default_rng(0)
    hr = rng.integers(0, 10, (n, size, size, channels)).astype(np.float32)
    hr += 1000 * np.arange(n, dtype=np.float32)[:, None, None, None]
    return rebin(hr, scale), hr


def batches(dataset, n=None):
    return [(lr.numpy(), hr.numpy()) for lr, hr in islice(dataset, n)]


def assert_same(first, second):
    assert len(first) == len(second)
    for (lr_a, hr_a), (lr_b, hr_b) in zip(first, second, strict=True):
        np.testing.assert_array_equal(lr_a, lr_b)
        np.testing.assert_array_equal(hr_a, hr_b)


def fields_seen(pairs):
    return {int(value) for _, hr in pairs for value in np.unique(hr // 1000)}


class SumAndNoise(ObservationModel):
    """Rebins the scene and adds Gaussian noise."""

    def __init__(self, instrument=EUCLID, sigma=1.0):
        self.instrument = instrument
        self.sigma = sigma

    def observe(self, scene, *, stars=None, rng=None):
        truth = scene.data if stars is None else scene.data + stars
        lr = rebin(truth, self.instrument.rebin)
        lr = lr + np.random.default_rng(rng).normal(0.0, self.sigma, lr.shape)
        names = self.instrument.band_names
        return Observation(lr=Image(lr.astype(np.float32), self.instrument.lr_scale_arcsec, names, False),
                           truth=Image(truth, self.instrument.hr_scale_arcsec, names, True))


# --- ArrayPairs -------------------------------------------------------------------------------------------


def test_array_pairs_give_aligned_float32_crops():
    data = ArrayPairs(*numbered_fields(6), validation=2, hr_crop=8)
    assert (data.instrument, data.scale) == (EUCLID, 2)
    dataset = data.train_dataset(batch_size=5, seed=1)
    assert [spec.shape for spec in dataset.element_spec] == [(5, 4, 4, 4), (5, 8, 8, 4)]
    for lr, hr in batches(dataset, 4):
        assert lr.dtype == hr.dtype == np.float32
        np.testing.assert_array_equal(rebin(hr, 2), lr)


def test_validation_fields_are_never_in_training():
    lr, hr = numbered_fields(10)
    data = ArrayPairs(lr, hr, validation=0.3, hr_crop=24)
    validation = batches(data.validation_dataset(batch_size=2))
    assert [len(x) for x, _ in validation] == [2, 1]
    np.testing.assert_array_equal(np.concatenate([x for x, _ in validation]), lr[list(data.validation_indices)])
    assert fields_seen(validation) == set(data.validation_indices)
    # One crop per field and pass, so 7 crops hold each training field once.
    assert fields_seen(batches(data.train_dataset(batch_size=7, seed=3), 1)) == set(range(10)) - fields_seen(validation)


def test_a_separate_validation_set_leaves_all_fields_for_training():
    lr, hr = numbered_fields(5)
    data = ArrayPairs(lr[:4], hr[:4], validation=(lr[4:], hr[4:]), hr_crop=24)
    assert fields_seen(batches(data.train_dataset(batch_size=4, seed=0), 1)) == {0, 1, 2, 3}
    assert fields_seen(batches(data.validation_dataset(batch_size=4))) == {4}


def test_array_pairs_take_units_and_refuse_those_that_are_no_electrons():
    lr, hr = numbered_fields(4)
    plain = ArrayPairs(lr, hr, validation=1, hr_crop=8)
    for lr_e, hr_e in ((lr / 1000 * u.Unit("1000 electron"), hr * u.electron),
                       ([CCDData(field, unit="electron") for field in lr], hr)):
        other = ArrayPairs(lr_e, hr_e, validation=1, hr_crop=8)
        for (x, y), (a, b) in zip(batches(plain.validation_dataset(batch_size=1)),
                                  batches(other.validation_dataset(batch_size=1)), strict=True):
            np.testing.assert_allclose(a, x, rtol=1e-6)
            np.testing.assert_array_equal(b, y)
    for wrong in (lr * u.electron / u.s, [CCDData(field, unit="adu") for field in lr]):
        with pytest.raises(ValueError, match="field 0: lr: .*not electrons"):
            ArrayPairs(wrong, hr, validation=1, hr_crop=8)
    with pytest.raises(ValueError, match="576 pixels that are NaN"):
        ArrayPairs(np.ma.masked_array(lr, mask=True), hr, validation=1, hr_crop=8)


def test_array_pairs_repeat_for_a_seed_and_differ_between_seeds():
    data = ArrayPairs(*numbered_fields(6), hr_crop=8)
    first = batches(data.train_dataset(batch_size=4, seed=1), 5)
    assert_same(first, batches(data.train_dataset(batch_size=4, seed=1), 5))
    other = batches(data.train_dataset(batch_size=4, seed=2), 5)
    assert not np.array_equal(first[0][1], other[0][1])
    unseeded = [batches(data.train_dataset(batch_size=4, seed=None), 1)[0][1] for _ in range(2)]
    assert not np.array_equal(*unseeded)


def test_fields_may_differ_in_size_and_large_ones_come_more_often():
    (lr_a, hr_a), (lr_b, hr_b) = numbered_fields(3, size=8), numbered_fields(2, size=16)
    hr_b += 3000
    lr_b = rebin(hr_b, 2)
    data = ArrayPairs([*lr_a, *lr_b], [*hr_a, *hr_b], hr_crop=8,
                      validation=([lr_a[0], lr_b[0], lr_a[1]], [hr_a[0], hr_b[0], hr_a[1]]))
    assert [lr.shape for lr, _ in batches(data.validation_dataset(batch_size=2))] == [(2, 4, 4, 4), (1, 8, 8, 4)]
    one_pass = batches(data.train_dataset(batch_size=1, seed=0), 3 * 1 + 2 * 4)
    numbers = [int(hr.min() // 1000) for _, hr in one_pass]
    assert [numbers.count(i) for i in range(5)] == [1, 1, 1, 4, 4]


def test_crops_per_field_sets_the_visits_of_one_pass():
    data = ArrayPairs(*numbered_fields(3), validation=1, hr_crop=8, crops_per_field=2)
    numbers = [int(hr.min() // 1000) for _, hr in batches(data.train_dataset(batch_size=1, seed=0), 4)]
    assert sorted(numbers) == sorted(2 * [i for i in range(3) if i not in data.validation_indices])


def test_without_augmentation_the_orientation_is_kept():
    row = np.arange(16, dtype=np.float32)
    hr = np.broadcast_to(row[None, None, :, None] + 100 * row[None, :, None, None], (3, 16, 16, 4)).copy()
    for augment, upright in ((False, {True}), (True, {True, False})):
        data = ArrayPairs(rebin(hr, 2), hr, hr_crop=8, augment=augment)
        crops = [hr[0, ..., 0] for _, hr in batches(data.train_dataset(batch_size=1, seed=0), 24)]
        assert {bool(c[1, 0] - c[0, 0] == 100 and c[0, 1] - c[0, 0] == 1) for c in crops} == upright


def test_another_instrument_sets_scale_and_channels():
    lr, hr = numbered_fields(4, size=24, scale=3, channels=2)
    data = ArrayPairs(lr, hr, hr_crop=12, instrument=CAMERA)
    assert data.scale == 3
    got_lr, got_hr = batches(data.train_dataset(batch_size=2, seed=0), 1)[0]
    assert got_lr.shape == (2, 4, 4, 2)
    np.testing.assert_array_equal(rebin(got_hr, 3), got_lr)


def test_images_are_matched_by_band_name():
    lr, hr = numbered_fields(2, size=24, scale=3, channels=2)
    swapped = [Image(x[..., ::-1], 0.3, ("r", "g"), False) for x in lr]
    data = ArrayPairs(swapped, list(hr), validation=1, hr_crop=24, instrument=CAMERA)
    got_lr, got_hr = batches(data.validation_dataset(batch_size=1))[0]
    np.testing.assert_array_equal(rebin(got_hr, 3), got_lr)


def _with_nan(x):
    x = x.copy()
    x[1, 2, 3, 0] = np.nan
    return x


LR, HR = numbered_fields(4)


@pytest.mark.parametrize(("args", "options", "message"), [
    ((LR[:, :, :, :3], HR), {}, r"field 0: lr has shape \(12, 12, 3\), expected .* VIS, Y_E, J_E, H_E"),
    ((LR, HR[:, :20]), {}, "field 0: hr has 20x24 pixels, but 2 times .* is 24x24"),
    ((rebin(HR, 4), HR), {}, "but 2 times the 6x6 pixels"),
    ((LR, _with_nan(HR)), {}, "field 1: hr has 1 pixels that are NaN"),
    ((LR[:3], HR), {}, "lr has 3 fields and hr has 4"),
    ((LR[0], HR[0]), {}, "must hold several fields"),
    ((LR, HR), {"hr_crop": 32}, "24x24 HR pixels is smaller than the 32 pixel crop; pass hr_crop=24"),
    ((LR, HR), {"hr_crop": 7}, "multiple of 2, the scale of Euclid, got 7"),
    ((LR, HR), {"validation": 4}, "takes 4 of 4 fields"),
    ((LR, HR), {"validation": 0}, "at least 1 field"),
    ((LR, HR), {"validation": 1.5}, "between 0 and 1, got 1.5"),
    ((LR, HR), {"validation": (LR, HR[:1])}, "validation lr has 4 fields"),
    ((LR, HR), {"crops_per_field": 0}, "crops_per_field must be a whole number of at least 1, got 0"),
])
def test_array_pairs_name_what_does_not_fit(args, options, message):
    with pytest.raises(ValueError, match=message):
        ArrayPairs(*args, **({"hr_crop": 8} | options))


# --- SimulatedPairs ---------------------------------------------------------------------------------------


SCENES = SersicScenes(size=32, n_galaxies=2, n_stars=2)


def simulated(scenes=SCENES, forward=None, **options):
    return SimulatedPairs(scenes, forward or SumAndNoise(), **(
        {"validation": 3, "crops_per_scene": 2, "hr_crop": 16, "target_fwhm_arcsec": 0.0} | options))


def test_simulated_pairs_are_aligned_and_never_repeat():
    data = simulated(forward=SumAndNoise(sigma=0.0))
    dataset = data.train_dataset(batch_size=4, seed=1)
    assert [spec.shape for spec in dataset.element_spec] == [(4, 8, 8, 4), (4, 16, 16, 4)]
    got = batches(dataset, 6)
    for lr, hr in got:
        np.testing.assert_allclose(rebin(hr, 2), lr, rtol=1e-4, atol=1e-2)
    assert len({hr[i].tobytes() for _, hr in got for i in range(4)}) == 24


def test_the_examples_do_not_depend_on_the_number_of_workers():
    streams = [batches(simulated(workers=workers).train_dataset(batch_size=4, seed=5), 6)
               for workers in (1, 4, None)]
    assert_same(streams[0], streams[1])
    assert_same(streams[0], streams[2])


def test_two_iterators_over_one_stream_give_the_same_batches():
    dataset = simulated().train_dataset(batch_size=4, seed=5)
    assert_same(batches(dataset, 3), batches(dataset, 3))


def test_the_validation_set_is_fixed_and_apart_from_training():
    data = simulated()
    first = batches(data.validation_dataset(batch_size=2))
    assert [lr.shape for lr, _ in first] == [(2, 16, 16, 4), (1, 16, 16, 4)]
    batches(data.train_dataset(batch_size=2, seed=0), 2)
    assert_same(first, batches(data.validation_dataset(batch_size=2)))
    assert_same(first, batches(simulated().validation_dataset(batch_size=2)))
    other = batches(simulated(validation_seed=1).validation_dataset(batch_size=2))
    assert not np.array_equal(first[0][0], other[0][0])


def test_a_pool_is_observed_anew_and_its_validation_scenes_are_held_out():
    scenes = numbered_fields(6, size=16)[1]
    data = simulated(scenes, validation=2, crops_per_scene=1)
    validation = batches(data.validation_dataset(batch_size=2))
    assert fields_seen(validation) == set(data.validation_indices)
    got = batches(data.train_dataset(batch_size=4, seed=0), 6)
    assert fields_seen(got) == set(range(6)) - set(data.validation_indices)
    # 24 visits of 4 scenes in 8 orientations: only new noise keeps all inputs apart.
    assert len({lr[i].tobytes() for lr, _ in got for i in range(4)}) == 24


def test_scenes_can_be_functions_images_or_pairs_with_stars():
    flat = np.ones((16, 16, 4), np.float32)
    image = Image(flat, 0.05, EUCLID.band_names, True)
    for scenes, total in ((lambda rng: flat, 1), (lambda rng: image, 1), ([(flat, 2 * flat)] * 4, 3)):
        data = simulated(scenes, SumAndNoise(sigma=0.0))
        np.testing.assert_array_equal(batches(data.validation_dataset(batch_size=1))[0][1], total)


def test_stars_reach_the_forward_model_on_their_own():
    class StarsOnly(SumAndNoise):
        def observe(self, scene, *, stars=None, rng=None):
            return super().observe(Image(0 * scene.data, 0.05, EUCLID.band_names, True), stars=stars, rng=rng)

    hr = batches(simulated(forward=StarsOnly(sigma=0.0)).validation_dataset(batch_size=1))[0][1]
    assert np.count_nonzero(hr[..., 0]) in (1, 2)


def test_stars_follow_the_bands_of_their_scene():
    """The scenes have the bands of the instrument in another order."""
    swapped = CAMERA.replace(bands=CAMERA.bands[::-1])
    stars = np.zeros((24, 24, 2), np.float32)
    stars[12, 12] = 100, 900        # r, g

    def scene(_rng):
        return Image(np.zeros((24, 24, 2), np.float32), 0.1, swapped.band_names, is_clean=True), stars

    data = SimulatedPairs(scene, SumAndNoise(CAMERA, sigma=0.0), validation=1, hr_crop=12, target_fwhm_arcsec=0)
    (lr, hr), = batches(data.validation_dataset(batch_size=1))
    assert CAMERA.band_names == ("g", "r")
    np.testing.assert_array_equal(hr.sum(axis=(0, 1, 2)), [900, 100])
    np.testing.assert_array_equal(lr.sum(axis=(0, 1, 2)), [900, 100])

    data = SimulatedPairs(lambda rng: (scene(rng)[0], stars[..., :1]), SumAndNoise(CAMERA), hr_crop=12)
    with pytest.raises(ValueError, match=r"stars has shape \(24, 24, 1\), but the scene has the bands r, g"):
        data.validation_dataset(batch_size=1)

    data = SimulatedPairs(lambda rng: (scene(rng)[0], stars * u.adu), SumAndNoise(CAMERA), hr_crop=12)
    with pytest.raises(u.UnitConversionError, match="stars"):
        data.validation_dataset(batch_size=1)


def test_simulated_pairs_can_be_pickled():
    data = SimulatedPairs(SersicScenes(size=32), SumAndNoise(), validation=1, crops_per_scene=2, hr_crop=16)
    copy = pickle.loads(pickle.dumps(data))
    assert_same(batches(data.train_dataset(batch_size=2, seed=1), 2),
                batches(copy.train_dataset(batch_size=2, seed=1), 2))


def test_two_forward_models_see_the_same_scenes():
    sharp, noisy = (batches(simulated(forward=SumAndNoise(sigma=s)).train_dataset(batch_size=4, seed=2), 2)
                    for s in (0.0, 5.0))
    np.testing.assert_array_equal(sharp[1][1], noisy[1][1])
    assert not np.array_equal(sharp[1][0], noisy[1][0])


def test_the_target_is_smoothed_before_the_crops_are_cut():
    raw, smooth = (batches(simulated(target_fwhm_arcsec=fwhm).validation_dataset(batch_size=3))[0][1]
                   for fwhm in (0.0, 0.1))
    np.testing.assert_array_equal(smooth[0], blur_target_array(raw[0], 0.1, pixel_scale_arcsec=0.05))


def test_simulation_works_for_another_instrument():
    data = simulated(SersicScenes(size=24, n_galaxies=1, instrument=CAMERA), SumAndNoise(CAMERA), hr_crop=12)
    lr, hr = batches(data.train_dataset(batch_size=2, seed=0), 1)[0]
    assert (data.scale, lr.shape, hr.shape) == (3, (2, 4, 4, 2), (2, 12, 12, 2))


class Broken(SumAndNoise):
    """Fails after the validation scenes."""

    def __init__(self, error, working_calls):
        super().__init__()
        self.error, self.calls = error, working_calls

    def observe(self, scene, *, stars=None, rng=None):
        self.calls -= 1
        if self.calls < 0:
            raise self.error
        return super().observe(scene, stars=stars, rng=rng)


def test_an_error_in_the_forward_model_keeps_its_type_on_the_first_scene():
    with pytest.raises(KeyError, match="no PSF for band H_E"):
        simulated(forward=Broken(KeyError("no PSF for band H_E"), 0)).train_dataset(batch_size=2)


@pytest.mark.parametrize("error", [ValueError("the detector is off"), StopIteration("the detector is off")])
def test_an_error_while_training_shows_its_own_message(error):
    dataset = simulated(forward=Broken(error, 3), workers=1).train_dataset(batch_size=2, seed=0)
    with pytest.raises(tf.errors.OpError, match=f"example 0 failed with {type(error).__name__}: the detector is off"):
        next(iter(dataset))


def _check_exit(script: str, *arguments: str) -> None:
    """Run a script that ends while it holds an endless iterator."""
    result = subprocess.run([sys.executable, "-c", script, *arguments], cwd=Path(__file__).parents[1],
                            timeout=120, capture_output=True, text=True, check=False)
    assert (result.returncode, result.stdout.strip()) == (0, "done"), result.stderr


def test_a_script_that_holds_an_endless_iterator_can_exit():
    _check_exit("""
import time
import numpy as np
from euclid_polish.forward.base import Observation, ObservationModel
from euclid_polish.image import Image
from euclid_polish.instrument import EUCLID
from euclid_polish.training.data import SimulatedPairs

class Slow(ObservationModel):
    instrument = EUCLID

    def observe(self, scene, *, stars=None, rng=None):
        time.sleep(0.03)
        return Observation(lr=Image(scene.data[::2, ::2], 0.1, EUCLID.band_names, False), truth=scene)

data = SimulatedPairs(np.zeros((4, 16, 16, 4)), Slow(), validation=1, hr_crop=8)
iterator = iter(data.train_dataset(batch_size=64, seed=0))
next(iterator)
print("done", flush=True)
""")


def test_a_script_that_holds_the_live_pipeline_can_exit(tmp_path):
    _check_exit("""
import sys, time
import numpy as np
from euclid_polish.image import Image
from euclid_polish.image.tfio import write_images
from euclid_polish.instrument import EUCLID
from euclid_polish.training.pipelines import live_pipeline

class Slow:
    hr_crop_size, crops_per_field, scale = 8, 2, 2

    def crops(self, field):
        time.sleep(0.03)
        return np.zeros((2, 4, 4, 4), np.float32), np.zeros((2, 8, 8, 4), np.float32)

fields = [Image(np.zeros((16, 16, 4), np.float32), 0.05, EUCLID.band_names, True)] * 4
iterator = iter(live_pipeline(write_images(fields, "clean_train", records_dir=sys.argv[1]), 64, Slow()))
next(iterator)
print("done", flush=True)
""", str(tmp_path))


def test_a_script_that_holds_the_real_crops_can_exit():
    _check_exit("""
import numpy as np
from euclid_polish.training.equivariance import real_crop_dataset

tiles = np.zeros((2, 40, 40, 4), np.float32)
iterators = [iter(real_crop_dataset(tiles, crop=32, batch_size=4, seed=seed).prefetch(2)) for seed in range(4)]
for iterator in iterators:
    next(iterator)
print("done", flush=True)
""")


def test_a_forward_model_with_wrong_output_is_named():
    class NoRebin(SumAndNoise):
        def observe(self, scene, *, stars=None, rng=None):
            return Observation(lr=Image(scene.data, 0.10, EUCLID.band_names, False), truth=scene)

    with pytest.raises(ValueError, match="NoRebin.observe: hr has 32x32 pixels, but 2 times"):
        simulated(forward=NoRebin()).validation_dataset(batch_size=1)


@pytest.mark.parametrize(("scenes", "options", "error", "message"), [
    (7, {}, TypeError, r"scenes must have a draw\(rng=...\) method"),
    (SersicScenes, {}, TypeError, "must have a draw"),
    (np.zeros((16, 16, 4)), {}, ValueError, r"shape \(N, height, width, channels\), got \(16, 16, 4\)"),
    (np.zeros((3, 16, 16, 4)), {}, ValueError, "takes 3 of 3 fields"),
    (SCENES, {"forward": object()}, TypeError, "forward must be an ObservationModel"),
    (SCENES, {"workers": 0}, ValueError, "workers must be a whole number"),
    (SCENES, {"hr_crop": 15}, ValueError, "multiple of 2"),
])
def test_simulated_pairs_name_what_does_not_fit(scenes, options, error, message):
    with pytest.raises(error, match=message):
        simulated(scenes, **options)


def test_a_scene_smaller_than_the_crop_is_an_error_before_training():
    with pytest.raises(ValueError, match="32x32 HR pixels is smaller than the 64 pixel crop"):
        simulated(hr_crop=64).train_dataset(batch_size=2)


# --- RecordPairs ------------------------------------------------------------------------------------------


@pytest.fixture
def records(tmp_path):
    """Files of 6 training and 2 validation fields, and their arrays."""
    lr, hr = numbered_fields(8, size=16)
    paths = {}
    for split, part in (("train", slice(0, 6)), ("validate", slice(6, 8))):
        for kind, fields, scale in (("dirty", lr, 0.10), ("hr", hr, 0.05)):
            images = [Image(x, scale, EUCLID.band_names, kind == "hr") for x in fields[part]]
            paths[f"{kind}_{split}"] = write_images(images, f"{kind}_{split}", str(tmp_path))
    return paths, lr, hr


def test_record_pairs_train_on_aligned_crops(records):
    paths, _, _ = records
    data = RecordPairs(paths["dirty_train"], paths["hr_train"], hr_crop=8, target_fwhm_arcsec=0.0)
    first = batches(data.train_dataset(batch_size=4, seed=1), 5)
    for lr, hr in first:
        assert (lr.shape, hr.shape) == ((4, 4, 4, 4), (4, 8, 8, 4))
        np.testing.assert_array_equal(rebin(hr, 2), lr)
    assert fields_seen(first) == set(range(6))
    assert_same(first, batches(data.train_dataset(batch_size=4, seed=1), 5))
    assert not np.array_equal(first[0][1], batches(data.train_dataset(batch_size=4, seed=2), 1)[0][1])


def test_record_pairs_validate_on_all_whole_fields(records):
    paths, lr, hr = records
    data = RecordPairs(paths["dirty_train"], paths["hr_train"], hr_crop=8)
    (got_lr, got_hr), = batches(data.validation_dataset(batch_size=4))
    np.testing.assert_array_equal(got_lr, lr[6:])
    blurred = np.stack([blur_target_array(x, data.target_fwhm_arcsec) for x in hr[6:]])
    np.testing.assert_allclose(got_hr, blurred, rtol=1e-5)


def test_record_pairs_take_other_validation_files(records):
    paths, lr, _ = records
    data = RecordPairs(paths["dirty_validate"], paths["hr_validate"], hr_crop=8,
                       validation=(paths["dirty_train"], paths["hr_train"]))
    np.testing.assert_array_equal(batches(data.validation_dataset(batch_size=6))[0][0], lr[:6])


def test_record_pairs_check_the_files(records, tmp_path):
    paths, _, _ = records
    with pytest.raises(FileNotFoundError, match="nothing_train.tfrecord"):
        RecordPairs(tmp_path / "nothing_train.tfrecord", paths["hr_train"])
    with pytest.raises(ValueError, match="pass validation="):
        RecordPairs(paths["dirty_validate"], paths["hr_validate"], hr_crop=8)
    with pytest.raises(ValueError, match="hr_train.tfrecord and dirty_train.tfrecord: hr has 8x8 pixels"):
        RecordPairs(paths["hr_train"], paths["dirty_train"], hr_crop=8)
    with pytest.raises(ValueError, match="smaller than the 96 pixel crop"):
        RecordPairs(paths["dirty_train"], paths["hr_train"])
    with pytest.raises(ValueError, match="2 bands of Camera"):
        RecordPairs(paths["dirty_train"], paths["hr_train"], hr_crop=6, instrument=CAMERA)


# --- All sources ------------------------------------------------------------------------------------------


def test_record_pairs_compare_the_grid_that_the_records_state(records, tmp_path):
    paths, _, _ = records
    files = paths["dirty_train"], paths["hr_train"]
    wide = Instrument("Wide", tuple(Band.simple(name, 0.2, 0.2, 25.0, 100.0) for name in EUCLID.band_names),
                      lr_scale_arcsec=0.2, hr_scale_arcsec=0.1)
    with pytest.raises(ValueError, match="dirty_train.tfrecord has 0.1 arcsec per pixel, but Wide has 0.2"):
        RecordPairs(*files, hr_crop=8, instrument=wide)
    bands = tuple(Band.simple(f"b{i}", 0.1, 0.2, 25.0, 100.0) for i in range(4))
    with pytest.raises(ValueError, match="dirty_train.tfrecord has the bands VIS,Y_E,J_E,H_E, but Cam has b0,b1"):
        RecordPairs(*files, hr_crop=8, instrument=Instrument("Cam", bands, 0.1, 0.05))

    old = tmp_path / "old"
    old.mkdir()
    for path in paths.values():        # files of the first versions hold the pixels and their shape alone
        with tf.io.TFRecordWriter(str(old / os.path.basename(path))) as writer:
            for raw in tf.data.TFRecordDataset(str(path)):
                example = tf.train.Example.FromString(raw.numpy())
                del example.features.feature["band_names"], example.features.feature["pixel_scale"]
                writer.write(example.SerializeToString())
    RecordPairs(*(old / os.path.basename(path) for path in files), hr_crop=8, instrument=wide)


def test_every_source_describes_itself(records):
    paths, lr, hr = records
    sources = [
        (ArrayPairs(lr, hr, hr_crop=8), {"train_fields": 7, "validation_fields": 1, "hr_crop": 8}),
        (simulated(), {"validation_fields": 3, "crops_per_scene": 2, "target_fwhm_arcsec": 0.0}),
        (simulated(hr, hr_crop=8), {"scenes": "pool of 8 scenes"}),
        (RecordPairs(paths["dirty_train"], paths["hr_train"], hr_crop=8), {"lr_path": paths["dirty_train"]}),
    ]
    for data, expected in sources:
        assert isinstance(data, TrainingData)
        described = json.loads(json.dumps(data.describe()))
        assert expected.items() <= described.items()
        assert described["source"] == type(data).__name__
        assert (described["instrument"], described["scale"]) == ("Euclid", 2)
        assert repr(data).startswith(type(data).__name__)
        assert len(repr(data)) < 300


@pytest.mark.parametrize("make", [lambda: ArrayPairs(LR, HR, hr_crop=8), simulated])
def test_batch_size_must_be_positive(make):
    with pytest.raises(ValueError, match="batch_size must be a whole number of at least 1, got 0"):
        make().train_dataset(batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        make().validation_dataset(batch_size=0)
