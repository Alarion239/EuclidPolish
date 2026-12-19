"""Crops and dihedral transforms keep an (LR, HR) pair on the same sky."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.training.augmentation import cut_random_pair, random_crop, random_dihedral


def rebin(hr: np.ndarray, scale: int) -> np.ndarray:
    h, w, c = hr.shape
    return hr.reshape(h // scale, scale, w // scale, scale, c).sum(axis=(1, 3))


def coordinate_pair(scale: int, channels: int, shape: tuple[int, int] = (9, 12)) -> tuple[np.ndarray, np.ndarray]:
    """HR pixels that number themselves, and the LR image they sum to. All sums are exact in float32."""
    height, width = shape[0] * scale, shape[1] * scale
    hr = np.arange(height * width * channels, dtype=np.float32).reshape(height, width, channels)
    return rebin(hr, scale), hr


def cut_with_tf(lr, hr, size, scale, number):
    seeds = tf.unstack(tf.random.split(tf.constant([7, number], tf.int64), 2))
    lr, hr = random_crop(tf.constant(lr), tf.constant(hr), size, scale, seed=seeds[0])
    return tuple(x.numpy() for x in random_dihedral(lr, hr, seed=seeds[1]))


def cut_with_tf_global(lr, hr, size, scale, number):
    return tuple(x.numpy() for x in random_dihedral(
        *random_crop(tf.constant(lr), tf.constant(hr), size, scale)))


def cut_with_numpy(lr, hr, size, scale, number):
    return cut_random_pair(lr, hr, size, scale, np.random.default_rng(number), dihedral=True)


@pytest.mark.parametrize("cut", [cut_with_tf, cut_with_tf_global, cut_with_numpy])
@pytest.mark.parametrize(("scale", "channels"), [(1, 1), (2, 4), (3, 6), (4, 2)])
def test_lr_and_hr_stay_aligned_for_any_scale_and_channel_count(cut, scale, channels):
    lr, hr = coordinate_pair(scale, channels)
    for number in range(16):
        lr_patch, hr_patch = cut(lr, hr, 5 * scale, scale, number)
        assert lr_patch.shape == (5, 5, channels)
        assert hr_patch.shape == (5 * scale, 5 * scale, channels)
        np.testing.assert_array_equal(rebin(hr_patch, scale), lr_patch)


@pytest.mark.parametrize("cut", [cut_with_tf, cut_with_numpy])
def test_every_position_and_orientation_occurs(cut):
    lr, hr = coordinate_pair(2, 1, shape=(5, 6))
    patches = [cut(lr, hr, 8, 2, number)[0][..., 0] for number in range(400)]
    assert len({patch.min() for patch in patches}) == 2 * 3
    assert len({(np.sign(p[0, 1] - p[0, 0]), np.sign(p[1, 0] - p[0, 0]), abs(p[0, 1] - p[0, 0]) < 9)
                for p in patches}) == 8


@pytest.mark.parametrize("cut", [cut_with_tf, cut_with_numpy])
def test_the_same_seed_gives_the_same_patch(cut):
    lr, hr = coordinate_pair(2, 4)
    tf.random.set_seed(1)
    first = cut(lr, hr, 8, 2, number=3)
    tf.random.set_seed(2)
    np.testing.assert_array_equal(cut(lr, hr, 8, 2, number=3)[1], first[1])


def test_the_positions_are_equally_likely():
    lr, hr = coordinate_pair(2, 1, shape=(5, 5))
    corners = [cut_random_pair(lr, hr, 8, 2, np.random.default_rng(n), dihedral=False)[0][0, 0, 0]
               for n in range(800)]
    _, counts = np.unique(corners, return_counts=True)
    assert len(counts) == 4
    assert counts.min() > 150


def test_the_numpy_patch_is_a_copy():
    lr, hr = coordinate_pair(2, 4)
    lr_patch, hr_patch = cut_random_pair(lr, hr, 8, 2, np.random.default_rng(0), dihedral=False)
    assert not np.shares_memory(lr_patch, lr)
    assert not np.shares_memory(hr_patch, hr)
    assert lr_patch.dtype == hr_patch.dtype == np.float32


def test_a_field_smaller_than_the_patch_is_an_error():
    lr, hr = coordinate_pair(2, 4)
    with pytest.raises(ValueError, match="18x24 HR pixels is smaller than the 20 pixel crop"):
        cut_random_pair(lr, hr, 20, 2, np.random.default_rng(0), dihedral=False)
