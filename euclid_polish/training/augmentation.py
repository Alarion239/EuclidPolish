"""Per-band asinh stretch and random-crop augmentation for the training pipeline.

The stretches and the augmentations are TensorFlow graph functions; :func:`cut_random_pair` is the NumPy
version of the crop, for fields that are in memory.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import tensorflow as tf

from euclid_polish.instrument import EUCLID
from euclid_polish.training.target_blur import (
    target_kernel_radius_pixels,
    target_sigma_pixels,
    validate_target_fwhm_arcsec,
)

# ---------------------------------------------------------------------------
# Per-band asinh stretch
# ---------------------------------------------------------------------------

# Electrons per band, in channel order.
_BAND_KNEES_E = np.array([band.asinh_stretch_scale_e for band in EUCLID.bands], dtype=np.float32)


def _knee_of(x: tf.Tensor, knee: float | None) -> tf.Tensor:
    """``knee``, or the knee of every band of ``x``, its last axis."""
    if knee is not None:
        return tf.cast(knee, x.dtype)
    return tf.constant(_BAND_KNEES_E[:channel_count(x)])


def asinh_stretch(x: tf.Tensor, knee: float | None = None) -> tf.Tensor:
    """Return ``asinh(x / knee)`` of electrons, shape ``(..., C)``.

    Without ``knee``, every band has that of the configuration, 100 e- for Euclid.
    """
    return tf.asinh(x / _knee_of(x, knee))


def inverse_asinh_stretch(y: tf.Tensor, knee: float | None = None) -> tf.Tensor:
    """Undo :func:`asinh_stretch`."""
    return tf.sinh(y) * _knee_of(y, knee)


def blur_target_tf(
    x: tf.Tensor,
    fwhm_arcsec: float,
    *,
    pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec,
) -> tf.Tensor:
    """Apply the target Gaussian PSF to an ``(H, W, C)`` HR tensor.

    The kernel is depthwise and has a 7-sigma radius, so bands remain
    independent. Reflective padding keeps the operation equivalent to the
    NumPy target transform while the whole-field tensor is still available
    before random crops are selected.
    """
    fwhm = validate_target_fwhm_arcsec(fwhm_arcsec)
    if fwhm == 0.0:
        return x
    sigma = target_sigma_pixels(fwhm, pixel_scale_arcsec)
    radius = target_kernel_radius_pixels(fwhm, pixel_scale_arcsec)
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel_1d = np.exp(-0.5 * (coords / float(sigma)) ** 2)
    kernel_1d /= np.sum(kernel_1d)
    kernel_2d = np.outer(kernel_1d, kernel_1d).astype(np.float32)
    channels = x.shape[-1]
    if channels is None:
        raise ValueError("blur_target_tf requires a statically known channel count")
    kernel = np.repeat(kernel_2d[:, :, None, None], int(channels), axis=2)
    padded = tf.pad(
        tf.expand_dims(x, 0),
        [[0, 0], [radius, radius], [radius, radius], [0, 0]],
        mode="REFLECT",
    )
    blurred = tf.nn.depthwise_conv2d(
        padded, tf.constant(kernel), strides=[1, 1, 1, 1], padding="VALID",
    )
    return tf.ensure_shape(blurred[0], x.shape)


def asinh_stretch_multi_knee(x: tf.Tensor, knees: Sequence[float]) -> tf.Tensor:
    """``asinh(x / q)`` at every knee ``q``, concatenated knee-major on the
    channel axis: ``(..., C)`` → ``(..., len(knees)·C)``, channel ``k·C + c``
    being band ``c`` at knee ``k``.

    The input and the target of EuclidPOLISH: the low knees show faint structure, and at the high ones bright
    cores are nearly linear.
    """
    return tf.concat([tf.asinh(x / tf.cast(q, x.dtype)) for q in knees], axis=-1)


def channel_count(image: tf.Tensor) -> int:
    """Return the number of channels, the last axis, of a batch or an image.

    Raises
    ------
    ValueError
        If TensorFlow does not know it while it traces.
    """
    channels = image.shape[-1]
    if channels is None:
        raise ValueError(f"the number of channels must be known, got shape {image.shape}")
    return int(channels)


def stretch_pair(lr: tf.Tensor, hr: tf.Tensor, *, knee: float | None = None,
                 knees: Sequence[float] | None = None) -> tuple[tf.Tensor, tf.Tensor]:
    """Stretch an (LR, HR) pair at all ``knees``, as EuclidPOLISH trains, or at the one ``knee`` of POLISH
    (``None``: the default of the bands)."""
    if knees:
        return asinh_stretch_multi_knee(lr, knees), asinh_stretch_multi_knee(hr, knees)
    return asinh_stretch(lr, knee), asinh_stretch(hr, knee)


# ---------------------------------------------------------------------------
# Random crop augmentation
# ---------------------------------------------------------------------------

def random_dihedral(lr: tf.Tensor, hr: tf.Tensor, *, seed: tf.Tensor | None = None,
                    ) -> tuple[tf.Tensor, tf.Tensor]:
    """Apply the same random rotation by 90 degrees and flip to an aligned LR/HR pair.

    The 8 orientations are equally likely. The transformed pair is again an exact (observation, truth)
    pair, of a scene and a PSF transformed alike: ``flip(clean * PSF + n) = flip(clean) * flip(PSF) +
    flip(n)``. This fits training wherever the simulated PSF orientation is random too. Summing HR pixels
    into LR pixels commutes with these transforms, so the pair stays aligned for any scale.

    Parameters
    ----------
    lr : tf.Tensor, shape (h, h, C)
        Square LR patch with any number of channels.
    hr : tf.Tensor, shape (scale * h, scale * h, C)
        The HR patch of the same sky.
    seed : tf.Tensor, shape (2,), optional
        Seed of a stateless draw: the same seed gives the same transform in any thread. None draws from the
        global generator of TensorFlow.

    Returns
    -------
    lr, hr : tf.Tensor
        The transformed pair.
    """
    if seed is None:
        k = tf.random.uniform([], 0, 4, dtype=tf.int32)
        flip = tf.random.uniform([], 0, 2, dtype=tf.int32)
    else:
        orientation = tf.random.stateless_uniform([], seed, 0, 8, dtype=tf.int32)
        k, flip = tf.math.floormod(orientation, 4), orientation // 4
    lr = tf.image.rot90(lr, k)
    hr = tf.image.rot90(hr, k)
    lr = tf.cond(flip > 0, lambda: tf.image.flip_left_right(lr), lambda: lr)
    hr = tf.cond(flip > 0, lambda: tf.image.flip_left_right(hr), lambda: hr)
    return lr, hr


def random_crop(
    lr: tf.Tensor, hr: tf.Tensor, hr_patch_size: int, scale: int, *, seed: tf.Tensor | None = None,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Cut a random square patch of the same sky from an aligned LR/HR pair.

    Parameters
    ----------
    lr : tf.Tensor, shape (h, w, C)
        LR field with any number of channels.
    hr : tf.Tensor, shape (scale * h, scale * w, C)
        HR field.
    hr_patch_size : int, HR pixels
        Side of the HR patch, a multiple of ``scale``.
    scale : int
        HR pixels along the side of one LR pixel. The patch starts on an LR pixel border.
    seed : tf.Tensor, shape (2,), optional
        Seed of a stateless draw: the same seed gives the same patch in any thread. None draws from the
        global generator of TensorFlow.

    Returns
    -------
    lr : tf.Tensor, shape (hr_patch_size // scale, hr_patch_size // scale, C)
    hr : tf.Tensor, shape (hr_patch_size, hr_patch_size, C)
    """
    lr_patch_size = hr_patch_size // scale
    last = (tf.shape(hr)[:2] - hr_patch_size) // scale     # last LR pixel a patch can start on
    if seed is None:
        # Draws an HR offset and rounds it down, which favors the last position less than the others.
        # Runs that use the global generator depend on this draw.
        row = tf.random.uniform([], 0, last[0] * scale + 1, dtype=tf.int32) // scale
        col = tf.random.uniform([], 0, last[1] * scale + 1, dtype=tf.int32) // scale
    else:
        draws = tf.random.stateless_uniform(
            [2], seed, None, None, dtype=tf.int32)  # pyright: ignore[reportArgumentType]  # None: every integer
        row, col = tf.unstack(tf.math.floormod(draws, last + 1))
    lr = lr[row: row + lr_patch_size, col: col + lr_patch_size, :]
    top, left = row * scale, col * scale
    hr = hr[top: top + hr_patch_size, left: left + hr_patch_size, :]
    return lr, hr


def cut_random_pair(
    lr: np.ndarray, hr: np.ndarray, hr_patch_size: int, scale: int, rng: np.random.Generator, *,
    dihedral: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`random_crop` and, if asked, :func:`random_dihedral` for NumPy arrays.

    Only the patch is copied, so a field of any size costs the same.

    Parameters
    ----------
    lr : ndarray, shape (h, w, C)
        LR field with any number of channels.
    hr : ndarray, shape (scale * h, scale * w, C)
        HR field.
    hr_patch_size : int, HR pixels
        Side of the HR patch, a multiple of ``scale``.
    scale : int
        HR pixels along the side of one LR pixel.
    rng : numpy.random.Generator
        Source of the position and the orientation.
    dihedral : bool
        Also rotate by a random multiple of 90 degrees and flip at random.

    Returns
    -------
    lr : ndarray, shape (hr_patch_size // scale, hr_patch_size // scale, C), float32
    hr : ndarray, shape (hr_patch_size, hr_patch_size, C), float32
        Copies; the fields are not touched.

    Raises
    ------
    ValueError
        If the field is smaller than the patch.
    """
    size = hr_patch_size // scale
    if min(lr.shape[:2]) < size:
        raise ValueError(f"a field of {hr.shape[0]}x{hr.shape[1]} HR pixels is smaller than the "
                         f"{hr_patch_size} pixel crop")
    row = int(rng.integers(lr.shape[0] - size + 1))
    col = int(rng.integers(lr.shape[1] - size + 1))
    top, left = row * scale, col * scale
    lr_patch = lr[row:row + size, col:col + size]
    hr_patch = hr[top:top + hr_patch_size, left:left + hr_patch_size]
    if dihedral:
        turns, flip = divmod(int(rng.integers(8)), 2)
        lr_patch, hr_patch = np.rot90(lr_patch, turns), np.rot90(hr_patch, turns)
        if flip:
            lr_patch, hr_patch = lr_patch[:, ::-1], hr_patch[:, ::-1]
    return np.array(lr_patch, np.float32, order="C"), np.array(hr_patch, np.float32, order="C")
