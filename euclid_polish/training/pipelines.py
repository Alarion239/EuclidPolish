"""The ``tf.data`` pipelines of the TFRecord files that the generation step writes.

:func:`record_pipeline` reads finished (LR, HR) fields. :func:`live_pipeline` reads clean HR fields and
observes them anew on every visit. Other sources of examples are a
:class:`~euclid_polish.training.data.TrainingData`.

The parallel maps draw from stateful TensorFlow generators in the order the threads arrive, so the seed fixes
the shuffle and the kept fields, but not which random crop goes with which field.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image.tfio import parse_example
from euclid_polish.training.augmentation import (
    _augment_multiband,
    add_lr_noise,
    blur_target_tf,
    random_dihedral,
)
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.target_blur import validate_target_fwhm_arcsec

#: ``(lr, hr) -> (lr, hr)``, from electrons to the stretched values the network reads and is scored on.
PairStretch = Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]]

#: Fields held for shuffling: finished pairs, and clean fields that still go through the forward model.
_PAIR_SHUFFLE = 200
_FIELD_SHUFFLE = 32


def record_pipeline(
    lr_path: str,
    hr_path: str,
    batch_size: int,
    *,
    stretch: PairStretch,
    scale: int = 2,
    augment: bool = True,
    noise_aug_rn: float = 0.0,
    bootstrap_keep: float | None = None,
    bootstrap_seed: int = 0,
    target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
) -> tf.data.Dataset:
    """Stretched batches from a file of LR fields and a file of HR fields.

    Parameters
    ----------
    lr_path, hr_path : str
        TFRecord files with the same fields in the same order, in electrons.
    batch_size : int
        Pairs per batch.
    stretch : callable
        Applied after the crop: it works pixel by pixel, so the result is the same as before it, for far
        fewer pixels.
    scale : int
        HR pixels along the side of an LR pixel.
    augment : bool
        True for training: an endless, shuffled stream of randomly flipped and rotated crops of
        ``Config.DEFAULT_HR_CROP_SIZE`` HR pixels. False for validation: the whole fields, once.
    noise_aug_rn : float
        Extra Gaussian noise on the LR crops, in units of the read noise of each band.
    bootstrap_keep : float, optional
        Train on this fraction of the fields. The choice depends on ``bootstrap_seed`` and the position of
        a field in the file only, so it is the same in every epoch and after a resume.
    bootstrap_seed : int
        Seed of that choice.
    target_fwhm_arcsec : float, arcsec
        FWHM of the Gaussian that smooths the HR fields.

    Returns
    -------
    tf.data.Dataset of (lr, hr), shapes (B, h, w, K*C) and (B, scale*h, scale*w, K*C)
        ``K`` stretched copies of the ``C`` bands.
    """
    target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)

    def parse_hr(raw: tf.Tensor) -> tf.Tensor:
        return blur_target_tf(parse_example(raw, Config.NUM_HR_CHANNELS), target_fwhm)

    lr_fields = tf.data.TFRecordDataset(lr_path).map(
        lambda raw: parse_example(raw, Config.NUM_LR_CHANNELS), num_parallel_calls=tf.data.AUTOTUNE)
    hr_fields = tf.data.TFRecordDataset(hr_path).map(parse_hr, num_parallel_calls=tf.data.AUTOTUNE)
    pairs = tf.data.Dataset.zip((lr_fields, hr_fields))

    def training_crop(lr: tf.Tensor, hr: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        lr, hr = _augment_multiband(lr, hr, Config.DEFAULT_HR_CROP_SIZE, scale)
        lr, hr = random_dihedral(lr, hr)
        return stretch(add_lr_noise(lr, float(noise_aug_rn)), hr)

    if augment:
        pairs = _keep_fields(pairs, bootstrap_keep, bootstrap_seed)
        pairs = (pairs.shuffle(_PAIR_SHUFFLE)
                 .map(training_crop, num_parallel_calls=tf.data.AUTOTUNE)
                 .repeat())
    else:
        pairs = pairs.map(stretch, num_parallel_calls=tf.data.AUTOTUNE)
    return pairs.batch(batch_size).prefetch(Config.TRAIN_PREFETCH_BATCHES)


def live_pipeline(
    clean_path: str,
    batch_size: int,
    forward: OnTheFlyForward,
    *,
    noise_aug_rn: float = 0.0,
    bootstrap_keep: float | None = None,
    bootstrap_seed: int = 0,
) -> tf.data.Dataset:
    """Endless batches, in electrons, of clean fields observed by ``forward``.

    Every visit of a field draws a new PSF and new noise for the whole field and then cuts
    ``forward.crops_per_field`` crops, so a bright star outside a crop scatters light into it as in a real
    exposure. The crops of one visit share that exposure. The batches are not stretched: the trainer does it
    on the device, which saves the CPUs the work and the copy of one image per knee.

    Parameters
    ----------
    clean_path : str
        TFRecord file of clean HR fields, in electrons.
    batch_size : int
        Crops per batch.
    forward : OnTheFlyForward
        Makes the crops of a field.
    noise_aug_rn, bootstrap_keep, bootstrap_seed
        As for :func:`record_pipeline`.

    Returns
    -------
    tf.data.Dataset of (lr, hr), shapes (B, c / scale, c / scale, C) and (B, c, c, C), electrons
        ``c`` is ``forward.hr_crop_size``.
    """
    side, crops = forward.hr_crop_size, forward.crops_per_field
    lr_side = side // forward.scale

    def observe(field: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        lr, hr = tf.numpy_function(forward.crops, [field], [tf.float32, tf.float32])
        lr.set_shape((crops, lr_side, lr_side, Config.NUM_LR_CHANNELS))
        hr.set_shape((crops, side, side, Config.NUM_HR_CHANNELS))
        return lr, hr

    def augment(lr: tf.Tensor, hr: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        lr, hr = random_dihedral(lr, hr)
        return add_lr_noise(lr, float(noise_aug_rn)), hr

    fields = tf.data.TFRecordDataset(clean_path).map(
        lambda raw: parse_example(raw, Config.NUM_HR_CHANNELS), num_parallel_calls=tf.data.AUTOTUNE)
    # The second shuffle holds the crops of at least 16 fields, so that a batch mixes exposures.
    return (_keep_fields(fields, bootstrap_keep, bootstrap_seed)
            .shuffle(_FIELD_SHUFFLE)
            .map(observe, num_parallel_calls=tf.data.AUTOTUNE)
            .unbatch()
            .shuffle(max(256, 4 * batch_size, 16 * crops))
            .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
            .repeat()
            .batch(batch_size)
            .prefetch(Config.TRAIN_PREFETCH_BATCHES))


def _keep_fields(fields: tf.data.Dataset, keep: float | None, seed: int) -> tf.data.Dataset:
    """Keep the fraction ``keep`` of the fields, chosen by ``seed`` and the number of the field."""
    if keep is None or not 0.0 < float(keep) < 1.0:
        return fields
    fraction = float(keep)
    key = int(seed) & 0x7FFFFFFF            # a stateless seed is a 32-bit integer

    def kept(number: tf.Tensor, _field: Any) -> tf.Tensor:
        draw = tf.random.stateless_uniform(
            [], seed=tf.stack([tf.constant(key, tf.int32), tf.cast(number, tf.int32)]))
        return draw < fraction

    return (fields.enumerate()
            .filter(cast(Callable[..., tf.Tensor], kept))
            .map(lambda _number, field: field))
