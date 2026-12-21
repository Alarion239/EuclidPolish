"""The ``tf.data`` pipelines of the TFRecord files that the generation step writes.

:func:`record_pipeline` reads finished (LR, HR) fields. :func:`live_pipeline` reads clean HR fields and
observes them anew on every visit. Other sources of examples are a
:class:`~euclid_polish.training.data.TrainingData`.

The parallel maps draw from stateful TensorFlow generators in the order the threads arrive, so the seed fixes
the shuffle, but not which random crop goes with which field.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import tensorflow as tf

from euclid_polish.image.tfio import parse_example
from euclid_polish.instrument import EUCLID
from euclid_polish.training.augmentation import random_crop, random_dihedral
from euclid_polish.training.data import DEFAULT_HR_CROP_SIZE, TRAIN_PREFETCH_BATCHES, read_record_pairs
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.python_calls import PYTHON_CALLS
from euclid_polish.training.settings import SceneSettings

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
    target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec,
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
        ``DEFAULT_HR_CROP_SIZE`` HR pixels. False for validation: the whole fields, once.
    target_fwhm_arcsec : float, arcsec
        FWHM of the Gaussian that smooths the HR fields.

    Returns
    -------
    tf.data.Dataset of (lr, hr), shapes (B, h, w, K*C) and (B, scale*h, scale*w, K*C)
        ``K`` stretched copies of the ``C`` bands.
    """
    pairs = read_record_pairs(lr_path, hr_path, target_fwhm_arcsec=target_fwhm_arcsec)

    def training_crop(lr: tf.Tensor, hr: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        lr, hr = random_crop(lr, hr, DEFAULT_HR_CROP_SIZE, scale)
        lr, hr = random_dihedral(lr, hr)
        return stretch(lr, hr)

    if augment:
        pairs = (pairs.shuffle(_PAIR_SHUFFLE)
                 .map(training_crop, num_parallel_calls=tf.data.AUTOTUNE)
                 .repeat())
    else:
        pairs = pairs.map(stretch, num_parallel_calls=tf.data.AUTOTUNE)
    return pairs.batch(batch_size).prefetch(TRAIN_PREFETCH_BATCHES)


def live_pipeline(
    clean_path: str,
    batch_size: int,
    forward: OnTheFlyForward,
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

    Returns
    -------
    tf.data.Dataset of (lr, hr), shapes (B, c / scale, c / scale, C) and (B, c, c, C), electrons
        ``c`` is ``forward.hr_crop_size``.
    """
    side, crops = forward.hr_crop_size, forward.crops_per_field
    lr_side = side // forward.scale

    def run(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with PYTHON_CALLS:
            return forward.crops(field)

    def observe(field: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        lr, hr = tf.numpy_function(run, [field], [tf.float32, tf.float32])
        lr.set_shape((crops, lr_side, lr_side, len(EUCLID.bands)))
        hr.set_shape((crops, side, side, len(EUCLID.bands)))
        return lr, hr

    fields = tf.data.TFRecordDataset(clean_path).map(
        lambda raw: parse_example(raw, len(EUCLID.bands)), num_parallel_calls=tf.data.AUTOTUNE)
    # The second shuffle holds the crops of at least 16 fields, so that a batch mixes exposures.
    return (fields
            .shuffle(_FIELD_SHUFFLE)
            .map(observe, num_parallel_calls=tf.data.AUTOTUNE)
            .unbatch()
            .shuffle(max(256, 4 * batch_size, 16 * crops))
            .map(random_dihedral, num_parallel_calls=tf.data.AUTOTUNE)
            .repeat()
            .batch(batch_size)
            .prefetch(TRAIN_PREFETCH_BATCHES))
