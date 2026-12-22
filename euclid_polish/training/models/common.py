"""Validation metrics, and the upsampling step of the network."""

import math
from collections.abc import Callable, Sequence

import tensorflow as tf
from tf_keras.initializers import GlorotUniform, Initializer

from euclid_polish.instrument import EUCLID, PSNR_PEAK_E, PSNR_PEAK_STRETCHED
from euclid_polish.training.augmentation import asinh_stretch_multi_knee

# Peaks of the PSNR: a star of magnitude 17 in electrons, and stretched at the default knee.
_PSNR_PEAK_STRETCHED = tf.constant(PSNR_PEAK_STRETCHED, dtype=tf.float32)
_PSNR_PEAK_E = tf.constant(PSNR_PEAK_E, dtype=tf.float32)
_LN10 = tf.constant(math.log(10.0), dtype=tf.float32)

#: Limit of a stretched value before the inverse stretch, so that a runaway output cannot overflow:
#: sinh(20) times a knee of 100 e- is about 2.4e10 e-.
SINH_STRETCH_CLIP = 20.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _to_electrons(stretched: tf.Tensor, knee: float) -> tf.Tensor:
    """Undo the stretch at ``knee`` electrons, clipped so that the result is finite."""
    clip = SINH_STRETCH_CLIP
    return tf.sinh(tf.clip_by_value(stretched, -clip, clip)) * tf.constant(knee, dtype=tf.float32)


def _psnr(mse: tf.Tensor, peak: tf.Tensor, smallest_mse: float) -> tf.Tensor:
    """PSNR in dB of mean squared errors."""
    return 10.0 * tf.math.log(peak ** 2 / tf.maximum(mse, smallest_mse)) / _LN10


def evaluate(model: tf.keras.Model, dataset: tf.data.Dataset, knees: Sequence[float] | None = None,
             knee: float | None = None,
             observe: Callable[[tf.Tensor, tf.Tensor], object] | None = None) -> dict[str, tf.Tensor]:
    """Return the validation metrics of a network.

    Parameters
    ----------
    model : tf.keras.Model
    dataset : tf.data.Dataset of (lr, hr)
        Finite batches, stretched as the network was trained.
    knees : sequence of float, optional
        Electrons. The input knees of EuclidPOLISH, which returns electrons and has more metrics, see
        :func:`_evaluate_multi_knee`.
    knee : float, optional
        Electrons. The knee of POLISH. Default: 100 e-.
    observe : callable, optional
        Called with the output of the network and the target of every batch, for metrics of the caller.

    Returns
    -------
    dict of str to tf.Tensor
        Means over the images, so every image counts once whatever the size of its batch:

        * ``psnr_stretched`` picks the best checkpoint of a run with ``checkpoint_metric="psnr"``. The mean
          squared error of all pixels and bands is compared with one peak, whatever ``knee`` is. It thus ranks
          the checkpoints of one network, not networks with different knees.
        * ``psnr_raw`` is the same in electrons, and does compare networks.
        * ``mae_stretched`` is the mean absolute error.
        * ``psnr_band_stretched`` ``(C,)`` shows the bands by themselves.
    """
    if knees:
        return _evaluate_multi_knee(model, dataset, knees, observe)
    knee = EUCLID["VIS"].asinh_stretch_scale_e if knee is None else knee
    stretched, raw, errors, per_band = [], [], [], []
    for lr, hr in dataset:
        sr = model(lr)
        if observe is not None:
            observe(sr, hr)
        stretched.append(tf.image.psnr(hr, sr, max_val=_PSNR_PEAK_STRETCHED))
        errors.append(tf.reduce_mean(tf.abs(hr - sr)))
        per_band.append(_psnr(tf.reduce_mean(tf.square(hr - sr), axis=[1, 2]), _PSNR_PEAK_STRETCHED, 1e-12))
        raw.append(tf.image.psnr(_to_electrons(hr, knee), _to_electrons(sr, knee), max_val=_PSNR_PEAK_E))
    return {
        "psnr_stretched": tf.reduce_mean(tf.concat(stretched, axis=0)),
        "psnr_raw": tf.reduce_mean(tf.concat(raw, axis=0)),
        "mae_stretched": tf.reduce_mean(errors),
        "psnr_band_stretched": tf.reduce_mean(tf.concat(per_band, axis=0), axis=0),
    }


def _evaluate_multi_knee(model: tf.keras.Model, dataset: tf.data.Dataset,
                         knees: Sequence[float],
                         observe: Callable[[tf.Tensor, tf.Tensor], object] | None) -> dict[str, tf.Tensor]:
    """Validation metrics of EuclidPOLISH.

    The output, in electrons, is stretched at every knee, and every channel (band x knee) is scored on its
    own, against the stretched peak of its knee, ``asinh(PSNR_PEAK_E / knee)``. One shared peak or a pooled
    MSE would let the low knees and VIS, whose stretched errors are largest, decide every comparison.

    * ``psnr_stretched``, which picks the best checkpoint of a run with ``checkpoint_metric="psnr"``, is the
      mean PSNR over all channels. The loss maximizes it. With log-spaced knees it is close to the
      knee-integrated PSNR.
    * ``psnr_knee`` ``(K,)`` and ``psnr_band_stretched`` ``(C,)`` average over the bands and over the knees.
    * ``psnr_raw`` is in electrons, which the target has at the knee nearest 100 e-.
    * ``mae_stretched``, which picks the checkpoint of the loss track, is the mean absolute error over all
      channels.
    """
    n_knees = len(knees)
    peaks = tf.constant([math.asinh(PSNR_PEAK_E / knee) for knee in knees], dtype=tf.float32)
    nearest = min(range(n_knees), key=lambda i: abs(math.log(knees[i] / EUCLID["VIS"].asinh_stretch_scale_e)))
    channels, errors, raw = [], [], []
    for lr, hr in dataset:
        output = model(lr)
        if observe is not None:
            observe(output, hr)
        sr = asinh_stretch_multi_knee(output, knees)
        n_bands = int(hr.shape[-1]) // n_knees
        batch, height, width, _ = tf.unstack(tf.shape(hr))
        squares = tf.reshape(tf.square(hr - sr), [batch, height, width, n_knees, n_bands])
        channels.append(_psnr(tf.reduce_mean(squares, axis=[1, 2]), peaks[None, :, None], 1e-30))
        errors.append(tf.reduce_mean(tf.abs(hr - sr)))
        hr_e, sr_e = (_to_electrons(tf.split(x, n_knees, axis=-1)[nearest], knees[nearest]) for x in (hr, sr))
        raw.append(tf.image.psnr(hr_e, sr_e, max_val=_PSNR_PEAK_E))
    per_channel = tf.reduce_mean(tf.concat(channels, axis=0), axis=0)     # (knees, bands)
    return {
        "psnr_stretched": tf.reduce_mean(per_channel),
        "psnr_knee": tf.reduce_mean(per_channel, axis=1),
        "psnr_raw": tf.reduce_mean(tf.concat(raw, axis=0)),
        "mae_stretched": tf.reduce_mean(errors),
        "psnr_band_stretched": tf.reduce_mean(per_channel, axis=0),
    }


# ---------------------------------------------------------------------------
# Sub-pixel upsampling
# ---------------------------------------------------------------------------

def pixel_shuffle(scale):
    """Return the function that turns ``scale**2 * C`` channels into ``C`` channels on a finer grid."""
    if scale == 1:      # which depth_to_space refuses
        return tf.identity
    return lambda x: tf.nn.depth_to_space(x, scale)


class ICNR(Initializer):
    """Start of a convolution that feeds a pixel shuffle (ICNR, Aitken et al. 2017).

    The shuffle turns ``scale**2`` channels into one block of output pixels. Independent random filters give
    them uncorrelated values, a checkerboard that training then has to unlearn. Here the filters of a block
    start as copies of one, so the upsampling starts as a nearest-neighbor resize. Only the start differs, so
    the checkpoints are the same.

    Parameters
    ----------
    scale : int
        Upsampling factor. 1 gives ``base``.
    base : Initializer, optional
        Draws the filters. Default: Glorot, as a convolution has.
    """

    def __init__(self, scale, base=None):
        self.scale = int(scale)
        self.base = base if base is not None else GlorotUniform()

    def __call__(self, shape, dtype=None, **kwargs):
        del kwargs
        scale2 = self.scale * self.scale
        out = int(shape[-1])
        if out % scale2 != 0:
            raise ValueError(
                f"ICNR: output channels {out} not divisible by scale² "
                f"({self.scale}² = {scale2})")
        sub_shape = list(shape[:-1]) + [out // scale2]
        sub = self.base(sub_shape, dtype=dtype)          # [kh, kw, in, C_out]
        # depth_to_space takes the pixels of output channel c from the channels c, C_out + c, 2 C_out + c, ...
        return tf.tile(sub, [1, 1, 1, scale2])

    def get_config(self):
        return {"scale": self.scale,
                "base": tf.keras.initializers.serialize(self.base)}
