"""Reconstruction losses: one per kind of network.

Every loss is a function ``loss(sr, hr) -> scalar`` of two batches ``(B, H, W, C)``. POLISH trains with the
mean absolute or the root mean square error of its stretched image. EuclidPOLISH trains with the root mean
square error of every band at every knee, combined with equal weight. :func:`reconstruction_loss` builds
either; the other functions here are its parts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import tensorflow as tf

from euclid_polish.training.augmentation import asinh_stretch_multi_knee, channel_count
from euclid_polish.training.kinds import EUCLID_POLISH, ONE_BELOW_FLOOR, POLISH, loss_for

LossFunction = Callable[[tf.Tensor, tf.Tensor], tf.Tensor]


def l1_loss(a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
    """Return the mean absolute error."""
    return tf.reduce_mean(tf.abs(a - b))


def l2_loss(a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
    """Return the root mean square error.

    The root keeps the units of the residual, so the learning rate, the clipping and the spike guard fit both
    losses.
    """
    mean = tf.reduce_mean(tf.abs(a - b) ** 2)
    # The root has an infinite slope at 0, so an exact match would have a NaN gradient. The two ``where`` give
    # it a zero gradient and leave every other value and gradient as they are.
    positive = mean > 0
    safe = tf.where(positive, mean, tf.ones_like(mean))
    return tf.where(positive, safe ** 0.5, tf.zeros_like(mean))


_LOSSES: dict[str, LossFunction] = {"l1": l1_loss, "l2": l2_loss}


# An image "at several knees" has the stretched copies one after the other on the channel axis: channel
# ``k * n_bands + c`` is band ``c`` at knee ``k``.

def channel_balanced_loss(a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
    """Return the geometric mean, over the channels, of the root mean square error of each channel.

    Minimizing it maximizes the mean PSNR over all bands and knees. It is learned uncertainty weighting
    (Kendall, Gal & Cipolla 2018) without its parameters, whose weights converge to 1 / loss. One loss over
    all channels would be dominated by those with the largest stretched residuals: the smallest knees by
    orders of magnitude, and VIS among the bands. The units are those of the loss of one channel.
    """
    per_channel = tf.stack([
        l2_loss(a[..., i:i + 1], b[..., i:i + 1])  # pyright: ignore[reportArgumentType]  # no "..." in the stub
        for i in range(channel_count(a))])
    return tf.exp(tf.reduce_mean(tf.math.log(tf.maximum(per_channel, 1e-12))))


def knee_floored_loss(loss: LossFunction, knees: Sequence[float], floor_e: Sequence[float],
                      n_bands: int) -> LossFunction:
    """Return ``loss`` on ``asinh((x + floor) / knee)`` at every knee, for an output in electrons.

    Well below the floor this stretch is linear, so small knees do not reward structure below the noise.
    The floor is added to prediction and target alike, so a right prediction keeps a loss of 0.

    Parameters
    ----------
    loss : callable
    knees : sequence of float
        Electrons. Knees of the target, whose electrons are recovered from them.
    floor_e : sequence of float
        Electrons per HR pixel, one value per band.
    n_bands : int
    """
    floor = [float(v) for v in floor_e]
    if len(floor) != int(n_bands):
        raise ValueError(f"floor_e needs one value per band ({n_bands}), got {floor}")
    if min(floor) < 0.0:
        raise ValueError(f"floor_e must be non-negative, got {floor}")
    floor_t = tf.constant(floor, tf.float32)

    def _loss(sr, hr):
        f = tf.cast(floor_t, sr.dtype)
        pred, target = [], []
        for j, q in enumerate(knees):
            k = tf.cast(float(q), sr.dtype)
            hr_e = k * tf.sinh(hr[..., j * n_bands:(j + 1) * n_bands])
            target.append(tf.asinh((hr_e + f) / k))
            pred.append(tf.asinh((sr + f) / k))
        return loss(tf.concat(pred, axis=-1), tf.concat(target, axis=-1))
    return _loss


def knee_stretched_loss(loss: LossFunction, knees: Sequence[float]) -> LossFunction:
    """Return ``loss`` for an output in electrons and a target stretched at all ``knees``.

    The output is stretched at every knee before the two are compared.
    """
    def _loss(sr, hr):
        return loss(asinh_stretch_multi_knee(sr, knees), hr)
    return _loss


def scored_knees(knees: Sequence[float], floor_e: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    """Return, for every band, the knees whose error images differ under :func:`knee_floored_loss`.

    Below the floor the stretch is linear, so every knee there has the same error image but for a factor. Of
    those knees the largest stays, next to every knee above the floor.

    Parameters
    ----------
    knees : sequence of float
        Electrons.
    floor_e : sequence of float
        Electrons per HR pixel, one value per band.

    Returns
    -------
    tuple of tuple of float
        One tuple per band.
    """
    lowest = [max((knee for knee in knees if knee < floor), default=0.0) for floor in floor_e]
    return tuple(tuple(knee for knee in knees if knee >= low) for low in lowest)


def _at_scored_knees(loss: LossFunction, knees: Sequence[float], floor_e: Sequence[float]) -> LossFunction:
    """Return ``loss`` of the channels of :func:`scored_knees` only, out of two images at all ``knees``."""
    per_band = scored_knees(knees, floor_e)
    channels = [j * len(per_band) + band for j, knee in enumerate(knees)
                for band, scored in enumerate(per_band) if knee in scored]

    def _loss(sr, hr):
        return loss(tf.gather(sr, channels, axis=-1), tf.gather(hr, channels, axis=-1))
    return _loss


def reconstruction_loss(name: str = "l1", *, n_bands: int, knees: Sequence[float] | None = None,
                        floor_e: Sequence[float] | None = None,
                        scored: str | None = None) -> LossFunction:
    """Build the loss of a network, which compares its output with the target as the network is stretched.

    Parameters
    ----------
    name : {"l1", "l2"}
        Loss of POLISH. EuclidPOLISH has one loss and takes ``"l2"`` only.
    n_bands : int
        Bands of the output.
    knees : sequence of float, optional
        Electrons. The input knees of EuclidPOLISH, whose output is in electrons. None for POLISH.
    floor_e : sequence of float, optional
        Electrons per HR pixel, one value per band: the floor inside the stretch of EuclidPOLISH
        (:func:`knee_floored_loss`).
    scored : {"one_below_floor"}, optional
        Score EuclidPOLISH, in every band, at one of the knees below ``floor_e`` and at every knee above it
        (:func:`scored_knees`). None: at all ``knees``. The loss is the geometric mean over the scored
        channels, so fewer of them also give a smaller gradient.

    Returns
    -------
    callable
        ``loss(sr, hr) -> scalar``.

    Raises
    ------
    ValueError
        If the network has no such loss, or if ``scored`` is another word or comes without ``floor_e``.
    """
    name = loss_for(EUCLID_POLISH if knees else POLISH, name)
    if scored not in (None, ONE_BELOW_FLOOR):
        raise ValueError(f"scored_knees must be {ONE_BELOW_FLOOR!r} or None, got {scored!r}")
    if not knees:
        if floor_e or scored:
            raise ValueError("floor_e and scored_knees need the knees of a network that outputs electrons")
        return _LOSSES[name]
    if floor_e:
        balanced = channel_balanced_loss
        if scored:
            balanced = _at_scored_knees(balanced, knees, floor_e)
        return knee_floored_loss(balanced, knees, floor_e, n_bands)
    if scored:
        raise ValueError(f"scored_knees={scored!r} needs floor_e, the noise floor of the loss (loss_floor)")
    return knee_stretched_loss(channel_balanced_loss, knees)
