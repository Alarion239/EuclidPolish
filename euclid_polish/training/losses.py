"""Reconstruction losses: p-norms, mean squared error, reverse Huber, and their use over several knees.

Every loss is a function ``loss(sr, hr) -> scalar`` of two batches ``(B, H, W, C)``.

* ``lp_loss("lp")`` is the p-norm ``(mean |a - b|^p)^(1/p)``. The root keeps every ``p`` in the units of the
  residual, so the learning rate, the gradient-spike threshold and the plateau guard fit all of them. ``l1``
  is the mean absolute error, ``l2`` the RMS error, and ``l3`` weighs rare large errors more.
* ``mse_loss`` has no root. It is a plain mean over pixels, so cutting the same pixels into other batches does
  not change the gradient.
* ``berhu_loss`` is linear for small residuals and quadratic for large ones: robust in faint, noisy light, and
  strict on the bright peaks of point sources.

:func:`build_loss` finds one of these by name. :func:`reconstruction_loss` builds the loss of a network from
its output contract and the knees it is scored at; the other functions here are its parts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import tensorflow as tf

from euclid_polish.training.augmentation import asinh_stretch_multi_knee, channel_count, expand_to_knees
from euclid_polish.training.loss_names import (  # noqa: F401  (re-exported)
    BERHU_DEFAULT_C,
    KNEE_LOSS_MODES,
    LOSS_NAMES,
    LOSS_NORMS,
    MSE_NAME,
)

LossFunction = Callable[[tf.Tensor, tf.Tensor], tf.Tensor]


def lp_loss(norm: str = "l1") -> LossFunction:
    """Return the p-norm of the difference, for a key of ``LOSS_NORMS``."""
    p = LOSS_NORMS.get(str(norm).lower())
    if p is None:
        raise ValueError(f"unknown loss norm {norm!r}; use one of "
                         f"{sorted(LOSS_NORMS)}")
    if p == 1:
        def _l1(a, b):
            return tf.reduce_mean(tf.abs(a - b))
        return _l1

    def _lp(a, b):
        mean = tf.reduce_mean(tf.abs(a - b) ** p)
        # The root has an infinite slope at 0, so an exact match would have a NaN gradient. The two
        # ``where`` give it a zero gradient and leave every other value and gradient as they are.
        positive = mean > 0
        safe = tf.where(positive, mean, tf.ones_like(mean))
        return tf.where(positive, safe ** (1.0 / p), tf.zeros_like(mean))
    return _lp


def mse_loss() -> LossFunction:
    """Return the mean squared error."""
    def _mse(a, b):
        return tf.reduce_mean(tf.square(a - b))
    return _mse


def berhu_loss(c: float = BERHU_DEFAULT_C) -> LossFunction:
    """Return the reverse Huber loss.

    It is the mean of ``|x|`` for ``|x| <= d`` and of ``(x^2 + d^2) / 2d`` beyond. Value and slope agree at
    ``d``. The threshold ``d`` is ``c`` times the largest residual of the batch, and constant for the
    gradient.
    """
    c = float(c)

    def _berhu(a, b):
        d = tf.abs(a - b)
        # The floor keeps a perfect batch from dividing by 0.
        delta = tf.maximum(c * tf.stop_gradient(tf.reduce_max(d)), 1e-8)
        quad = (d * d + delta * delta) / (2.0 * delta)
        return tf.reduce_mean(tf.where(d <= delta, d, quad))
    return _berhu


def build_loss(name: str = "l1") -> LossFunction:
    """Return the loss called ``name``: one of ``LOSS_NAMES``, or ``"berhu"``."""
    key = str(name).lower()
    if key == "berhu":
        return berhu_loss()
    if key == MSE_NAME:
        return mse_loss()
    if key in LOSS_NORMS:
        return lp_loss(key)
    raise ValueError(f"unknown loss {name!r}; use one of {sorted(LOSS_NAMES)}")


# An image "at several knees" has the stretched copies one after the other on the channel axis: channel
# ``k * n_bands + c`` is band ``c`` at knee ``k``.

def knee_tilt_weights(knees: Sequence[float], tilt: float, n_bands: int) -> list[float]:
    """Return channel weights for :func:`channel_balanced_loss` that follow a power law in the knee.

    Parameters
    ----------
    knees : sequence of float
        Electrons.
    tilt : float
        Knee ``k`` weighs ``k**tilt``: below 0 the small knees, which show faint light, count more; above 0
        the large ones, which show bright cores.
    n_bands : int

    Returns
    -------
    list of float
        One weight per band and knee, with mean 1.
    """
    logs = [math.log(float(q)) for q in knees]
    center = sum(logs) / len(logs)
    per_knee = [math.exp(float(tilt) * (v - center)) for v in logs]
    mean = sum(per_knee) / len(per_knee)
    return [w / mean for w in per_knee for _ in range(int(n_bands))]


def knee_channel_weights(knee_weights: Sequence[float], n_bands: int) -> list[float]:
    """Return channel weights for :func:`channel_balanced_loss` from one weight per knee.

    The weights have mean 1. Under a loss floor, all knees far below the floor score the same relative error,
    so one of them with weight 3 can stand for three.
    """
    per_knee = [float(w) for w in knee_weights]
    if not per_knee or min(per_knee) <= 0.0 or not all(math.isfinite(w) for w in per_knee):
        raise ValueError(f"loss knee weights must be positive and finite, got {per_knee}")
    mean = sum(per_knee) / len(per_knee)
    return [w / mean for w in per_knee for _ in range(int(n_bands))]


def channel_balanced_loss(name: str, weights: Sequence[float] | None = None) -> LossFunction:
    """Return the geometric mean, over the channels, of the loss called ``name`` of each channel.

    Minimizing it maximizes the mean PSNR over all bands and knees. It is learned uncertainty weighting
    (Kendall, Gal & Cipolla 2018) without its parameters, whose weights converge to 1 / loss. One loss over
    all channels would be dominated by those with the largest stretched residuals: the smallest knees by
    orders of magnitude, and VIS among the bands. The units are those of the loss of one channel, so the
    learning rate, the clipping and the spike guard fit.

    Parameters
    ----------
    name : str
        Name for :func:`build_loss`.
    weights : sequence of float, optional
        One weight per channel. None: equal weights.
    """
    base = build_loss(name)
    w = None if weights is None else tf.constant([float(v) for v in weights], tf.float32)

    def _balanced(a, b):
        channels = channel_count(a)
        if weights is not None and len(weights) != channels:
            raise ValueError(f"{len(weights)} weights for {channels} channels")
        per_channel = tf.stack([base(a[..., i:i + 1], b[..., i:i + 1]) for i in range(channels)])
        logs = tf.math.log(tf.maximum(per_channel, 1e-12))
        if w is None:
            return tf.exp(tf.reduce_mean(logs))
        weight = tf.cast(w, logs.dtype)
        return tf.exp(tf.reduce_sum(weight * logs) / tf.reduce_sum(weight))
    return _balanced


def knee_expanded_loss(loss: LossFunction, output_knee: float, knees: Sequence[float]) -> LossFunction:
    """Return ``loss`` for an output stretched at ``output_knee`` and a target stretched at all ``knees``.

    The output is stretched at every knee before the two are compared.
    """
    def _loss(sr, hr):
        return loss(expand_to_knees(sr, output_knee, knees), hr)
    return _loss


def knee_channel_indices(knees: Sequence[float], subset: Sequence[float], n_bands: int) -> list[int]:
    """Return the channels of an image at several ``knees`` that hold those in ``subset``."""
    knees = [float(q) for q in knees]
    missing = [float(q) for q in subset if float(q) not in knees]
    if missing:
        raise ValueError(f"loss knees {missing} are not among the input knees {knees}")
    return [knees.index(float(q)) * n_bands + c for q in subset for c in range(n_bands)]


def knee_subset_loss(loss: LossFunction, knees: Sequence[float], subset: Sequence[float],
                     n_bands: int) -> LossFunction:
    """Return ``loss`` against the knees in ``subset`` of a target stretched at all ``knees``.

    A network can read all of its knees and be scored at fewer.
    """
    index = tf.constant(knee_channel_indices(knees, subset, n_bands), tf.int32)

    def _loss(sr, hr):
        return loss(sr, tf.gather(hr, index, axis=-1))
    return _loss


def knee_floored_loss(loss: LossFunction, knees: Sequence[float], floor_e: Sequence[float],
                      n_bands: int) -> LossFunction:
    """Return ``loss`` on ``asinh((x + floor) / knee)`` at every knee, for an output in electrons.

    Well below the floor this stretch is linear, so small knees no longer reward structure below the noise.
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


def lupton_loss(loss: LossFunction, knees: Sequence[float] | None, softening_e: Sequence[float],
                n_bands: int) -> LossFunction:
    """Return ``loss`` on asinh magnitudes (Lupton, Gunn & Szalay 1999), for an output in electrons.

    Every band is stretched once, as ``asinh(x / softening)``. With the softening at the sky noise, an error
    counts in units of the noise where the sky is faint, and relative to the light where it is bright. All
    bands are then on one scale and need no balancing.

    Parameters
    ----------
    loss : callable
    knees : sequence of float
        Electrons. Knees of the target, whose electrons are recovered from the knee nearest 1 e-.
    softening_e : sequence of float
        Electrons per HR pixel, one value per band.
    n_bands : int
    """
    soft = [float(v) for v in softening_e]
    if len(soft) != int(n_bands):
        raise ValueError(f"softening_e needs one value per band ({n_bands}), got {soft}")
    if min(soft) <= 0.0:
        raise ValueError(f"softening_e must be positive, got {soft}")
    if not knees:
        raise ValueError("lupton_loss needs the target's knees to recover its electrons")
    j = min(range(len(knees)), key=lambda i: abs(math.log(float(knees[i]))))
    knee = float(knees[j])
    soft_t = tf.constant(soft, tf.float32)

    def _loss(sr, hr):
        s = tf.cast(soft_t, sr.dtype)
        hr_e = tf.cast(knee, sr.dtype) * tf.sinh(hr[..., j * n_bands:(j + 1) * n_bands])
        return loss(tf.asinh(sr / s), tf.asinh(hr_e / s))
    return _loss


def knee_stretched_loss(loss: LossFunction, knees: Sequence[float]) -> LossFunction:
    """Return ``loss`` for an output in electrons and a target stretched at all ``knees``.

    The output is stretched at every knee before the two are compared.
    """
    def _loss(sr, hr):
        return loss(asinh_stretch_multi_knee(sr, knees), hr)
    return _loss


def reconstruction_loss(
    norm: str = "l1",
    *,
    n_bands: int,
    knees: Sequence[float] | None = None,
    output_knee: float | None = None,
    electrons_out: bool = False,
    knee_loss: str = "plain",
    loss_knees: Sequence[float] | None = None,
    loss_knee_weights: Sequence[float] | None = None,
    knee_tilt: float = 0.0,
    floor_e: Sequence[float] | None = None,
    softening_e: Sequence[float] | None = None,
) -> LossFunction:
    """Build the loss of a network from what it outputs and where it is scored.

    The loss takes the output of the network and the target stretched at every input knee. A network with one
    output image has that image stretched at every scored knee first.

    Parameters
    ----------
    norm : str
        Name for :func:`build_loss`.
    n_bands : int
        Bands of the output.
    knees : sequence of float, optional
        Electrons. Knees of the input and the target; None for a network with a single knee.
    output_knee : float, optional
        Electrons. Knee of the one output image of a network with several input knees.
    electrons_out : bool
        True if the network outputs electrons, through a learned output knee.
    knee_loss : {"plain", "balanced"}
        ``"plain"`` applies ``norm`` to all channels at once. ``"balanced"`` gives every band at every knee
        the same weight (:func:`channel_balanced_loss`).
    loss_knees : sequence of float, optional
        Electrons. Score a network with one output image at these of its input knees only.
    loss_knee_weights : sequence of float, optional
        Weight of every scored knee in the balanced loss.
    knee_tilt : float
        Slope of the weights across the scored knees (:func:`knee_tilt_weights`).
    floor_e : sequence of float, optional
        Electrons per HR pixel, one value per band: the floor inside the stretch (:func:`knee_floored_loss`).
    softening_e : sequence of float, optional
        Electrons per HR pixel, one value per band. If given, the loss is :func:`lupton_loss` with this
        softening in place of the knees.

    Returns
    -------
    callable
        ``loss(sr, hr) -> scalar``.

    Raises
    ------
    ValueError
        If the settings do not fit the network or each other.
    """
    if softening_e is not None:
        if not electrons_out:
            raise ValueError("lupton loss needs a learned-output-knee member "
                             "(one that outputs electrons)")
        if loss_knees or floor_e or knee_tilt or loss_knee_weights:
            raise ValueError("lupton loss replaces the knee grid: no loss_knees, "
                             "loss_floor, knee_tilt or loss_knee_weights with it")
        return lupton_loss(build_loss(norm), knees, softening_e, n_bands)
    if knee_loss not in KNEE_LOSS_MODES:
        raise ValueError(f"knee_loss must be one of {KNEE_LOSS_MODES}, got {knee_loss!r}")
    subset = tuple(float(q) for q in loss_knees) if loss_knees else None
    if subset == tuple(knees or ()):
        subset = None
    if subset is not None and not (electrons_out or output_knee is not None):
        raise ValueError("loss_knees needs a single-image multi-knee member "
                         "(a fixed or learned output knee)")
    if floor_e and not electrons_out:
        raise ValueError("loss_floor needs a learned-output-knee member "
                         "(one that outputs electrons)")
    scored = subset or knees
    balanced = bool(knees) and knee_loss == "balanced"
    weights = _channel_weights(scored, n_bands, balanced, loss_knee_weights, knee_tilt)
    loss = channel_balanced_loss(norm, weights) if balanced else build_loss(norm)
    if not electrons_out and output_knee is None:
        return loss
    if scored is None or knees is None:
        raise ValueError("a network with one output image is scored at knees: pass those of its input")
    if electrons_out:
        loss = (knee_floored_loss(loss, scored, floor_e, n_bands) if floor_e
                else knee_stretched_loss(loss, scored))
    elif output_knee is not None:
        loss = knee_expanded_loss(loss, output_knee, scored)
    return loss if subset is None else knee_subset_loss(loss, knees, subset, n_bands)


def _channel_weights(scored: Sequence[float] | None, n_bands: int, balanced: bool,
                     knee_weights: Sequence[float] | None, tilt: float) -> list[float] | None:
    """Weights of the channels of a balanced loss, or None if they are all the same."""
    tilted = None
    if tilt:
        if not balanced or scored is None:
            raise ValueError("knee_tilt needs a multi-knee member with knee_loss='balanced'")
        tilted = knee_tilt_weights(scored, float(tilt), n_bands)
    if not knee_weights:
        return tilted
    if not balanced or scored is None:
        raise ValueError("loss_knee_weights needs a multi-knee member with knee_loss='balanced'")
    if len(knee_weights) != len(scored):
        raise ValueError(f"loss_knee_weights needs one weight per scored knee ({len(scored)}), "
                         f"got {len(knee_weights)}")
    weights = knee_channel_weights(knee_weights, n_bands)
    return weights if tilted is None else [a * b for a, b in zip(weights, tilted, strict=True)]
