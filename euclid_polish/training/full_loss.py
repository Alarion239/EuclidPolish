"""The full loss of a network: every term of its training objective, measured on fixed images.

It decides which checkpoint of a run is the best one::

    full loss = accuracy + weight * non-negativity + weight * isotropy + weight * equivariance
                + weight * real grid

* **accuracy** is the reconstruction loss of the run, with its knees, floor and norm, of every validation
  image by itself, averaged over the images.
* **isotropy** is the penalty of :mod:`euclid_polish.training.isotropy` of the spectrum averaged over all
  windows of the validation set. The moving average that training judges is neither read nor changed.
* **equivariance** is the penalty of :mod:`euclid_polish.training.equivariance` on real crops that training
  never sees, averaged over the seven flips and turns.
* **real grid** is the penalty of :mod:`euclid_polish.training.real_grid` of the average over all windows of
  the same crops in all eight orientations. The moving averages of the training are neither read nor changed.

The weights are always the final ones, also while training still ramps a term in, so the early and the late
checkpoints of a run are on one scale. A run without a term has no such part.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import tensorflow as tf

from euclid_polish.training.equivariance import pre_head_view
from euclid_polish.training.isotropy import MultiScaleIsotropy, ResidualIsotropy
from euclid_polish.training.penalties import Penalties

#: Held-out real crops in one pass through the network.
_REAL_BATCH = 4


class FullLossParts(NamedTuple):
    """The terms of one full loss, each already multiplied by its weight; None for a term the run lacks."""

    accuracy: float
    nonneg: float | None = None
    isotropy: float | None = None
    equivariance: float | None = None
    real_grid: float | None = None

    @property
    def total(self) -> float:
        """float : The full loss."""
        return math.fsum(part for part in self if part is not None)

    def describe(self) -> str:
        """Return the full loss and its parts in words, for the log."""
        parts = " + ".join(f"{name} {part:.5g}" for name, part in self._asdict().items() if part is not None)
        return f"full loss {self.total:.6g} = {parts}"


class _IsotropyOfSet:
    """The isotropy penalty of the spectrum averaged over a set of images.

    Parameters
    ----------
    penalty : ResidualIsotropy or MultiScaleIsotropy
        Its scales, knee and tolerance are used; its moving averages are not touched.
    knees : sequence of float
        Electrons. The knees that the targets are stretched at.
    """

    def __init__(self, penalty: ResidualIsotropy | MultiScaleIsotropy, knees: Sequence[float]) -> None:
        several = isinstance(penalty, MultiScaleIsotropy)
        self.scales = penalty.scales if several else [penalty]
        self._weights = penalty.weights if several else (1.0,)
        self._knees = tuple(knees)
        # At the knee of the penalty itself, the electrons lose nothing to rounding.
        self._nearest = min(range(len(knees)), key=lambda i: abs(math.log(knees[i] / penalty.knee_e)))
        self._sums = [tf.Variable(tf.zeros((scale.n_bands, scale.n_bins)), trainable=False)
                      for scale in self.scales]
        self._windows = [tf.Variable(tf.constant(0.0), trainable=False) for _ in self.scales]

    def reset(self) -> None:
        for variable in (*self._sums, *self._windows):
            variable.assign(tf.zeros_like(variable))

    def add(self, sr: tf.Tensor, hr: tf.Tensor) -> None:
        """Add images: ``sr`` in electrons, ``hr`` stretched at every knee."""
        n_bands = self.scales[0].n_bands
        first = self._nearest * n_bands
        stretched = tf.gather(hr, tf.range(first, first + n_bands), axis=-1)
        residual = self.scales[0].residual(sr, self._knees[self._nearest] * tf.sinh(stretched))
        for scale, total, windows in zip(self.scales, self._sums, self._windows, strict=True):
            spectra = scale.normalized_spectra(residual)
            total.assign_add(tf.reduce_sum(spectra, axis=0))
            windows.assign_add(tf.cast(tf.shape(spectra)[0], tf.float32))

    def read(self) -> float:
        """Return the penalty of the images since the last :meth:`reset`."""
        excess = [float(tf.reduce_mean(scale.excess_of(total / windows)))
                  for scale, total, windows in zip(self.scales, self._sums, self._windows, strict=True)]
        return float(np.average(excess, weights=self._weights))


class FullLoss:
    """Measure the full loss of a network; see the module.

    Parameters
    ----------
    model : tf.keras.Model
        The network that trains.
    loss : callable
        ``loss(sr, hr)`` of two batches: the reconstruction loss of the run.
    penalties : Penalties
        Those of the run. Their weights are used without the ramp.
    knees : sequence of float, optional
        Electrons. The knees of the validation targets of a network that returns electrons.
    held_out : ndarray, shape (N, S, S, C), electrons, optional
        Real crops that training never sees. Needed with the equivariance penalty.
    held_out_pasted : ndarray, optional
        The same crops with artifacts, for the turned copies, in a run that trains with them.

    Raises
    ------
    ValueError
        If a penalty lacks the knees or the crops that it is measured with.
    """

    def __init__(self, model: tf.keras.Model, loss: Callable[[tf.Tensor, tf.Tensor], tf.Tensor],
                 penalties: Penalties, *, knees: Sequence[float] | None = None,
                 held_out: np.ndarray | None = None, held_out_pasted: np.ndarray | None = None) -> None:
        if penalties.isotropy is not None and not knees:
            raise ValueError("the full loss needs the knees of the targets to measure the isotropy penalty")
        if penalties.equivariance is not None and (held_out is None or not len(held_out)):
            raise ValueError("the full loss needs held-out real crops to measure the equivariance penalty")
        self._loss = loss
        self._penalties = penalties
        self._held_out = held_out
        self._held_out_pasted = held_out_pasted
        self._isotropy = (None if penalties.isotropy is None or not knees
                          else _IsotropyOfSet(penalties.isotropy, knees))
        self._stretched_net = pre_head_view(model)
        self._accuracy = tf.Variable(tf.constant(0.0), trainable=False)
        self._negative = tf.Variable(tf.constant(0.0), trainable=False)
        self._images = tf.Variable(tf.constant(0.0), trainable=False)
        self._add = tf.function(self._add_images, reduce_retracing=True)
        self._gaps = tf.function(self._gaps_of_crops, reduce_retracing=True)

    def reset(self) -> None:
        """Start a new validation."""
        for variable in (self._accuracy, self._negative, self._images):
            variable.assign(0.0)
        if self._isotropy is not None:
            self._isotropy.reset()

    def add(self, sr: tf.Tensor, hr: tf.Tensor) -> None:
        """Add a batch of validation images: the output of the network and the stretched targets."""
        self._add(sr, hr)

    def _add_images(self, sr: tf.Tensor, hr: tf.Tensor) -> None:
        losses = tf.map_fn(lambda pair: self._loss(pair[0][None], pair[1][None]), (sr, hr),
                           fn_output_signature=tf.float32)
        self._accuracy.assign_add(tf.reduce_sum(losses))
        self._negative.assign_add(tf.reduce_sum(tf.reduce_mean(tf.nn.relu(-sr), axis=[1, 2, 3])))
        self._images.assign_add(tf.cast(tf.shape(sr)[0], tf.float32))
        if self._isotropy is not None:
            self._isotropy.add(sr, hr)

    def _gaps_of_crops(self, real: tf.Tensor, pasted: tf.Tensor | None = None) -> tuple[tf.Tensor, ...]:
        equivariance, grid = self._penalties.equivariance, self._penalties.real_grid
        assert equivariance is not None                         # read calls this with the penalty only
        if grid is None:
            return equivariance.squares_and_counts(self._stretched_net, real, pasted_e=pasted)
        windows: list[tuple[tf.Tensor, tf.Tensor]] = []
        gaps = equivariance.squares_and_counts(
            self._stretched_net, real,
            lambda seen, output: windows.append(grid.sums_and_counts(seen, output)),
            pasted)
        return *gaps, *(tf.add_n(column)[None] for column in zip(*windows, strict=True))

    def _measured_crops(self) -> list[np.ndarray]:
        """Return the results of :meth:`_gaps_of_crops` for all held-out crops."""
        assert self._held_out is not None                       # checked when the object is made
        given = [crops for crops in (self._held_out, self._held_out_pasted) if crops is not None]
        parts = [self._gaps(*(tf.constant(crops[i:i + _REAL_BATCH]) for crops in given))
                 for i in range(0, len(self._held_out), _REAL_BATCH)]
        return [np.concatenate([part.numpy() for part in column]) for column in zip(*parts, strict=True)]

    def equivariance_of_crops(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the squared gaps and the counts of every held-out crop.

        See :meth:`RealEquivariance.squares_and_counts
        <euclid_polish.training.equivariance.RealEquivariance.squares_and_counts>`.
        """
        squares, counts, *_ = self._measured_crops()
        return squares, counts

    def read(self) -> FullLossParts:
        """Return the full loss of the images since the last :meth:`reset`."""
        penalties, images = self._penalties, float(self._images.numpy())
        if not images:
            raise ValueError("the validation set holds no image")
        equivariance, real_grid = None, None
        if penalties.equivariance is not None:
            squares, counts, *windows = self._measured_crops()
            equivariance = penalties.equivariance_weight * float(squares.sum() / max(counts.sum(), 1.0))
            if penalties.real_grid is not None:
                sums, numbers = (column.astype(np.float64).sum(axis=0) for column in windows)
                real_grid = penalties.real_grid_weight * penalties.real_grid.penalty_of(sums, numbers)
        return FullLossParts(
            accuracy=float(self._accuracy.numpy()) / images,
            nonneg=(penalties.nonneg_weight * float(self._negative.numpy()) / images
                    if penalties.nonneg_weight > 0 else None),
            isotropy=None if self._isotropy is None else penalties.isotropy_weight * self._isotropy.read(),
            equivariance=equivariance, real_grid=real_grid)
