"""A training penalty on errors that prefer a direction.

Detector noise that was resampled onto the delivered grid is correlated along the pixel axes, and a loss at
knees below the noise rewards reproducing such structure. A network then paints a faint grid along the axes.
The targets have no such pattern, so the error should have none either: averaged over many windows, the power
spectrum of the error should depend on the length ``|k|`` of the frequency only.

For one square window, with electrons ``sr`` and ``hr`` and the knee ``q`` (``knee_e``):

1. The residual is ``r = asinh(sr / q) - asinh(hr / q)``. With a small ``q`` it is nearly a logarithm, so
   faint light counts as much as bright light.
2. Minus its mean and under a round Hann taper, ``r`` is Fourier transformed. Every bin with a period between
   ``period_min`` and ``period_max`` is divided by what an isotropic spectrum has at that ``|k|``: the mean
   over each ring, interpolated in log-log to the radius of the bin. Without the interpolation a steep but
   isotropic spectrum would look anisotropic, because the bins of one ring have different radii. No period is
   below 2 px: beyond that only the corners of the square grid are left, which no rotation reaches.
3. The normalized spectra are about 1 for an isotropic error, whatever the brightness of the window.

The mean ``B(k)`` over a batch feeds a moving average ``M(k)``, which is saved with the network. The penalty
is ::

    E(k) = relu(M(k) / ringmean(M) - 1 - tolerance)
    sum_k E(k) B(k) / sum_k B(k),   averaged over the bands

``E``, the expectation of each window and the denominator are constants for the gradient, so error power is
only removed where it concentrates; adding error elsewhere earns nothing. Within a step the penalty is a
weighted squared error of the residual. The best estimator, the posterior mean, minimizes that for any
weights. The penalty therefore does not pull a perfect network off the truth, it only changes what an
imperfect one improves first.

:class:`MultiScaleIsotropy` judges several scales, because one window size does not fit all periods: a 64 px
window has too few bins at long periods to tell directions apart. Periods of 2 to 3 px have far more gradient
per unit of anisotropy than longer ones, since one weight of the last layer moves every other pixel at once.
The default scales therefore give them the weight 0.003. The recipes of ``TrainingRecipe`` give them the
weight 1, and then this one scale is most of the penalty: in two trained networks its gradient is 1.6 and 3.6
times that of the loss (median over batches), while each scale from 3 to 48 px pushes at most 0.0002 against
the loss's 0.06.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import tensorflow as tf

from euclid_polish.image.taper import round_hann
from euclid_polish.training.settings import DEFAULT_ISOTROPY_KNEE_E as DEFAULT_KNEE_E
from euclid_polish.training.settings import DEFAULT_ISOTROPY_SCALES as DEFAULT_SCALES
from euclid_polish.training.settings import DEFAULT_ISOTROPY_TOLERANCE as DEFAULT_TOLERANCE
from euclid_polish.training.settings import LEGACY_ISOTROPY_SCALES as LEGACY_SCALES

#: Weight of the past in the moving average of the spectra, per step. 0 judges every batch by itself.
DEFAULT_DECAY = 0.99

_WINDOW, _PERIOD_MIN, _PERIOD_MAX, _ = LEGACY_SCALES[0]


def canonical_scales(scales: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float, float], ...]:
    """Return the scales as ``(window, shortest, longest, weight)`` floats. Three numbers mean weight 1."""
    out = []
    for scale in scales:
        values = tuple(float(v) for v in scale)
        if len(values) not in (3, 4):
            raise ValueError(f"a scale is (window, shortest, longest[, weight]), got {scale!r}")
        out.append(values if len(values) == 4 else (*values, 1.0))
    return tuple(out)


class ResidualIsotropy(tf.Module):
    """The penalty at one scale, with its moving average. See the module for the formula.

    Without arguments it judges the first of the default scales.

    Parameters
    ----------
    window : int, optional
        Side of the square windows, HR pixels.
    period_min, period_max : float, optional
        HR pixels. Range of periods that is judged, from 2 up.
    knee_e : float
        Electrons. Knee of the stretch that the error is measured in.
    n_bands : int
        Bands of the images.
    decay : float
        Decay of the moving average per step, in [0, 1). 0 judges every batch by itself.
    tolerance : float
        Relative excess of one direction that costs nothing.
    floor_e : float
        Electrons. RMS of the white pattern whose power is added to the expectation, so that a window without
        any error does not divide by 0.
    """

    def __init__(self, *, window: int = int(_WINDOW), period_min: float = _PERIOD_MIN,
                 period_max: float = _PERIOD_MAX, knee_e: float = DEFAULT_KNEE_E, n_bands: int = 4,
                 decay: float = DEFAULT_DECAY, tolerance: float = DEFAULT_TOLERANCE, floor_e: float = 1e-4,
                 name: str = "residual_isotropy"):
        super().__init__(name=name)
        w = int(window)
        if not knee_e > 0:
            raise ValueError(f"knee_e must be positive, got {knee_e!r}")
        if not 2.0 <= period_min < period_max:
            raise ValueError(f"need 2 <= period_min < period_max, got {period_min!r}, {period_max!r}")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay!r}")
        if not tolerance >= 0.0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance!r}")
        lo, hi = w / float(period_max), w / float(period_min)
        if lo < 2.0:
            raise ValueError(f"period_max {period_max!r} is too long for a {w}-pixel window")
        k_y, k_x = np.meshgrid(np.fft.fftfreq(w) * w, np.fft.fftfreq(w) * w, indexing="ij")
        radius = np.hypot(k_x, k_y).ravel()                 # |k| in cycles per window
        rings = np.rint(radius).astype(int)
        # One ring more on each side of the annulus, so that every bin lies between two ring centers. The last
        # ring is the last one that the window holds whole; the few bins beyond its center, up to the Nyquist
        # circle, continue the slope of the last two rings.
        first = max(1, int(np.floor(lo)) - 1)
        last = min(int(np.ceil(hi)) + 1, int(np.floor(w / 2.0 - 0.5)))
        hi = min(hi, w / 2.0)
        ring_ids = np.arange(first, last + 1)
        member = (rings[None, :] == ring_ids[:, None]).astype(np.float64)       # (R, w²)
        log_center = np.log((member @ radius) / member.sum(axis=1))
        annulus = np.flatnonzero((radius >= lo) & (radius <= hi))
        log_k = np.log(radius[annulus])
        j = np.clip(np.searchsorted(log_center, log_k) - 1, 0, ring_ids.size - 2)
        t = (log_k - log_center[j]) / (log_center[j + 1] - log_center[j])
        interp = np.zeros((annulus.size, ring_ids.size))
        interp[np.arange(annulus.size), j] = 1.0 - t
        interp[np.arange(annulus.size), j + 1] = t
        # The annulus bins grouped by ring: the reference of the moving average.
        ann_rings = rings[annulus]
        onehot = (ann_rings[None, :] == np.unique(ann_rings)[:, None]).astype(np.float64)
        taper = round_hann(w)

        self.knee_e = float(knee_e)
        self.n_bands = int(n_bands)
        self.window = w
        self.period_min = float(period_min)
        self.period_max = float(period_max)
        self.decay = float(decay)
        self.tolerance = float(tolerance)
        self.n_bins = int(annulus.size)
        self._taper = tf.constant(taper, tf.float32)
        self._taper_sum = float(taper.sum())
        self._ring_mean = tf.constant(member / member.sum(axis=1, keepdims=True), tf.float32)
        self._interp = tf.constant(interp, tf.float32)
        self._annulus = tf.constant(annulus, tf.int32)
        self._ann_mean = tf.constant(onehot / onehot.sum(axis=1, keepdims=True), tf.float32)
        self._ann_onehot = tf.constant(onehot, tf.float32)
        self._floor_power = float((floor_e / knee_e) ** 2 * (taper ** 2).sum())
        self.mean = tf.Variable(tf.ones((self.n_bands, self.n_bins)), trainable=False,
                                name="normalised_spectrum_mean")

    def normalized_spectra(self, residual: tf.Tensor) -> tf.Tensor:
        """Return the power of every window relative to its isotropic expectation.

        Parameters
        ----------
        residual : tf.Tensor, shape (B, H, W, C), stretched
            Rows and columns at the end that do not fill a window are dropped.

        Returns
        -------
        tf.Tensor, shape (N, C, n_bins)
        """
        w = self.window
        residual = tf.convert_to_tensor(residual, tf.float32)
        if any(n is not None and n < w for n in residual.shape[1:3]):
            raise ValueError(f"image {tuple(residual.shape[1:3])} is smaller than one {w}-pixel window")
        b, h, wd, c = (tf.shape(residual)[i] for i in range(4))
        nh, nw = h // w, wd // w
        x = tf.reshape(residual[:, :nh * w, :nw * w, :], (b, nh, w, nw, w, c))
        x = tf.reshape(tf.transpose(x, (0, 1, 3, 5, 2, 4)), (-1, c, w, w))
        x = x - tf.reduce_sum(x * self._taper, axis=(-2, -1), keepdims=True) / self._taper_sum
        spec = tf.signal.fft2d(tf.complex(x * self._taper, tf.zeros_like(x)))
        power = tf.reshape(tf.math.real(spec) ** 2 + tf.math.imag(spec) ** 2, (-1, c, w * w))
        ring_mean = tf.stop_gradient(tf.einsum("ncp,rp->ncr", power, self._ring_mean))
        expected = tf.exp(tf.einsum("ncr,ar->nca", tf.math.log(ring_mean + self._floor_power),
                                    self._interp))
        return tf.gather(power, self._annulus, axis=-1) / expected

    normalised_spectra = normalized_spectra     # analysis scripts outside the repository use this spelling

    def _excess(self, mean: tf.Tensor) -> tf.Tensor:
        """``E`` of the module docstring, per band and bin."""
        ring = tf.matmul(tf.matmul(mean, self._ann_mean, transpose_b=True), self._ann_onehot)
        return tf.nn.relu(mean / ring - 1.0 - self.tolerance)

    def residual(self, sr: tf.Tensor, hr: tf.Tensor) -> tf.Tensor:
        """Return ``asinh(sr / q) - asinh(hr / q)`` of two images in electrons."""
        sr = tf.cast(sr, tf.float32)
        hr = tf.cast(hr, tf.float32)
        return tf.asinh(sr / self.knee_e) - tf.asinh(hr / self.knee_e)

    def penalty(self, sr: tf.Tensor, hr: tf.Tensor) -> tf.Tensor:
        """Return the penalty of a batch and add the batch to the moving average.

        Parameters
        ----------
        sr, hr : tf.Tensor, shape (B, H, W, n_bands), electrons
            Predictions and targets.
        """
        return self.penalty_of_residual(self.residual(sr, hr))

    def penalty_of_residual(self, residual: tf.Tensor) -> tf.Tensor:
        """Return the :meth:`penalty` of a :meth:`residual`."""
        batch = tf.reduce_mean(self.normalized_spectra(residual), axis=0)          # (C, n_bins)
        mean = self.decay * self.mean + (1.0 - self.decay) * tf.stop_gradient(batch)
        self.mean.assign(mean)
        excess = tf.stop_gradient(self._excess(mean))
        per_band = tf.reduce_sum(excess * batch, axis=-1) / tf.stop_gradient(
            tf.reduce_sum(batch, axis=-1))
        return tf.reduce_mean(per_band)

    def excess(self) -> np.ndarray:
        """Return, per band, how anisotropic the recent error was: the penalty of the average itself."""
        return self.excess_of(tf.convert_to_tensor(self.mean)).numpy()

    def excess_of(self, mean: tf.Tensor) -> tf.Tensor:
        """Return, per band, the penalty of a mean of :meth:`normalized_spectra`, shape ``(C, n_bins)``."""
        return tf.reduce_sum(self._excess(mean) * mean, axis=-1) / tf.reduce_sum(mean, axis=-1)

    def describe(self) -> str:
        """Return the scale in words, for the log."""
        return f"{self.window}-px windows, periods {self.period_min:g}-{self.period_max:g} px"

    def summary(self) -> str:
        """Return the :meth:`excess` in words, for the log."""
        return " ".join(f"band{b} {float(e):.4f}" for b, e in enumerate(self.excess()))


class MultiScaleIsotropy(tf.Module):
    """The weighted mean of the penalty at several scales, each with its own moving average.

    Parameters
    ----------
    scales : sequence of (window, period_min, period_max[, weight])
        HR pixels.
    knee_e, n_bands, decay, tolerance, floor_e
        As for :class:`ResidualIsotropy`.
    """

    def __init__(self, scales: Sequence[Sequence[float]] = DEFAULT_SCALES,
                 knee_e: float = DEFAULT_KNEE_E, n_bands: int = 4, decay: float = DEFAULT_DECAY,
                 tolerance: float = DEFAULT_TOLERANCE, floor_e: float = 1e-4,
                 name: str = "multi_scale_isotropy"):
        super().__init__(name=name)
        if not scales:
            raise ValueError("need at least one scale")
        scales = canonical_scales(scales)
        if not all(weight > 0 for *_, weight in scales):
            raise ValueError(f"scale weights must be positive, got {scales!r}")
        self.scales = [ResidualIsotropy(knee_e=knee_e, n_bands=n_bands, window=int(w), period_min=lo,
                                        period_max=hi, decay=decay, tolerance=tolerance, floor_e=floor_e,
                                        name=f"isotropy_{int(w)}px_{i}")
                       for i, (w, lo, hi, _) in enumerate(scales)]
        self.weights = tuple(weight for *_, weight in scales)
        self.knee_e = float(knee_e)
        self.decay = float(decay)
        self.tolerance = float(tolerance)

    @property
    def window(self) -> int:
        """The largest window, HR pixels: training crops must hold one."""
        return max(scale.window for scale in self.scales)

    def penalty(self, sr: tf.Tensor, hr: tf.Tensor) -> tf.Tensor:
        """Return the penalty of a batch, as :meth:`ResidualIsotropy.penalty` does."""
        residual = self.scales[0].residual(sr, hr)
        terms = [weight * scale.penalty_of_residual(residual)
                 for scale, weight in zip(self.scales, self.weights, strict=True)]
        return tf.add_n(terms) / sum(self.weights)

    def excess(self) -> np.ndarray:
        """Return the weighted mean of :meth:`ResidualIsotropy.excess` over the scales, per band."""
        return np.average([scale.excess() for scale in self.scales], axis=0, weights=self.weights)

    def describe(self) -> str:
        """Return the scales in words, for the log."""
        return "; ".join(f"{scale.describe()} x{weight:g}" for scale, weight in zip(self.scales, self.weights,
                                                                                   strict=True))

    def summary(self) -> str:
        """Return the excess of every scale, averaged over the bands, in words."""
        return ", ".join(f"{scale.window}px {scale.period_min:g}-{scale.period_max:g} "
                         f"{float(np.mean(scale.excess())):.4f}" for scale in self.scales)


__all__ = ["DEFAULT_KNEE_E", "DEFAULT_SCALES", "DEFAULT_TOLERANCE", "LEGACY_SCALES",
           "MultiScaleIsotropy", "ResidualIsotropy", "canonical_scales"]
