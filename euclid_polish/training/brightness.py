"""A training penalty on light that Euclid would see to be wrong.

The error ``SR - truth`` is observed as Euclid observes the sky: blurred by the mean PSF of each band and
summed into low-resolution (LR) pixels. Both images go through the same linear operator, so the mean PSF, cut
to its core, is accurate enough. On synthetic scenes the truth is known and no noise has to be drawn.

The unit is the noise of Euclid. The noise model
(:func:`~euclid_polish.sky.observation.noise.apply_archive_noise`) gives a pixel the level
``sqrt(sky^2 + signal)`` times a correlated unit field. The mean over a block of ``s x s`` pixels therefore
has the noise ``c_s level_s``, where ``c_s`` is the scatter of block means of the unit field
(:func:`block_noise_factors`)::

    z_s = blockmean_s(observe(SR - truth)) / (c_s level_s)
    e_s = relu(|z_s| - 1)
    penalty = mean over s of mean(huber(e_s)),   huber(e) = e^2 / 2 up to 1, then e - 1/2

Within the noise the penalty is exactly 0, so it pulls neither at a perfect network nor at a source whose
brightness is right. Larger blocks average the noise down and catch a faint galaxy that misses a tenth of its
light, which no single pixel shows. Far off it grows only linearly, because a new network or a badly rendered
star is thousands of sigma off and would otherwise get the whole gradient.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import tensorflow as tf

from euclid_polish.config import BandConfig
from euclid_polish.sky.observation.noise import dithered_unit_noise

#: Block sizes at which the brightness must agree, LR pixels.
BRIGHTNESS_SCALES = (1, 2, 4, 8)
#: Side of the core of the PSF that is used, HR pixels: 2.05 arcsec, with about 94% of the light in VIS and
#: 99.9% in NISP.
BRIGHTNESS_KERNEL_PX = 41
#: Error that costs nothing, in units of the noise.
BRIGHTNESS_TOLERANCE = 1.0
#: Excess over that error at which the charge turns from quadratic to linear.
BRIGHTNESS_HUBER_DELTA = 1.0


def block_noise_factors(band: BandConfig, scales: Sequence[int] = BRIGHTNESS_SCALES, *,
                        size: int = 512, seed: int = 0) -> tuple[float, ...]:
    """Return the noise of block means relative to the noise level of a pixel.

    Parameters
    ----------
    band : Band
        Its detector pixel sets how the noise is correlated.
    scales : sequence of int
        Sides of the square blocks, LR pixels.
    size : int
        Side of the simulated noise field that the factors are measured on.
    seed : int
        Seed of that field.

    Returns
    -------
    tuple of float
        One factor per block size. The one of a single pixel is
        :func:`~euclid_polish.sky.observation.noise.pixel_scatter_factor`.
    """
    unit = dithered_unit_noise((int(size), int(size)), band, np.random.default_rng(seed))
    out = []
    for s in scales:
        s = int(s)
        h = (int(size) // s) * s
        blocks = unit[:h, :h].reshape(h // s, s, h // s, s).mean(axis=(1, 3))
        out.append(float(np.std(blocks)))
    return tuple(out)


def core_kernel(psf: np.ndarray, size: int = BRIGHTNESS_KERNEL_PX) -> np.ndarray:
    """Return the central ``size x size`` pixels of a PSF, with unit sum. ``size`` must be odd."""
    data = np.asarray(psf, np.float64)
    size = int(size)
    if size % 2 == 0:
        raise ValueError(f"the kernel side must be odd, got {size}")
    if data.ndim != 2 or min(data.shape) < size:
        raise ValueError(f"PSF stamp {data.shape} is smaller than the {size}-px core")
    cy, cx = data.shape[0] // 2, data.shape[1] // 2
    half = size // 2
    core = data[cy - half:cy + half + 1, cx - half:cx + half + 1]
    total = float(core.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("the PSF core has no positive flux")
    return core / total


class BrightnessConsistency:
    """The penalty of the module docstring.

    Parameters
    ----------
    kernels : sequence of ndarray, shape (K, K)
        Core of the PSF of every band on the HR grid (:func:`core_kernel`); ``K`` is odd.
    sky_rms_e : sequence of float
        Electrons per LR pixel. Sky noise of every band.
    block_noise : sequence of sequence of float
        :func:`block_noise_factors` of every band at ``scales``.
    scales : sequence of int
        Sides of the blocks, LR pixels.
    rebin : int
        HR pixels along the side of an LR pixel.
    tolerance : float
        Error that costs nothing, in units of the noise.
    huber_delta : float
        Excess at which the charge turns from quadratic to linear, in the same units.
    """

    def __init__(self, kernels: Sequence[np.ndarray], sky_rms_e: Sequence[float],
                 block_noise: Sequence[Sequence[float]], *,
                 scales: Sequence[int] = BRIGHTNESS_SCALES, rebin: int = 2,
                 tolerance: float = BRIGHTNESS_TOLERANCE,
                 huber_delta: float = BRIGHTNESS_HUBER_DELTA):
        kernels = [np.asarray(k, np.float64) for k in kernels]
        n_bands = len(kernels)
        if n_bands == 0 or len(sky_rms_e) != n_bands or len(block_noise) != n_bands:
            raise ValueError("kernels, sky_rms_e and block_noise need one entry per band")
        shapes = {k.shape for k in kernels}
        side = kernels[0].shape[0]
        if len(shapes) != 1 or kernels[0].ndim != 2 or kernels[0].shape[1] != side or side % 2 == 0:
            raise ValueError(f"kernels must share one odd square shape, got {sorted(shapes)}")
        self.scales = tuple(int(s) for s in scales)
        if not self.scales or min(self.scales) < 1:
            raise ValueError(f"scales must be positive integers, got {scales!r}")
        factors = np.asarray(block_noise, np.float64)
        if factors.shape != (n_bands, len(self.scales)) or not np.all(factors > 0.0):
            raise ValueError(f"block_noise needs {n_bands} × {len(self.scales)} positive factors")
        sky = np.asarray(sky_rms_e, np.float64)
        if not np.all(np.isfinite(sky)) or not np.all(sky > 0.0):
            raise ValueError(f"sky_rms_e must be positive, got {list(sky_rms_e)}")
        if int(rebin) < 1 or not float(tolerance) >= 0.0 or not float(huber_delta) > 0.0:
            raise ValueError("rebin must be >= 1, tolerance >= 0 and huber_delta > 0")
        stacked = np.stack([k / k.sum() for k in kernels], axis=-1)[..., None]
        self._kernel = tf.constant(stacked, tf.float32)
        self._sky_var = tf.constant(np.square(sky), tf.float32)
        self._block_var = [tf.constant(np.square(factors[:, i]), tf.float32)
                           for i in range(len(self.scales))]
        self.n_bands = n_bands
        self.kernel_px = int(side)
        self.rebin = int(rebin)
        self.tolerance = float(tolerance)
        self.huber_delta = float(huber_delta)

    def describe(self) -> str:
        """Return the penalty in words, for the log."""
        return (f"{self.kernel_px}-px PSF core, {self.rebin}× sum-rebin, "
                f"±{self.tolerance:g}σ at blocks of "
                + "/".join(str(s) for s in self.scales) + " archive px, linear beyond "
                f"{self.tolerance + self.huber_delta:g}σ")

    def reobserve(self, image: tf.Tensor) -> tf.Tensor:
        """Blur an HR image of shape ``(B, H, W, C)`` with the PSF cores and sum it into LR pixels.

        Pixels that the PSF cannot reach from inside the image are left out.
        """
        image = tf.cast(image, tf.float32)
        blurred = tf.nn.depthwise_conv2d(image, self._kernel, strides=[1, 1, 1, 1],
                                         padding="VALID")
        if self.rebin == 1:
            return blurred
        r = self.rebin
        return tf.nn.avg_pool2d(blurred, r, r, "VALID") * float(r * r)

    def z_scores(self, sr: tf.Tensor, hr: tf.Tensor) -> list[tf.Tensor]:
        """Return the observed error of the block means in units of their noise, one array per block size."""
        diff = self.reobserve(tf.cast(sr, tf.float32) - tf.cast(hr, tf.float32))
        level2 = self._sky_var + tf.nn.relu(self.reobserve(hr))
        out = []
        for s, block_var in zip(self.scales, self._block_var, strict=True):
            if s == 1:
                err, var = diff, level2
            else:
                err = tf.nn.avg_pool2d(diff, s, s, "VALID")
                var = tf.nn.avg_pool2d(level2, s, s, "VALID")
            out.append(err / tf.sqrt(var * block_var))
        return out

    def penalty(self, sr: tf.Tensor, hr: tf.Tensor) -> tf.Tensor:
        """Return the penalty of a batch.

        Parameters
        ----------
        sr, hr : tf.Tensor, shape (B, H, W, C), electrons
            Predictions and targets.
        """
        d = self.huber_delta
        terms = []
        for z in self.z_scores(sr, hr):
            excess = tf.nn.relu(tf.abs(z) - self.tolerance)
            charge = tf.where(excess <= d, 0.5 * tf.square(excess), d * (excess - 0.5 * d))
            terms.append(tf.reduce_mean(charge))
        return tf.add_n(terms) / float(len(terms))
