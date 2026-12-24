"""A training penalty on rows and columns that a network draws into real sky.

The noise of the delivered images is correlated along the pixel axes, and a network that rebuilds faint
light from it draws thin lines along the rows and columns, most of all in the outskirts of galaxies. The
error on synthetic images (:mod:`euclid_polish.training.isotropy`) shows little of it, because those
outskirts are 2% of all windows. The equivariance penalty (:mod:`euclid_polish.training.equivariance`)
cannot see it: a quarter turn maps rows to columns.

No truth is needed to judge it. The sky has no reason to prefer the pixel axes, so over many windows of real
sky the output should have as much power along the rows and columns as in any other direction:

1. The output, stretched, is cut into square windows. Minus its mean and under a round Hann taper, each
   window is Fourier transformed at points on circles, so that all directions are compared at exactly the
   same period. The bins of an FFT are not enough: on a steep spectrum, rings of them favor the axes by 15%
   without any pattern.
2. The power within one cycle per window of an axis, divided by the mean of its circle, is about 1 without a
   pattern, whatever the brightness of the window. It is averaged over the periods of one range
   (:data:`PERIODS_PX`).
3. The windows are put in three classes by the light in the *input*: empty sky, faint light and bright light
   (:meth:`RealGrid.classes`). Every class has its own moving average ``M``, which is saved with the
   network.

The penalty is the mean over classes, bands and ranges of ::

    relu(M - 1 - tolerance) * B / M

with ``B`` the sum over the windows of the class in the batch, divided by the number of them that an average
batch holds. Over many batches ``B`` is the mean of the class. Only ``B`` has a gradient, and only through the
power along the axes. The classes count alike, so the few windows with faint light weigh as much as all of the
empty sky, although most batches hold none of them. The *average* is judged and not each window: a galaxy that
happens to lie along an axis costs nothing, because others lie elsewhere.

In networks trained without this penalty, faint light has 65% to 100% too much power along the axes at
periods of 3 to 6 px and 20% to 50% at 6 to 12 px. In JWST images of the same places the difference is -10%
to 0.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from euclid_polish.image.taper import round_hann
from euclid_polish.training.equivariance import penalty_mask
from euclid_polish.training.settings import REAL_GRID_CELL_PX, REAL_GRID_WINDOW_PX, check_real_grid_scale

#: Distance between two windows, HR pixels.
STEP_PX = 32
#: ``(shortest, longest)`` HR pixels. Ranges of periods, each with an average of its own.
PERIODS_PX = ((3.0, 6.0), (6.0, 12.0), (12.0, 24.0))
#: Classes of windows by the light in the input.
CLASSES = ("sky", "faint", "bright")
#: Windows of a class that a moving average remembers. A longer memory still pushes when the lines are gone.
DEFAULT_MEMORY = 1000.0
#: Windows, of any class, that the average share of a class remembers, as a multiple of the memory.
_SHARE_MEMORY = 100.0
#: Relative excess of power along the axes that costs nothing.
DEFAULT_TOLERANCE = 0.05

#: Directions on half a circle; the axes are the first and the middle one.
_DIRECTIONS = 48
#: RMS of the white pattern, in stretched units, whose power keeps an empty window from dividing by 0.
_FLOOR = 1e-4


def _circles(window: int) -> tuple[np.ndarray, np.ndarray]:
    """The Fourier matrix of a window at points on circles, and which of them lie along an axis.

    Returns
    -------
    waves : ndarray, shape (window**2, 2 * circles * directions)
        Cosines, then sines.
    along : ndarray, shape (circles, directions)
        Weights that average the points within one cycle per window of an axis.
    """
    longest, shortest = PERIODS_PX[-1][1], PERIODS_PX[0][0]
    radius = np.arange(np.ceil(window / longest), np.floor(window / shortest) + 1)
    angle = np.arange(_DIRECTIONS) * np.pi / _DIRECTIONS
    y, x = np.divmod(np.arange(window ** 2), window)
    phase = 2 * np.pi / window * (np.outer(y, np.outer(radius, np.sin(angle)))
                                  + np.outer(x, np.outer(radius, np.cos(angle))))
    from_axis = np.outer(radius, np.minimum(np.abs(np.sin(angle)), np.abs(np.cos(angle))))
    along = (from_axis <= 1.0).astype(np.float64)
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=1), along / along.sum(axis=1, keepdims=True)


def _ranges(window: int) -> np.ndarray:
    """Weights that average the circles of every range of periods, shape ``(ranges, circles)``."""
    longest, shortest = PERIODS_PX[-1][1], PERIODS_PX[0][0]
    period = window / np.arange(np.ceil(window / longest), np.floor(window / shortest) + 1)
    member = np.array([(period >= low) & ((period < high) | (high == longest)) for low, high in PERIODS_PX],
                      dtype=np.float64)
    return member / member.sum(axis=1, keepdims=True)


class RealGrid(tf.Module):
    """The penalty with its moving averages. See the module for the formula.

    Parameters
    ----------
    light_noise_e : float
        Electrons. Noise of one LR pixel of the first band, the unit of the light that sorts the windows.
    n_bands : int
        Bands of the output.
    scale : int
        HR pixels along the side of an LR pixel.
    border, blank_margin : int
        LR pixels at the edge of a crop and around blank input pixels that no window may touch.
    memory : float
        Windows of a class that its moving average remembers.
    tolerance : float
        Relative excess that costs nothing.
    """

    def __init__(self, *, light_noise_e: float, n_bands: int = 4, scale: int = 2, border: int = 0,
                 blank_margin: int = 0, memory: float = DEFAULT_MEMORY, tolerance: float = DEFAULT_TOLERANCE,
                 name: str = "real_grid") -> None:
        super().__init__(name=name)
        if not light_noise_e > 0:
            raise ValueError(f"light_noise_e must be positive, got {light_noise_e!r}")
        if not memory >= 1:
            raise ValueError(f"memory must be at least one window, got {memory!r}")
        if not tolerance >= 0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance!r}")
        check_real_grid_scale(int(scale))
        self.light_noise_e = float(light_noise_e)
        self.scale = int(scale)
        self.border = int(border)
        self.blank_margin = int(blank_margin)
        self.memory = float(memory)
        self.tolerance = float(tolerance)
        waves, along = _circles(REAL_GRID_WINDOW_PX)
        taper = round_hann(REAL_GRID_WINDOW_PX).ravel()
        # In double precision: a steep spectrum spans more than single precision holds, and a GPU can multiply
        # matrices of single precision with less than that.
        self._waves = tf.constant(taper[:, None] * waves, tf.float64)
        self._share = tf.constant(taper / taper.sum(), tf.float64)
        self._along = tf.constant(along, tf.float64)
        self._ranges = tf.constant(_ranges(REAL_GRID_WINDOW_PX), tf.float64)
        self._floor_power = float(_FLOOR ** 2 * (taper ** 2).sum())
        self.mean = tf.Variable(tf.ones((len(CLASSES), int(n_bands), len(PERIODS_PX))), trainable=False,
                                name="power_along_the_axes")
        # It starts at 1, which makes the penalty of a rare class too small and never too large.
        self.share = tf.Variable(tf.ones(len(CLASSES)), trainable=False, name="share_of_the_windows")
        self._forget = float(np.log1p(-1.0 / (_SHARE_MEMORY * self.memory)))

    # -- windows -- #

    def _cut(self, images: tf.Tensor, per_lr_pixel: int) -> tf.Tensor:
        """Return the windows of images on a grid with so many pixels per LR pixel, shape ``(N, w, w, C)``."""
        height, channels = (int(images.shape.as_list()[axis] or 0) for axis in (1, 3))
        side = height // per_lr_pixel
        window, step = REAL_GRID_WINDOW_PX // self.scale, STEP_PX // self.scale
        first = np.arange(self.border, side - self.border - window + 1, step)
        if not len(first):
            raise ValueError(f"a real crop of {side} LR pixels with a border of {self.border} holds no "
                             f"window of {window}")
        pixels = (first[:, None] * per_lr_pixel + np.arange(window * per_lr_pixel)).ravel()
        n, w = len(first), window * per_lr_pixel
        cut = tf.gather(tf.gather(images, pixels, axis=1), pixels, axis=2)
        cut = tf.transpose(tf.reshape(cut, (-1, n, w, n, w, channels)), (0, 1, 3, 2, 4, 5))
        return tf.reshape(cut, (-1, w, w, channels))

    def classes(self, seen_e: tf.Tensor) -> tf.Tensor:
        """Sort the windows by the light in the input.

        The first band is averaged in cells of 8 x 8 LR pixels. A window is empty *sky*, with or without small
        sources, unless half of its cells have at least the noise of a pixel. It is then *bright* if half of
        them have 10 times the noise, or one has more than 30 times, and else *faint*.

        Parameters
        ----------
        seen_e : tf.Tensor, shape (N, S, S, C), electrons
            What the network saw.

        Returns
        -------
        tf.Tensor of float32, shape (windows, 3)
            1 for the class of the window. All 0 for a window that touches a blank pixel.
        """
        keep = penalty_mask(seen_e, border=0, blank_margin=self.blank_margin)
        window = REAL_GRID_WINDOW_PX // self.scale
        cells = window // REAL_GRID_CELL_PX
        first_band = self._cut(tf.gather(seen_e, [0], axis=-1), 1)
        light = tf.reshape(first_band, (-1, cells, REAL_GRID_CELL_PX, cells, REAL_GRID_CELL_PX))
        light = tf.reshape(tf.reduce_mean(light, axis=(2, 4)), (-1, cells ** 2)) / self.light_noise_e

        def half_above(level: float) -> tf.Tensor:
            return tf.reduce_mean(tf.cast(light >= level, tf.float32), axis=1) >= 0.5

        lit = half_above(1.0)
        core = tf.reduce_max(light, axis=1) > 30.0
        bright = tf.logical_or(half_above(10.0), tf.logical_and(lit, core))
        faint = tf.logical_and(lit, tf.logical_not(bright))
        of_class = tf.cast(tf.stack([tf.logical_not(lit), faint, bright], axis=1), tf.float32)
        return of_class * tf.reduce_min(self._cut(keep, 1), axis=(1, 2))

    def along_axes(self, output: tf.Tensor) -> tf.Tensor:
        """Return the power along the rows and columns of every window, relative to that in all directions.

        Parameters
        ----------
        output : tf.Tensor, shape (N, H, H, C), stretched

        Returns
        -------
        tf.Tensor of float32, shape (windows, C, 3)
            Per range of periods. Only the power along the axes has a gradient.
        """
        x = tf.cast(self._cut(output, self.scale), tf.float64)
        bands = x.shape.as_list()[-1]
        x = tf.reshape(tf.transpose(x, (0, 3, 1, 2)), (-1, REAL_GRID_WINDOW_PX ** 2))
        x = x - tf.linalg.matvec(x, self._share)[:, None]
        waves = tf.reshape(tf.matmul(x, self._waves), (-1, 2, *self._along.shape))
        power = tf.reduce_sum(tf.square(waves), axis=1)                    # (windows, circles, angles)
        circle = tf.stop_gradient(tf.reduce_mean(power, axis=-1)) + self._floor_power
        along = tf.reduce_sum(power * self._along, axis=-1) + self._floor_power
        return tf.cast(tf.reshape(tf.matmul(along / circle, self._ranges, transpose_b=True),
                                  (-1, bands, len(PERIODS_PX))), tf.float32)

    # -- the penalty -- #

    def sums_and_counts(self, seen_e: tf.Tensor, output: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Return the sum of :meth:`along_axes` over the windows of every class, and their number.

        Returns
        -------
        sums : tf.Tensor, shape (3, C, 3)
        counts : tf.Tensor, shape (3,)
        """
        classes = self.classes(seen_e)
        return tf.einsum("nk,ncp->kcp", classes, self.along_axes(output)), tf.reduce_sum(classes, axis=0)

    def penalty(self, seen_e: tf.Tensor, output: tf.Tensor) -> tf.Tensor:
        """Return the penalty of a batch and add the batch to the moving averages.

        Parameters
        ----------
        seen_e : tf.Tensor, shape (N, S, S, C), electrons
            Real crops as the network saw them.
        output : tf.Tensor, shape (N, H, H, C), stretched
            Its output (:func:`~euclid_polish.training.equivariance.pre_head_view`).
        """
        classes, along = self.classes(seen_e), self.along_axes(output)
        sums, counts = tf.einsum("nk,ncp->kcp", classes, along), tf.reduce_sum(classes, axis=0)
        windows = tf.cast(tf.shape(classes)[0], tf.float32)
        share = self.share - tf.math.expm1(windows * self._forget) * (counts / windows - self.share)
        self.share.assign(share)
        batch = tf.math.divide_no_nan(sums, counts[:, None, None])
        new = 1.0 - tf.pow(1.0 - 1.0 / self.memory, counts)
        mean = self.mean + new[:, None, None] * (tf.stop_gradient(batch) - self.mean)
        self.mean.assign(mean)
        mean = tf.stop_gradient(mean)
        usual = tf.math.divide_no_nan(sums, (windows * tf.stop_gradient(share))[:, None, None])
        return tf.reduce_mean(self._excess(mean) * usual / mean)

    def _excess(self, mean: tf.Tensor) -> tf.Tensor:
        return tf.nn.relu(mean - 1.0 - self.tolerance)

    def penalty_of(self, sums: np.ndarray, counts: np.ndarray) -> float:
        """Return the penalty of a set of windows from :meth:`sums_and_counts`; an empty class adds 0."""
        mean = np.where(counts[:, None, None] > 0, sums / np.maximum(counts, 1.0)[:, None, None], 1.0)
        return float(np.mean(np.maximum(mean - 1.0 - self.tolerance, 0.0)))

    # -- words -- #

    def describe(self) -> str:
        """Return the penalty in words, for the log."""
        return (f"power of the output along rows and columns over that in all directions, "
                f"{REAL_GRID_WINDOW_PX}-px windows, periods {PERIODS_PX[0][0]:g}-{PERIODS_PX[-1][1]:g} px, "
                f"averaged by itself over {', '.join(CLASSES)}; tolerance {self.tolerance:g}")

    def summary(self) -> str:
        """Return the relative excess per class and range of periods, averaged over the bands, for the log."""
        excess = self.mean.numpy().mean(axis=1) - 1.0
        return "; ".join(f"{name} " + " ".join(f"{value:+.2f}" for value in row)
                         for name, row in zip(CLASSES, excess, strict=True))
