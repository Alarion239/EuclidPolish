"""A teacher for real sky: the running average of the network's own weights.

Real sky has no truth. The equivariance penalty (:mod:`euclid_polish.training.equivariance`) therefore
compares the results for a crop and for the turned crop with each other. With a teacher, both are compared
with a better result for the same crop instead, as in Mean Teacher (Tarvainen & Valpola 2017) and DINO (Caron
et al. 2021)::

    penalty = mean((y(h(g x)) - g y_teacher(x))^2),    g = identity and one other element of D4

* The teacher has the average of the weights over about the last :data:`AVERAGED_STEPS` steps
  (:meth:`Teacher.follow`), sees the crop ``x`` as it is, and averages its results over all eight
  orientations. It gets no gradient.
* The network sees a harder version ``h``, with a noise realization added and sometimes a blank patch in one
  band (:meth:`Teacher.harder_views`).

The network also learns what the teacher gets wrong, and the averaged weights hold it back. Networks return
nearly the same small positive value on all empty sky, which training lowers slowly. The teacher remembers the
older, higher value and pulls the network back to it. In branches of 40,000 steps this cost about 2 dB of
stretched PSNR in the validation; without the average, or without a charge for the local mean, it cost nothing
and gained nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import tensorflow as tf

from euclid_polish.config import BandConfig
from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation.noise import dithered_unit_noise
from euclid_polish.training.equivariance import D4_ORDER, dihedral, dihedral_inverse, pre_head_view
from euclid_polish.training.models.common import SINH_STRETCH_CLIP
from euclid_polish.training.models.output_knee import learned_output_head
from euclid_polish.training.settings import TEACHER_PATCH_PX

#: Steps that the average of the weights remembers.
AVERAGED_STEPS = 10_000
#: The added noise is up to this many times the median noise of the band, drawn for every view and band. With
#: 0.5 the penalty pulls at a trained network one to three times as hard as without a teacher, with 1 three to
#: seven times.
ADDED_NOISE = 0.5
#: Share of the views that get a blank patch in one band.
PATCH_PROB = 0.25
#: Noise fields that the added noise is cut from, and their side in units of that of a crop.
NOISE_FIELDS = 16
_FIELD_SIDE = 2


def noise_fields(crop: int, bands: Sequence[BandConfig], seed: int) -> np.ndarray:
    """Return fields with the median noise of the bands, correlated as in a mosaic, in electrons.

    Returns
    -------
    ndarray of float32, shape (NOISE_FIELDS, 2 crop, 2 crop, C)
    """
    rng = np.random.default_rng([int(seed), 0x7EAC])
    side = _FIELD_SIDE * int(crop)
    return np.stack([
        np.stack([band.mer_rms_e * dithered_unit_noise((side, side), band, rng) for band in bands], axis=-1)
        for _ in range(NOISE_FIELDS)]).astype(np.float32)


class Teacher(tf.Module):
    """The averaged network and the harder views of the module docstring.

    The checkpoints hold it, so that it resumes and rolls back with the network.

    Parameters
    ----------
    network : tf.keras.Model
        A copy of the network, with variables of its own.
    input_stretch : callable
        Turns a batch of LR crops in electrons into the input of the network.
    crop : int
        Side of the real crops, LR pixels.
    seed : int
        Seed of the harder views.
    bands : sequence of Band
        Bands of the real crops.

    Attributes
    ----------
    network : tf.keras.Model
    drawn : tf.Variable
        How often harder views were drawn; it picks the random numbers of the next ones.
    """

    def __init__(self, network: tf.keras.Model, input_stretch: Callable[[tf.Tensor], tf.Tensor], *,
                 crop: int, seed: int = 0, bands: Sequence[BandConfig] = EUCLID.bands) -> None:
        super().__init__(name="teacher")
        if int(crop) < TEACHER_PATCH_PX[1]:
            raise ValueError(f"the teacher needs real crops of at least {TEACHER_PATCH_PX[1]} LR pixels, "
                             f"got {crop}")
        self.network = network
        self.drawn = tf.Variable(tf.constant(0, tf.int64), trainable=False, name="drawn")
        self._stretched_net = pre_head_view(network)
        self._input_stretch = input_stretch
        self._crop, self._bands = int(crop), len(bands)
        self._seed = int(seed) % 2 ** 31
        self._noise = tf.constant(noise_fields(crop, bands, seed))

    # -- the average of the weights --

    def follow(self, model: tf.keras.Model, step: tf.Tensor | int) -> None:
        """Take the weights of ``model`` after ``step`` steps into the average.

        The average starts as the network itself and remembers a tenth of the run until that reaches
        :data:`AVERAGED_STEPS`, so the random first weights leave it soon.
        """
        step = tf.cast(step, tf.float32)
        share = tf.maximum(1.0 / AVERAGED_STEPS, 9.0 / (10.0 + step))
        for mean, new in zip(self.network.weights, model.weights, strict=True):
            if mean.dtype.is_floating:
                mean.assign_add(tf.cast(share, mean.dtype) * (new - mean))
            else:
                mean.assign(new)

    def start_from(self, model: tf.keras.Model) -> None:
        """Begin the average anew with the weights of ``model``."""
        self.network.set_weights(model.get_weights())

    # -- the teacher's view --

    def target(self, real_e: tf.Tensor, model: tf.keras.Model | None = None) -> tf.Tensor:
        """Return the teacher's stretched result for real crops, averaged over the eight orientations.

        It is stretched at the learned output knees of ``model``, or at the teacher's own. The averaged knees
        lag behind those of the network, so without the first, equal electrons would differ.
        """
        x = self._input_stretch(real_e)
        turned = tf.concat([dihedral(x, code) for code in range(D4_ORDER)], axis=0)
        results = tf.split(tf.cast(self._stretched_net(turned, training=False), tf.float32), D4_ORDER)
        upright = [dihedral_inverse(result, code) for code, result in enumerate(results)]
        result = tf.add_n(upright) / D4_ORDER
        own, asked = learned_output_head(self.network), learned_output_head(model)
        if own is not None and asked is not None:
            clip = SINH_STRETCH_CLIP
            result = tf.asinh(own.knees() / asked.knees() * tf.sinh(tf.clip_by_value(result, -clip, clip)))
        return tf.stop_gradient(result)

    # -- the network's view --

    def harder_views(self, real_e: tf.Tensor, code: tf.Tensor) -> tf.Tensor:
        """Return harder versions of real crops, followed by harder versions of the crops turned by ``code``.

        Parameters
        ----------
        real_e : tf.Tensor, shape (N, S, S, C), electrons
        code : tf.Tensor
            Element of D4, see :func:`~euclid_polish.training.equivariance.step_code`.

        Returns
        -------
        tf.Tensor, shape (2 N, S, S, C), electrons
            Pixels that are blank in the crop stay blank.
        """
        views = tf.concat([real_e, dihedral(real_e, code)], axis=0)
        n, bands = tf.shape(views)[0], self._bands
        number = self.drawn.assign_add(1)

        def uniform(which: int, *shape: int) -> tf.Tensor:
            seed = tf.stack([tf.constant(self._seed * 16 + which, tf.int64), number])
            return tf.random.stateless_uniform(tf.stack([n, *shape]), seed, alg="philox")

        harder = views + self._added_noise(n, uniform(0, 4), uniform(1, 1, 1, bands))
        blank = tf.logical_or(tf.equal(views, 0.0), self._patches(uniform(2, 6), bands))
        return tf.where(blank, tf.zeros_like(harder), harder)

    def _added_noise(self, n: tf.Tensor, where: tf.Tensor, size: tf.Tensor) -> tf.Tensor:
        """Cut a piece out of a random noise field for every view and scale it for every band."""
        side = self._crop
        field = tf.gather(self._noise, _whole(where[:, 0], NOISE_FIELDS))
        first = _whole(where[:, 1:3], (_FIELD_SIDE - 1) * side + 1)
        pixels = first[:, :, None] + tf.range(side)[None, None, :]
        rows = tf.gather(field, pixels[:, 0], axis=1, batch_dims=1)
        piece = tf.gather(rows, pixels[:, 1], axis=2, batch_dims=1)
        sign = tf.where(where[:, 3] < 0.5, -1.0, 1.0)
        return tf.reshape(sign, [n, 1, 1, 1]) * ADDED_NOISE * size * piece

    def _patches(self, draw: tf.Tensor, bands: int) -> tf.Tensor:
        """Return True in the blank patch of every view that has one."""
        shortest, longest = TEACHER_PATCH_PX
        sides = shortest + _whole(draw[:, 0:2], longest - shortest + 1)
        first = tf.cast(draw[:, 2:4] * tf.cast(self._crop - sides + 1, tf.float32), tf.int32)
        pixel = tf.range(self._crop)[None, :]
        rows, columns = ((pixel >= first[:, k:k + 1]) & (pixel < (first + sides)[:, k:k + 1])
                         for k in range(2))
        band = tf.range(bands)[None, :] == _whole(draw[:, 4:5], bands)
        has_one = draw[:, 5] < PATCH_PROB
        return (rows[:, :, None, None] & columns[:, None, :, None] & band[:, None, None, :]
                & has_one[:, None, None, None])

    def describe(self) -> str:
        """Return the teacher in words, for the log."""
        shortest, longest = TEACHER_PATCH_PX
        return (f"compared with a teacher: the weights averaged over {AVERAGED_STEPS:,} steps, its results "
                f"over {D4_ORDER} orientations; the network sees up to {ADDED_NOISE:g} times the median "
                f"noise more and, in {100 * PATCH_PROB:g}% of the views, a blank patch of {shortest} to "
                f"{longest} LR px in one band")


def _whole(uniform: tf.Tensor, below: int) -> tf.Tensor:
    """Turn uniform numbers in [0, 1) into whole numbers from 0 to ``below`` - 1."""
    return tf.minimum(tf.cast(uniform * float(below), tf.int32), below - 1)
