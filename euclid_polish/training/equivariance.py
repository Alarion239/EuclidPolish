"""A training penalty on real sky, which has no truth: turning the input must turn the output.

For a network ``f`` and every flip or quarter turn ``g`` (the eight elements of the group D4), the result for
a turned image should be the turned result, ``f(g x) = g f(x)``. Averaging the eight orientations at
inference enforces that; this penalty asks for it during training, on random crops of real low-resolution
images::

    penalty = mean((y(x) - g^-1 y(g x))^2)

* ``y`` is the stretched output of the network before its learned-knee head (:func:`pre_head_view`). A mean
  square of ``y`` gives a small gap a small gradient, which the reconstruction loss, a geometric mean over
  channels, would not. It also sees past the clip in the head, where two electron images could agree by being
  saturated.
* Both terms carry gradients, and one forward pass computes both. ``g`` takes the seven elements other than
  the identity in turn, one per step (:func:`step_code`).
* The weight grows from 0 during a stretch of the run (:func:`ramp_weight`), so that the network first learns
  from the pairs with a truth.

The penalty does not move the optimum: training draws the orientation of PSFs and scenes at random, so the
best estimator for the training distribution is itself equivariant.

Two places are not charged (:func:`penalty_mask`):

* **Around blank input pixels.** Leaving a blank patch on a bright core empty in the output is trivially
  equivariant, so the penalty would reward it.
* **The border of a crop.** Padding treats the four edges differently, so the gap between orientations is
  largest there, and the penalty would leave a rim.

With artifacts (:func:`with_pasted_artefacts`), the turned copy is one of the crop with single-band artifacts
pasted into it, ``f(g (x + a))``. Its result must be that of the crop without them, so the penalty also
teaches the network, on real sky, to leave them out. Near a pasted pixel the result for the untouched crop is
the reference and gets no gradient: it is the better one of the two.

An element is written as an optional transpose followed by optional flips of the height and the width. The
three bits of ``code`` in 0 to 7 select them, and code 0 is the identity. Square crops with an even side keep
every element exact on both the input and the output grid.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable

import numpy as np
import tensorflow as tf

from euclid_polish.sky.observation.nisp_artefacts import load_library
from euclid_polish.training.python_calls import PYTHON_CALLS

#: Number of elements of D4. Code 0 is the identity.
D4_ORDER = 8
#: Real tiles that validation measures the penalty on and that training never sees, at most.
HELD_OUT_TILES = 32
#: The same with the grid penalty: faint light fills only 2% of the windows.
HELD_OUT_TILES_GRID = 128
#: The held-out share of a file with fewer than 20 times as many tiles.
HELD_OUT_SHARE = 0.05
#: LR pixels. How far from a pasted artifact the untouched crop is the reference: one arcsecond.
ARTEFACT_REACH_PX = 10


def _bits(code: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    code = tf.cast(code, tf.int32)
    return (tf.bitwise.bitwise_and(code, 1) > 0,
            tf.bitwise.bitwise_and(code, 2) > 0,
            tf.bitwise.bitwise_and(code, 4) > 0)


def _transpose(x: tf.Tensor) -> tf.Tensor:
    return tf.transpose(x, [0, 2, 1, 3])


def dihedral(x: tf.Tensor, code: tf.Tensor | int) -> tf.Tensor:
    """Turn a batch of square images of shape ``(N, S, S, C)`` by the element ``code`` in 0 to 7."""
    transpose, flip_h, flip_w = _bits(tf.convert_to_tensor(code))
    x = tf.where(transpose, _transpose(x), x)
    x = tf.where(flip_h, tf.reverse(x, [1]), x)
    return tf.where(flip_w, tf.reverse(x, [2]), x)


def dihedral_inverse(x: tf.Tensor, code: tf.Tensor | int) -> tf.Tensor:
    """Undo :func:`dihedral` with the same ``code``."""
    transpose, flip_h, flip_w = _bits(tf.convert_to_tensor(code))
    x = tf.where(flip_w, tf.reverse(x, [2]), x)
    x = tf.where(flip_h, tf.reverse(x, [1]), x)
    return tf.where(transpose, _transpose(x), x)


def step_code(step: tf.Tensor) -> tf.Tensor:
    """Return the element of a training step: 1 to 7 in turn."""
    return tf.cast(1 + tf.math.floormod(tf.cast(step, tf.int64), D4_ORDER - 1), tf.int32)


def ramp_weight(step: tf.Tensor | int, weight: float, start: int, full: int) -> tf.Tensor:
    """Return the weight of the penalty at ``step``.

    It is 0 up to ``start``, grows linearly to ``weight`` at ``full``, and stays there. With ``full <=
    start`` it jumps at ``start``.
    """
    step = tf.cast(step, tf.float32)
    if int(full) > int(start):
        frac = tf.clip_by_value((step - float(start)) / float(int(full) - int(start)), 0.0, 1.0)
    else:
        frac = tf.cast(step >= float(start), tf.float32)
    return tf.constant(float(weight), tf.float32) * frac


def pre_head_view(model: tf.keras.Model) -> tf.keras.Model:
    """Return the network without its learned-knee head, sharing the variables: it outputs stretched values.

    A network without such a head is returned as it is.
    """
    head = model.layers[-1]
    if type(head).__name__ != "LearnedOutputKnee":
        return model
    return type(model)(model.inputs, head.input, name=f"{model.name}_pre_head")


def penalty_mask(real_e: tf.Tensor, *, border: int, blank_margin: int) -> tf.Tensor:
    """Return 1 where the penalty is charged and 0 elsewhere, on the input grid.

    Parameters
    ----------
    real_e : tf.Tensor, shape (N, S, S, C), electrons
        Real crops. A pixel that is exactly 0 in any band counts as blank.
    border : int
        LR pixels left out at every edge of a crop.
    blank_margin : int
        LR pixels left out around a blank pixel, in a square neighborhood.

    Returns
    -------
    tf.Tensor of float32, shape (N, S, S, 1)
    """
    x = tf.convert_to_tensor(real_e)
    one_band = x[..., :1]  # pyright: ignore[reportArgumentType]  # the stub knows no "..."
    keep = tf.ones_like(one_band, tf.float32)
    if blank_margin > 0:
        blank = tf.cast(tf.reduce_any(tf.equal(x, 0.0), axis=-1, keepdims=True), tf.float32)
        size = 2 * int(blank_margin) + 1
        near = tf.nn.max_pool2d(blank, ksize=size, strides=1, padding="SAME")
        keep = keep * (1.0 - near)
    if border > 0:
        side_h, side_w = tf.shape(x)[1], tf.shape(x)[2]
        rows = tf.range(side_h)
        cols = tf.range(side_w)
        inner_r = tf.cast((rows >= border) & (rows < side_h - border), tf.float32)
        inner_c = tf.cast((cols >= border) & (cols < side_w - border), tf.float32)
        keep = keep * (inner_r[None, :, None, None] * inner_c[None, None, :, None])
    return keep


def artefact_reach(real_e: tf.Tensor, pasted_e: tf.Tensor) -> tf.Tensor:
    """Return True within :data:`ARTEFACT_REACH_PX` of a pasted pixel, shape ``(N, S, S, 1)``.

    Parameters
    ----------
    real_e, pasted_e : tf.Tensor, shape (N, S, S, C), electrons
        The crops without and with artifacts.
    """
    pasted = tf.cast(tf.reduce_any(tf.not_equal(real_e, pasted_e), axis=-1, keepdims=True), tf.float32)
    return tf.nn.max_pool2d(pasted, ksize=2 * ARTEFACT_REACH_PX + 1, strides=1, padding="SAME") > 0.0


class RealEquivariance:
    """The penalty of the module docstring, for one network.

    Parameters
    ----------
    input_stretch : callable
        Turns a batch of LR crops in electrons into the input of the network.
    source : str
        Where the crops come from, for the log.
    border, blank_margin : int
        LR pixels that are not charged, see :func:`penalty_mask`.
    """

    def __init__(self, input_stretch: Callable[[tf.Tensor], tf.Tensor], *, source: str = "",
                 border: int = 0, blank_margin: int = 0):
        if int(border) < 0 or int(blank_margin) < 0:
            raise ValueError(f"the mask's border and blank margin must be non-negative, got "
                             f"{border!r}, {blank_margin!r}")
        self.input_stretch = input_stretch
        self.source = str(source)
        self.border = int(border)
        self.blank_margin = int(blank_margin)

    def penalty(self, net: tf.keras.Model, real_e: tf.Tensor, code: tf.Tensor,
                pasted_e: tf.Tensor | None = None) -> tf.Tensor:
        """Return the penalty of a batch of real crops.

        Parameters
        ----------
        net : tf.keras.Model
            Outputs stretched values (:func:`pre_head_view`).
        real_e : tf.Tensor, shape (N, S, S, C), electrons
        code : tf.Tensor
            Element of D4, see :func:`step_code`.
        pasted_e : tf.Tensor, optional
            The crops with artifacts (:func:`with_pasted_artefacts`), which are turned in their place.
        """
        return self.penalty_of(real_e, self.outputs(net, real_e, code, pasted_e), code, pasted_e=pasted_e)

    def outputs(self, net: tf.keras.Model, real_e: tf.Tensor, code: tf.Tensor,
                pasted_e: tf.Tensor | None = None) -> tf.Tensor:
        """Return the output for the crops of :meth:`penalty`, followed by that for the turned crops."""
        x = self.input_stretch(real_e)
        other = x if pasted_e is None else self.input_stretch(pasted_e)
        return tf.cast(net(tf.concat([x, dihedral(other, code)], axis=0), training=True), tf.float32)

    def outputs_of(self, net: tf.keras.Model, views_e: tf.Tensor) -> tf.Tensor:
        """Return the output for crops that are turned already, such as those of a teacher."""
        return tf.cast(net(self.input_stretch(views_e), training=True), tf.float32)

    def penalty_of(self, real_e: tf.Tensor, both: tf.Tensor, code: tf.Tensor,
                   target: tf.Tensor | None = None, *, pasted_e: tf.Tensor | None = None) -> tf.Tensor:
        """Return the :meth:`penalty` of the :meth:`outputs`.

        With ``target``, the result of a teacher (:mod:`euclid_polish.training.teacher`) for the crops, both
        halves of the outputs are compared with it and not with each other.
        """
        n = tf.shape(real_e)[0]
        if target is None:
            upright = both[:n]
            if pasted_e is not None:
                near = artefact_reach(real_e, pasted_e)
                factor = tf.shape(upright)[1] // tf.shape(near)[1]
                near = tf.repeat(tf.repeat(near, factor, axis=1), factor, axis=2)
                upright = tf.where(near, tf.stop_gradient(upright), upright)
            gap = upright - dihedral_inverse(both[n:], code)
        else:
            upright = tf.concat([both[:n], dihedral_inverse(both[n:], code)], axis=0)
            gap = upright - tf.tile(target, [2, 1, 1, 1])
            real_e = tf.tile(real_e, [2, 1, 1, 1])
        if not (self.border or self.blank_margin):
            return tf.reduce_mean(tf.square(gap))
        keep = penalty_mask(real_e, border=self.border, blank_margin=self.blank_margin)
        factor = tf.shape(gap)[1] // tf.shape(keep)[1]
        keep = tf.repeat(tf.repeat(keep, factor, axis=1), factor, axis=2)
        total = tf.reduce_sum(keep * tf.square(gap))
        count = tf.reduce_sum(keep) * tf.cast(tf.shape(gap)[-1], tf.float32)
        return tf.math.divide_no_nan(total, count)

    def squares_and_counts(self, net: tf.keras.Model, real_e: tf.Tensor,
                           observe: Callable[[tf.Tensor, tf.Tensor], None] | None = None,
                           pasted_e: tf.Tensor | None = None) -> tuple[tf.Tensor, tf.Tensor]:
        """Return, for every real crop, the sum of the squared gaps and the number of charged values.

        The squares are averaged over the seven elements other than the identity. The sum over the crops,
        divided by that of the counts, is the :meth:`penalty` of all crops, averaged over its codes.

        Parameters
        ----------
        net : tf.keras.Model
            Outputs stretched values (:func:`pre_head_view`).
        real_e : tf.Tensor, shape (N, S, S, C), electrons
        observe : callable, optional
            ``observe(seen_e, output)`` is called for the crops in each of the eight orientations. ``seen_e``
            is without the artifacts.
        pasted_e : tf.Tensor, optional
            The crops with artifacts, which are turned in their place.

        Returns
        -------
        squares, counts : tf.Tensor, shape (N,)
        """
        x = self.input_stretch(real_e)
        upright = tf.cast(net(x, training=False), tf.float32)
        if observe is not None:
            observe(real_e, upright)
        keep = penalty_mask(real_e, border=self.border, blank_margin=self.blank_margin)
        factor = tf.shape(upright)[1] // tf.shape(keep)[1]
        keep = tf.repeat(tf.repeat(keep, factor, axis=1), factor, axis=2)
        other = x if pasted_e is None else self.input_stretch(pasted_e)
        squares = tf.zeros(tf.shape(x)[0])
        for code in range(1, D4_ORDER):
            turned = tf.cast(net(dihedral(other, code), training=False), tf.float32)
            if observe is not None:
                observe(dihedral(real_e, code), turned)
            gap = upright - dihedral_inverse(turned, code)
            squares += tf.reduce_sum(keep * tf.square(gap), axis=[1, 2, 3]) / (D4_ORDER - 1)
        counts = tf.reduce_sum(keep, axis=[1, 2, 3]) * tf.cast(tf.shape(upright)[-1], tf.float32)
        return squares, counts

    def describe(self) -> str:
        """Return the penalty in words, for the log."""
        mask = (f", masked: {self.border} LR px border, {self.blank_margin} LR px around blank "
                f"input pixels" if self.border or self.blank_margin else "")
        return ("f(g·x) = g·f(x) on real crops: MSE of the stretched output before the "
                "knee head, g = D4 element 1..7 by step" + mask
                + (f", from {self.source}" if self.source else ""))


# --------------------------------------------------------------------------- #
# the real crops
# --------------------------------------------------------------------------- #

def load_real_tiles(path: str) -> np.ndarray:
    """Open a ``.npy`` file of real LR tiles without reading it into memory.

    Parameters
    ----------
    path : str
        Float32 electrons, shape ``(N, S, S, 4)``. All pixels must be finite, which is not checked: the file
        can have several GB.

    Raises
    ------
    FileNotFoundError
        If there is no such file.
    ValueError
        If the array has another shape or type.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"real-equivariance tiles not found: {path}")
    tiles = np.load(path, mmap_mode="r")
    if tiles.ndim != 4 or tiles.shape[-1] != 4 or tiles.shape[1] != tiles.shape[2]:
        raise ValueError(f"real tiles must be (N, S, S, 4), got {tiles.shape}")
    if tiles.dtype != np.float32:
        raise ValueError(f"real tiles must be float32, got {tiles.dtype}")
    return tiles


def tile_positions(path: str, n_tiles: int) -> np.ndarray | None:
    """Read where on the sky the tiles of a file lie, from the ``.json`` with the same name next to it.

    ``scripts/build_real_equivariance_tiles.py`` writes that file.

    Returns
    -------
    ndarray, shape (n_tiles, 2), deg, or None
        Right ascension and declination of the centers. None without the ``.json``.

    Raises
    ------
    ValueError
        If the ``.json`` cannot be read or describes another number of tiles.
    """
    manifest = os.path.splitext(path)[0] + ".json"
    if not os.path.isfile(manifest):
        return None
    try:
        with open(manifest, encoding="utf-8") as handle:
            positions = [(float(tile["ra"]), float(tile["dec"])) for tile in json.load(handle)["tiles"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{manifest} does not give the positions of the real tiles as "
                         "scripts/build_real_equivariance_tiles.py writes them "
                         f"({type(error).__name__}: {error})") from error
    if len(positions) != n_tiles:
        raise ValueError(f"{manifest} describes {len(positions)} tiles, but {path} holds {n_tiles}")
    return np.array(positions, np.float64)


def check_real_tiles(path: str, crop: int) -> None:
    """Raise what a run on the tiles of ``path`` with crops of ``crop`` LR pixels would, before it starts."""
    tiles = load_real_tiles(path)
    _check_crop(crop, int(tiles.shape[1]))
    tile_positions(path, tiles.shape[0])


def _check_crop(crop: int, side: int) -> None:
    if crop % 2 or crop > side:
        raise ValueError(f"crop must be even and at most the tile side {side}, got {crop}")


def hold_out(n_tiles: int, positions_deg: np.ndarray | None = None, tile_side_deg: float = 0.0, *,
             most: int = HELD_OUT_TILES) -> tuple[np.ndarray, np.ndarray]:
    """Split the tiles of a file into those that training draws from and those that only validation sees.

    The last tiles of the file are held out: 5% of them, at least one and at most ``most``. The
    lab's file holds random places on the sky in the order they were drawn, so its end is a fair sample, but
    a few of the places overlap. Tiles that can overlap a held-out one are therefore left out of training too,
    if the positions are known. In a file without positions, neighbors should follow each other, so that only
    the edge of the block can overlap.

    Parameters
    ----------
    n_tiles : int
    positions_deg : ndarray, shape (n_tiles, 2), optional
        Right ascension and declination of the centers.
    tile_side_deg : float
        Side of a tile on the sky.
    most : int

    Returns
    -------
    training, held_out : ndarray of int
        Positions in the file, in ascending order.

    Raises
    ------
    ValueError
        If no tile is left for training.
    """
    count = min(int(most), max(1, round(HELD_OUT_SHARE * n_tiles)))
    training, held_out = np.arange(n_tiles - count), np.arange(n_tiles - count, n_tiles)
    if positions_deg is not None and training.size:
        ra, dec = np.radians(positions_deg).T
        east = (ra[training, None] - ra[None, held_out] + np.pi) % (2 * np.pi) - np.pi
        apart = np.hypot(east * np.cos(dec[None, held_out]), dec[training, None] - dec[None, held_out])
        # Two squares of any orientation can touch up to the diagonal of one.
        training = training[np.degrees(apart).min(axis=1) > np.sqrt(2.0) * tile_side_deg]
    if not training.size:
        raise ValueError(f"validation holds out {count} of the {n_tiles} real tiles, which leaves none for "
                         "training; use more tiles, or checkpoint_metric='psnr', which needs none")
    return training, held_out


def central_crops(tiles: np.ndarray, indices: np.ndarray, crop: int) -> np.ndarray:
    """Return the middle ``crop`` pixels of the tiles at ``indices``, shape ``(N, crop, crop, C)``."""
    first = (int(tiles.shape[1]) - int(crop)) // 4 * 2
    return np.stack([np.asarray(tiles[i, first:first + crop, first:first + crop], np.float32)
                     for i in indices])


def real_crop_dataset(tiles: np.ndarray, *, crop: int, batch_size: int,
                      seed: int, indices: np.ndarray | None = None) -> tf.data.Dataset:
    """Return an endless stream of random crops from random tiles.

    Parameters
    ----------
    tiles : ndarray, shape (N, S, S, C), electrons
    crop : int
        Side of a crop, LR pixels, an even number.
    batch_size : int
    seed : int
        Fixes the crops of the first iterator; a further one goes on with the same random generator.
    indices : ndarray of int, optional
        The tiles to draw from. Default: all.

    Returns
    -------
    tf.data.Dataset of tf.Tensor, shape (batch_size, crop, crop, C), electrons
        Not turned at random: the penalty does that.
    """
    drawn = np.arange(tiles.shape[0]) if indices is None else indices
    n, side = len(drawn), int(tiles.shape[1])
    crop = int(crop)
    _check_crop(crop, side)
    rng = np.random.default_rng(seed)

    span = (side - crop) // 2 + 1

    def draw(_number: np.ndarray) -> np.ndarray:
        with PYTHON_CALLS:
            i = int(drawn[rng.integers(n)])
            y, x = (int(v) * 2 for v in rng.integers(span, size=2))
            return np.asarray(tiles[i, y:y + crop, x:x + crop, :], np.float32)

    def load(number: tf.Tensor) -> tf.Tensor:
        return tf.ensure_shape(tf.numpy_function(draw, [number], tf.float32), (crop, crop, tiles.shape[-1]))

    # One crop at a time: the crops share one random generator. ``from_generator`` would call Python once more
    # when its iterator is destroyed, and so hang a script at its end.
    return (tf.data.Dataset.counter()
            .map(load)
            .batch(int(batch_size), drop_remainder=True))


def paste_artefacts(crops: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a copy of real crops, shape ``(N, S, S, 4)``, with single-band artifacts pasted into each.

    See :meth:`ArtefactLibrary.inject <euclid_polish.sky.observation.nisp_artefacts.ArtefactLibrary.inject>`.
    """
    library = load_library()
    return np.stack([library.inject(crop, rng, masked=False) for crop in crops])


def with_pasted_artefacts(crops: tf.data.Dataset, *, seed: int) -> tf.data.Dataset:
    """Return the batches of :func:`real_crop_dataset`, each with its copy with artifacts.

    ``seed`` fixes the artifacts of the first iterator. They have a random generator of their own, so the
    crops are those of a run without artifacts.
    """
    rng = np.random.default_rng(seed)

    def paste(batch: np.ndarray) -> np.ndarray:
        with PYTHON_CALLS:
            return paste_artefacts(batch, rng)

    def both(batch: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return batch, tf.ensure_shape(tf.numpy_function(paste, [batch], tf.float32), batch.shape)

    return crops.map(both)
