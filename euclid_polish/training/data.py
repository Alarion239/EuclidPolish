"""Where training examples come from.

A :class:`TrainingData` gives a network its training stream and its validation set, both as aligned pairs of a
low-resolution (LR) input and a high-resolution (HR) target in electrons:

* :class:`SimulatedPairs` observes clean scenes with a forward model, anew on every visit;
* :class:`ArrayPairs` takes finished pairs from memory;
* :class:`RecordPairs` reads the TFRecord files that the generation step writes.

Any other source is a subclass with :attr:`~TrainingData.instrument` and the two dataset methods.

All randomness is drawn from numbered streams: a training example depends on the seed and on its own number,
not on the thread that makes it or on how many there are. The order of crops also goes through a ``tf.data``
shuffle, which mixes in the global seed of TensorFlow.
"""

from __future__ import annotations

import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import cached_property, lru_cache, partial
from typing import Any

import numpy as np
import tensorflow as tf

from euclid_polish.forward.base import ObservationModel
from euclid_polish.image import Image, Role
from euclid_polish.image.tfio import parse_example
from euclid_polish.image.units import electron_array
from euclid_polish.instrument import EUCLID, GRID_SCALE_RTOL, Instrument
from euclid_polish.training.augmentation import blur_target_tf, cut_random_pair, random_crop, random_dihedral
from euclid_polish.training.python_calls import PYTHON_CALLS
from euclid_polish.training.settings import SceneSettings
from euclid_polish.training.target_blur import blur_target_array, validate_target_fwhm_arcsec

__all__ = ["ArrayPairs", "RecordPairs", "SimulatedPairs", "TrainingData", "read_record_pairs"]

logger = logging.getLogger(__name__)

#: One aligned example: LR input ``(h, w, C)`` and HR target ``(scale * h, scale * w, C)``.
Pair = tuple[np.ndarray, np.ndarray]

#: Records held for shuffling. A field of 512 HR pixels takes 5 MB, so this is the main memory cost.
_RECORD_SHUFFLE = 200

#: Scenes whose crops are mixed before batching, so that a batch is not one exposure.
_SCENES_IN_SHUFFLE = 16

#: Side of a training crop of stored record pairs, HR pixels (48 LR pixels). Smaller than the receptive field
#: of the default network, ~69 LR pixels. Crops of the live forward model take their side from the setting
#: ``hr_crop_size``.
DEFAULT_HR_CROP_SIZE = 96

#: Batches the input pipelines prefetch. Fixed, because ``prefetch(AUTOTUNE)`` doubles its buffer each time an
#: input-bound run drains it and never shrinks it, until the host runs out of memory.
TRAIN_PREFETCH_BATCHES = 2


class TrainingData(ABC):
    """A source of training and validation pairs.

    Both datasets yield batches ``(lr, hr)`` of float32 electrons, bands in the order of :attr:`instrument`:
    ``lr`` has shape ``(B, h, w, C)`` and ``hr`` has shape ``(B, scale * h, scale * w, C)``. They are not
    stretched; the model applies its own asinh stretch.
    """

    @property
    @abstractmethod
    def instrument(self) -> Instrument:
        """The bands in channel order and the two pixel grids."""

    @property
    def scale(self) -> int:
        """Number of HR pixels along the side of one LR pixel."""
        return self.instrument.rebin

    @property
    def target_fwhm_arcsec(self) -> float | None:
        """FWHM in arcsec of the Gaussian that smooths the HR targets, None if the source does not know it."""
        return None

    @abstractmethod
    def train_dataset(self, *, batch_size: int, seed: int | None = None) -> tf.data.Dataset:
        """The training stream: endless, shuffled and augmented.

        Parameters
        ----------
        batch_size : int
            Pairs per batch.
        seed : int, optional
            Seed of the order, the crops and whatever else is random. None draws a new one.

        Returns
        -------
        tf.data.Dataset of (lr, hr), electrons
            Every crop has the same size, and the static shape of the dataset states it: after a
            ``tf.numpy_function`` or a crop at a random position, set it with ``tf.ensure_shape``. Training
            refuses a dataset without it.
        """

    @abstractmethod
    def validation_dataset(self, *, batch_size: int) -> tf.data.Dataset:
        """The validation set: finite, the same on every call, whole fields without augmentation.

        Parameters
        ----------
        batch_size : int
            Pairs per batch. The last batch may be smaller.

        Returns
        -------
        tf.data.Dataset of (lr, hr), electrons
        """

    def describe(self) -> dict[str, Any]:
        """What this data is, as plain JSON values, for the record of a training run."""
        return {
            "source": type(self).__name__,
            "instrument": self.instrument.name,
            "bands": list(self.instrument.band_names),
            "scale": self.scale,
            "target_fwhm_arcsec": self.target_fwhm_arcsec,
        }


class ArrayPairs(TrainingData):
    """Finished (LR, HR) pairs held in memory.

    Use it for pairs that were simulated elsewhere, or for real observations with a deeper, sharper image of
    the same sky.

    Parameters
    ----------
    lr : ndarray, shape (N, h, w, C), or sequence of ndarray or Image of shape (h, w, C), electrons
        Network inputs, bands in the order of ``instrument``. The fields of a sequence may differ in size. Set
        pixels without data to 0. An astropy Quantity, or a sequence of CCDData, is converted to electrons, or
        refused if its unit is not convertible, such as ADU or electrons per second.
    hr : ndarray, shape (N, scale * h, scale * w, C), or sequence, electrons
        Targets of the same sky: HR pixel ``(scale * i, scale * j)`` starts where LR pixel ``(i, j)`` starts.
    validation : float, int or (lr, hr)
        The validation set: a fraction of the fields, a number of fields, or a separate pair of arrays. Fields
        taken from ``lr`` and ``hr`` are chosen at random and never used for training;
        :attr:`validation_indices` names them.
    hr_crop : int, HR pixels
        Side of the square training crops, a multiple of the scale.
    crops_per_field : int, optional
        How often one field is cropped before every field has had its turn. The default follows the area: as
        many crops as fit side by side, so that a large field is seen more often than a small one.
    augment : bool
        Rotate by multiples of 90 degrees and flip at random. Turn it off if all observations share one PSF
        orientation and the network should learn that orientation.
    instrument : Instrument
        Bands and pixel grids. For another scale or other bands pass your own, for example
        ``EUCLID.replace(hr_scale_arcsec=0.025)``.
    validation_seed : int
        Seed of the choice of the validation fields.

    Raises
    ------
    ValueError
        If the arrays do not fit together or the instrument, contain NaN or infinity, are smaller than a crop,
        or leave no field to train or to validate on.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> hr = rng.normal(size=(10, 64, 64, 4))
    >>> lr = hr.reshape(10, 32, 2, 32, 2, 4).sum(axis=(2, 4))
    >>> data = ArrayPairs(lr, hr, validation=2, hr_crop=32)
    >>> lr_batch, hr_batch = next(iter(data.train_dataset(batch_size=4, seed=1)))
    >>> tuple(lr_batch.shape), tuple(hr_batch.shape)
    ((4, 16, 16, 4), (4, 32, 32, 4))
    """

    def __init__(
        self,
        lr: np.ndarray | Sequence[np.ndarray | Image],
        hr: np.ndarray | Sequence[np.ndarray | Image],
        *,
        validation: float | int | tuple[Any, Any] = 0.1,
        hr_crop: int = SceneSettings.hr_crop_size,
        crops_per_field: int | None = None,
        augment: bool = True,
        instrument: Instrument = EUCLID,
        validation_seed: int = 0,
    ) -> None:
        self._instrument = instrument
        self._hr_crop = _checked_crop(hr_crop, instrument)
        if crops_per_field is not None:
            _check_count("crops_per_field", crops_per_field)
        self._augment = bool(augment)
        fields = _checked_fields(lr, hr, instrument, "")
        #: Positions in ``lr`` and ``hr`` of the fields held out for validation, empty if given apart.
        self.validation_indices: tuple[int, ...] = ()
        if isinstance(validation, (tuple, list)):
            if len(validation) != 2:
                raise ValueError(f"validation must be a pair (lr, hr), got {len(validation)} items")
            self._validation = _checked_fields(*validation, instrument, "validation ")
            self._train = fields
        else:
            self.validation_indices = _held_out(len(fields), validation, _Streams(validation_seed))
            held = set(self.validation_indices)
            self._validation = [fields[i] for i in self.validation_indices]
            self._train = [pair for i, pair in enumerate(fields) if i not in held]
        for _, target in self._train:
            _check_crop_fits(target, self._hr_crop)
        repeats = [crops_per_field or (target.shape[0] // hr_crop) * (target.shape[1] // hr_crop)
                   for _, target in self._train]
        self._visits = np.repeat(np.arange(len(self._train)), repeats)

    @property
    def instrument(self) -> Instrument:
        return self._instrument

    def train_dataset(self, *, batch_size: int, seed: int | None = None) -> tf.data.Dataset:
        _check_count("batch_size", batch_size)
        streams = _Streams(seed)
        order = _ShuffledPasses(self._visits, streams)

        def example(number: int) -> Pair:
            lr, hr = self._train[order(number)]
            lr, hr = cut_random_pair(lr, hr, self._hr_crop, self.scale, streams.generator(_EXAMPLE, number),
                                     dihedral=self._augment)
            return lr[None], hr[None]

        crops = _crop_stream(example, 1, self._hr_crop, self._instrument, workers=None)
        return _endless_batches(crops, batch_size)

    def validation_dataset(self, *, batch_size: int) -> tf.data.Dataset:
        _check_count("batch_size", batch_size)
        return _whole_field_batches(self._validation, batch_size)

    def describe(self) -> dict[str, Any]:
        return super().describe() | {
            "train_fields": len(self._train),
            "validation_fields": len(self._validation),
            "validation_indices": list(self.validation_indices),
            "hr_crop": self._hr_crop,
            "crops_per_pass": len(self._visits),
            "augment": self._augment,
        }

    def __repr__(self) -> str:
        return (f"ArrayPairs({len(self._train)} training and {len(self._validation)} validation fields, "
                f"{self._instrument.name} bands={','.join(self._instrument.band_names)}, scale={self.scale}, "
                f"hr_crop={self._hr_crop})")


class SimulatedPairs(TrainingData):
    """Clean scenes observed by a forward model while the network trains.

    Every visit of a scene is a new exposure: the PSF, the noise and the artifacts are drawn again, on the
    whole scene, and then ``crops_per_scene`` crops are cut from it. Light from outside a crop therefore
    reaches it as on the sky.

    Parameters
    ----------
    scenes : object, callable or sequence
        Where clean scenes come from, in electrons on the HR grid of the instrument:

        * an object with ``draw_with_stars(rng=...)`` or ``draw(rng=...)``, such as
          :class:`~euclid_polish.sky.generation.sersic_scenes.SersicScenes`: each visit draws a new scene;
        * a function that takes a ``numpy.random.Generator`` and returns a scene: the same;
        * an array of shape ``(N, H, W, C)`` or a sequence of scenes: a fixed pool, visited in random order.

        A scene is an :class:`~euclid_polish.image.Image`, an array of shape ``(H, W, C)``, or a pair
        ``(scene, stars)`` with the point sources on a plane of their own.
    forward : ObservationModel
        The telescope. Its ``instrument`` sets the bands and the scale.
    validation : int
        Number of validation scenes. They are observed once and kept. From a pool they are chosen at random
        and never used for training; :attr:`validation_indices` names them.
    crops_per_scene : int
        Training crops cut from one observation.
    hr_crop : int, HR pixels
        Side of the square training crops, a multiple of the scale.
    augment : bool
        Rotate by multiples of 90 degrees and flip at random. Turn it off if the PSF of ``forward`` has one
        fixed orientation that the network should learn.
    target_fwhm_arcsec : float, arcsec
        FWHM of the Gaussian that smooths the truth into the target, which bounds the resolution the network
        is asked for. 0 trains on the unsmoothed truth, where a star is a single pixel.
    workers : int, optional
        Scenes simulated at the same time, in threads. The default lets TensorFlow choose. The examples do not
        depend on it.
    validation_seed : int
        Seed of the validation set, of the choice as well as of the simulation.

    Notes
    -----
    A batch of B pairs costs ``B / crops_per_scene`` scenes and observations, so ``crops_per_scene`` trades
    variety for speed. The first batch waits until a shuffle buffer of 16 scenes is full. If drawing a scene
    is slower than observing it, draw a pool once, ``[source.draw(rng=i) for i in range(200)]``, and pass it.

    Scenes and observations are made in threads of this process: ``scenes`` and ``forward`` are called from
    several threads at once and must not keep state between calls. NumPy and SciPy release the interpreter
    lock in their heavy parts; pure Python code does not and gains nothing from more workers.

    Each example has a random stream of its own, split between the scene, the observation and the crops. Two
    forward models given the same seed therefore see the same scenes.

    Examples
    --------
    >>> data = SimulatedPairs(SersicScenes(size=256), forward, validation=8, hr_crop=128)    # doctest: +SKIP
    >>> lr, hr = next(iter(data.train_dataset(batch_size=4, seed=1)))                        # doctest: +SKIP
    """

    def __init__(
        self,
        scenes: Any,
        forward: ObservationModel,
        *,
        validation: int = 8,
        crops_per_scene: int = SceneSettings.crops_per_field,
        hr_crop: int = SceneSettings.hr_crop_size,
        augment: bool = True,
        target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec,
        workers: int | None = None,
        validation_seed: int = 0,
    ) -> None:
        if not isinstance(forward, ObservationModel):
            raise TypeError(f"forward must be an ObservationModel with an observe() method, got "
                            f"{type(forward).__name__}")
        _check_count("validation", validation)
        _check_count("crops_per_scene", crops_per_scene)
        if workers is not None:
            _check_count("workers", workers)
        self._forward = forward
        self._hr_crop = _checked_crop(hr_crop, forward.instrument)
        self._crops_per_scene = int(crops_per_scene)
        self._augment = bool(augment)
        self._target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
        self._workers = workers
        self._n_validation = int(validation)
        self._validation_streams = _Streams(validation_seed)
        self._validation_seed = int(validation_seed)
        self._scenes = scenes
        self._draw = _scene_drawer(scenes)
        #: Positions in the pool of the scenes held out for validation, empty if scenes are drawn anew.
        self.validation_indices: tuple[int, ...] = ()
        self._train_scenes = np.arange(0)
        if self._draw is None:
            self.validation_indices = _held_out(len(scenes), self._n_validation, self._validation_streams)
            self._train_scenes = np.setdiff1d(np.arange(len(scenes)), self.validation_indices)

    @property
    def instrument(self) -> Instrument:
        return self._forward.instrument

    @property
    def target_fwhm_arcsec(self) -> float:
        return self._target_fwhm

    def train_dataset(self, *, batch_size: int, seed: int | None = None) -> tf.data.Dataset:
        _check_count("batch_size", batch_size)
        # Runs the caller's code here first, where an exception keeps its type and traceback.
        for _, target in self._validation:
            _check_crop_fits(target, self._hr_crop)
        streams = _Streams(seed)
        order = None if self._draw else _ShuffledPasses(self._train_scenes, streams)

        def example(number: int) -> Pair:
            rng = streams.generator(_EXAMPLE, number)
            lr, hr, rng = self._observe(None if order is None else order(number), rng)
            crops = [cut_random_pair(lr, hr, self._hr_crop, self.scale, rng, dihedral=self._augment)
                     for _ in range(self._crops_per_scene)]
            return np.stack([crop[0] for crop in crops]), np.stack([crop[1] for crop in crops])

        crops = _crop_stream(example, self._crops_per_scene, self._hr_crop, self.instrument, self._workers)
        buffer = max(_SCENES_IN_SHUFFLE * self._crops_per_scene, 4 * batch_size)
        # The stream is read once, so its order may be fixed; another iterator then gives the same batches.
        crops = crops.shuffle(buffer, seed=streams.integer(_SHUFFLE), reshuffle_each_iteration=False)
        return _endless_batches(crops, batch_size)

    def validation_dataset(self, *, batch_size: int) -> tf.data.Dataset:
        _check_count("batch_size", batch_size)
        return _whole_field_batches(self._validation, batch_size)

    @cached_property
    def _validation(self) -> list[Pair]:
        """The validation pairs, simulated on first use."""
        indices = self.validation_indices or (None,) * self._n_validation
        return [self._observe(index, self._validation_streams.generator(_EXAMPLE, number))[:2]
                for number, index in enumerate(indices)]

    def _observe(
        self, index: int | None, rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
        """Observe pool scene ``index`` (a new scene if None): input, target and the stream for the crops."""
        scene_rng, observation_rng, crop_rng = rng.spawn(3)
        drawn = self._draw(scene_rng) if self._draw else self._scenes[index]
        scene, stars = drawn if isinstance(drawn, tuple) else (drawn, None)
        sky = self._as_scene(scene)
        if stars is not None:
            stars = _star_plane(stars, scene.band_names if isinstance(scene, Image) else sky.band_names,
                                self.instrument)
        observation = self._forward.observe(sky, stars=stars, rng=observation_rng)
        lr, truth = _checked_pair(observation.lr, observation.truth, self.instrument,
                                  f"{type(self._forward).__name__}.observe: ")
        if self._target_fwhm > 0.0:
            # Before the crops are cut, so that no crop border acts as an edge of the sky.
            truth = blur_target_array(truth, self._target_fwhm,
                                      pixel_scale_arcsec=self.instrument.hr_scale_arcsec)
        return lr, truth, crop_rng

    def _as_scene(self, scene: Any) -> Image:
        """A drawn scene as an Image with its bands in the order of the instrument."""
        grid = self.instrument
        pixels = _checked_pixels(scene, grid, grid.hr_scale_arcsec, "scene")
        if isinstance(scene, Image):
            return scene.reordered(grid.band_names)
        return Image(pixels, pixel_scale_arcsec=grid.hr_scale_arcsec, band_names=grid.band_names,
                     is_clean=True, role=Role.CLEAN)

    def describe(self) -> dict[str, Any]:
        return super().describe() | {
            "scenes": self._scenes_text(),
            "forward": repr(self._forward),
            "validation_fields": self._n_validation,
            "validation_indices": list(self.validation_indices),
            "validation_seed": self._validation_seed,
            "crops_per_scene": self._crops_per_scene,
            "hr_crop": self._hr_crop,
            "augment": self._augment,
        }

    def _scenes_text(self) -> str:
        if self._draw is None:
            return f"pool of {len(self._scenes)} scenes"
        return getattr(self._scenes, "__qualname__", None) or repr(self._scenes)

    def __repr__(self) -> str:
        scenes = (self._scenes_text() if self._draw is None
                  else getattr(self._scenes, "__qualname__", type(self._scenes).__name__))
        return (f"SimulatedPairs({scenes}, {type(self._forward).__name__}, {self._n_validation} validation "
                f"scenes, {self._crops_per_scene} crops of {self._hr_crop} HR pixels per scene)")


class RecordPairs(TrainingData):
    """Pairs in the TFRecord files that the generation step writes.

    The noise is the one stored in the files: a field looks the same on every visit, apart from the crop and
    the orientation. Each visit gives one crop.

    Parameters
    ----------
    lr_path : str or path
        Training inputs, one field per record, for example ``records/dirty_train.tfrecord``.
    hr_path : str or path
        Training targets in the same order, for example ``records/hr_train.tfrecord``.
    validation : (lr_path, hr_path), optional
        The validation files. The default replaces ``_train.`` by ``_validate.`` in the two training names.
        All their fields must have one size.
    hr_crop : int, HR pixels
        Side of the square training crops, a multiple of the scale.
    augment : bool
        Rotate by multiples of 90 degrees and flip at random.
    target_fwhm_arcsec : float, arcsec
        FWHM of the Gaussian that smooths the stored truth into the target. 0 leaves it as it is.
    instrument : Instrument
        Bands and pixel grids of the files.

    Raises
    ------
    FileNotFoundError
        If a file does not exist.
    ValueError
        If the first record of a pair of files does not fit the other, the instrument or the crop.

    Notes
    -----
    Training shuffles whole fields through a buffer of 200 records, about 1 GB for fields of 512 HR pixels in
    four bands.
    """

    def __init__(
        self,
        lr_path: str | os.PathLike[str],
        hr_path: str | os.PathLike[str],
        *,
        validation: tuple[str | os.PathLike[str], str | os.PathLike[str]] | None = None,
        hr_crop: int = DEFAULT_HR_CROP_SIZE,
        augment: bool = True,
        target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec,
        instrument: Instrument = EUCLID,
    ) -> None:
        self._instrument = instrument
        self._hr_crop = _checked_crop(hr_crop, instrument)
        self._augment = bool(augment)
        self._target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
        self._train_paths = os.fspath(lr_path), os.fspath(hr_path)
        self._validation_paths = (
            (os.fspath(validation[0]), os.fspath(validation[1])) if validation is not None
            else (validation_path(self._train_paths[0]), validation_path(self._train_paths[1])))
        _check_crop_fits(_first_record_pair(*self._train_paths, instrument)[1], self._hr_crop)
        _first_record_pair(*self._validation_paths, instrument)

    @property
    def instrument(self) -> Instrument:
        return self._instrument

    @property
    def target_fwhm_arcsec(self) -> float:
        return self._target_fwhm

    def train_dataset(self, *, batch_size: int, seed: int | None = None) -> tf.data.Dataset:
        _check_count("batch_size", batch_size)
        streams = _Streams(seed)
        crop_seed = tf.constant(streams.integer(_EXAMPLE), tf.int64)
        channels = len(self._instrument.bands)

        def crop(number: tf.Tensor, pair: tuple[tf.Tensor, tf.Tensor]) -> tuple[tf.Tensor, tf.Tensor]:
            seeds = tf.unstack(tf.random.split(tf.stack([crop_seed, number]), 2))
            lr, hr = random_crop(*pair, self._hr_crop, self.scale, seed=seeds[0])
            if self._augment:
                lr, hr = random_dihedral(lr, hr, seed=seeds[1])
            side = self._hr_crop // self.scale
            return (tf.ensure_shape(lr, (side, side, channels)),
                    tf.ensure_shape(hr, (self._hr_crop, self._hr_crop, channels)))

        crops = (self._read(self._train_paths)
                 .shuffle(_RECORD_SHUFFLE, seed=streams.integer(_SHUFFLE))
                 .repeat()
                 .enumerate()
                 .map(crop, num_parallel_calls=tf.data.AUTOTUNE))
        return _endless_batches(crops, batch_size)

    def validation_dataset(self, *, batch_size: int) -> tf.data.Dataset:
        _check_count("batch_size", batch_size)
        return (self._read(self._validation_paths)
                .batch(batch_size)
                .prefetch(TRAIN_PREFETCH_BATCHES))

    def _read(self, paths: tuple[str, str]) -> tf.data.Dataset:
        return read_record_pairs(*paths, instrument=self._instrument, target_fwhm_arcsec=self._target_fwhm)

    def describe(self) -> dict[str, Any]:
        return super().describe() | {
            "lr_path": self._train_paths[0],
            "hr_path": self._train_paths[1],
            "validation_lr_path": self._validation_paths[0],
            "validation_hr_path": self._validation_paths[1],
            "hr_crop": self._hr_crop,
            "augment": self._augment,
        }

    def __repr__(self) -> str:
        lr_name, hr_name = (os.path.basename(path) for path in self._train_paths)
        return f"RecordPairs({lr_name}, {hr_name}, {self._instrument.name}, hr_crop={self._hr_crop})"


def read_record_pairs(
    lr_path: str,
    hr_path: str,
    *,
    instrument: Instrument = EUCLID,
    target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec,
) -> tf.data.Dataset:
    """Read two TFRecord files as whole-field pairs, once and in file order.

    Parameters
    ----------
    lr_path, hr_path : str
        Files with the inputs and the truths; record ``i`` of one belongs to record ``i`` of the other.
    instrument : Instrument
        Bands and pixel grids of the files.
    target_fwhm_arcsec : float, arcsec
        FWHM of the Gaussian that smooths the truth into the target. 0 leaves it as it is.

    Returns
    -------
    tf.data.Dataset of (lr, hr), electrons
        ``lr`` has shape ``(h, w, C)`` and ``hr`` has shape ``(scale * h, scale * w, C)``.
    """
    channels = len(instrument.bands)
    fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)

    def parse_lr(raw: tf.Tensor) -> tf.Tensor:
        return parse_example(raw, channels)

    def parse_hr(raw: tf.Tensor) -> tf.Tensor:
        return blur_target_tf(parse_example(raw, channels), fwhm,
                              pixel_scale_arcsec=instrument.hr_scale_arcsec)

    return tf.data.Dataset.zip((
        tf.data.TFRecordDataset(lr_path).map(parse_lr, num_parallel_calls=tf.data.AUTOTUNE),
        tf.data.TFRecordDataset(hr_path).map(parse_hr, num_parallel_calls=tf.data.AUTOTUNE)))


# ---------------------------------------------------------------------------
# Random streams
# ---------------------------------------------------------------------------

#: First number of the streams that make the examples, order the passes over a pool, shuffle the crops and
#: choose the validation fields.
_EXAMPLE, _ORDER, _SHUFFLE, _HOLD_OUT = range(4)


class _Streams:
    """Independent random streams, each named by whole numbers.

    A stream is a child of one ``SeedSequence``, addressed directly. It does not matter which thread asks for
    it, when, or how often.
    """

    def __init__(self, seed: int | None) -> None:
        self._entropy = np.random.SeedSequence(seed).entropy

    def _sequence(self, key: tuple[int, ...]) -> np.random.SeedSequence:
        return np.random.SeedSequence(self._entropy, spawn_key=key)

    def generator(self, *key: int) -> np.random.Generator:
        return np.random.default_rng(self._sequence(key))

    def integer(self, *key: int) -> int:
        """A non-negative 31-bit seed for TensorFlow."""
        return int(self._sequence(key).generate_state(1)[0] >> 1)


class _ShuffledPasses:
    """Endless visits of a list: every pass takes each item once, in a new order."""

    def __init__(self, items: np.ndarray, streams: _Streams) -> None:
        self._items = items
        self._streams = streams
        # Threads work on neighboring visits, so only a few passes are in use.
        self._order = lru_cache(maxsize=4)(self._draw_order)

    def _draw_order(self, number: int) -> np.ndarray:
        return self._streams.generator(_ORDER, number).permutation(self._items)

    def __call__(self, visit: int) -> int:
        number, place = divmod(visit, len(self._items))
        return int(self._order(number)[place])


def _held_out(n_fields: int, validation: float | int, streams: _Streams) -> tuple[int, ...]:
    """Choose validation fields out of ``n_fields``: a number of them (int) or a share (float)."""
    if isinstance(validation, (bool, np.bool_)) or not isinstance(validation, (int, float, np.number)):
        raise TypeError(f"validation must be a number of fields, a fraction or a pair (lr, hr), got "
                        f"{validation!r}")
    if isinstance(validation, (int, np.integer)):
        count = int(validation)
        if count < 1:
            raise ValueError(f"validation must hold out at least 1 field, got {count}")
    else:
        if not 0.0 < validation < 1.0:
            raise ValueError(f"validation as a fraction must be between 0 and 1, got {validation}")
        count = max(1, round(validation * n_fields))
    if count >= n_fields:
        raise ValueError(f"validation takes {count} of {n_fields} fields and leaves none to train on; "
                         f"add fields or give the validation set apart")
    chosen = streams.generator(_HOLD_OUT).choice(n_fields, size=count, replace=False)
    return tuple(sorted(int(i) for i in chosen))


# ---------------------------------------------------------------------------
# tf.data plumbing
# ---------------------------------------------------------------------------

def _crop_stream(
    example: Callable[[int], Pair], crops: int, hr_crop: int, instrument: Instrument, workers: int | None,
) -> tf.data.Dataset:
    """The crops of ``example(0)``, ``example(1)``, ... without end, in this order, computed in threads.

    ``example`` returns ``crops`` pairs, stacked on the first axis.
    """
    def run(number: np.ndarray) -> Pair:
        with PYTHON_CALLS:
            try:
                return example(int(number))
            except Exception as error:
                # TensorFlow keeps only the text of an exception, and takes StopIteration for the end of data.
                logger.exception("training example %d failed", number)
                raise RuntimeError(
                    f"training example {int(number)} failed with {type(error).__name__}: {error}") from error

    def load(number: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        lr, hr = tf.numpy_function(run, [number], [tf.float32, tf.float32])
        side, channels = hr_crop // instrument.rebin, len(instrument.bands)
        lr.set_shape((crops, side, side, channels))
        hr.set_shape((crops, hr_crop, hr_crop, channels))
        return lr, hr

    return (tf.data.Dataset.counter()
            .map(load, num_parallel_calls=workers or tf.data.AUTOTUNE, deterministic=True)
            .unbatch())


def _endless_batches(crops: tf.data.Dataset, batch_size: int) -> tf.data.Dataset:
    # No remainder exists in an endless stream; dropping it makes the batch size part of the static shape.
    return crops.batch(batch_size, drop_remainder=True).prefetch(TRAIN_PREFETCH_BATCHES)


def _whole_field_batches(pairs: Sequence[Pair], batch_size: int) -> tf.data.Dataset:
    """Batches of whole fields. A batch holds one field size; sizes follow in order of appearance."""
    by_shape: dict[tuple[int, ...], list[Pair]] = {}
    for pair in pairs:
        by_shape.setdefault(pair[0].shape, []).append(pair)
    # Host memory: a whole validation set need not fit on a GPU.
    with tf.device("/CPU:0"):
        groups = [tf.data.Dataset.from_tensor_slices((np.stack([lr for lr, _ in group]),
                                                      np.stack([hr for _, hr in group]))).batch(batch_size)
                  for group in by_shape.values()]
    batches = groups[0]
    for group in groups[1:]:
        batches = batches.concatenate(group)
    return batches.prefetch(TRAIN_PREFETCH_BATCHES)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _check_count(name: str, value: int) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")


def _checked_crop(hr_crop: int, instrument: Instrument) -> int:
    _check_count("hr_crop", hr_crop)
    if hr_crop % instrument.rebin:
        raise ValueError(f"hr_crop must be a multiple of {instrument.rebin}, the scale of {instrument.name}, "
                         f"got {hr_crop}")
    return int(hr_crop)


def _check_crop_fits(hr: np.ndarray, hr_crop: int) -> None:
    if min(hr.shape[:2]) < hr_crop:
        raise ValueError(f"a field of {hr.shape[0]}x{hr.shape[1]} HR pixels is smaller than the {hr_crop} "
                         f"pixel crop; pass hr_crop={min(hr.shape[:2])} or less")


def _checked_pixels(field: Any, instrument: Instrument, scale_arcsec: float, what: str) -> np.ndarray:
    """The pixels of one field as float32 ``(H, W, C)``, all finite, bands in the order of the instrument."""
    if isinstance(field, Image):
        if not math.isclose(field.pixel_scale_arcsec, scale_arcsec, rel_tol=GRID_SCALE_RTOL):
            raise ValueError(f"{what} has {field.pixel_scale_arcsec:g} arcsec per pixel, but "
                             f"{instrument.name} has {scale_arcsec:g} on this grid")
        field = field.reordered(instrument.band_names).data
    pixels = np.asarray(electron_array(field, what=what), np.float32)
    channels = len(instrument.bands)
    if pixels.ndim != 3 or pixels.shape[-1] != channels:
        raise ValueError(f"{what} has shape {pixels.shape}, expected (height, width, {channels}) with the "
                         f"bands {', '.join(instrument.band_names)} of {instrument.name}")
    bad = pixels.size - int(np.count_nonzero(np.isfinite(pixels)))
    if bad:
        raise ValueError(f"{what} has {bad} pixels that are NaN or infinite; set pixels without data to 0")
    return pixels


def _star_plane(stars: Any, bands: tuple[str, ...], instrument: Instrument) -> np.ndarray:
    """The star plane of a scene with these ``bands``, in electrons and with the bands of the instrument."""
    plane = electron_array(stars, what="stars")
    if bands == instrument.band_names:
        return plane
    if plane.shape[-1:] != (len(bands),):
        raise ValueError(f"stars has shape {plane.shape}, but the scene has the bands {', '.join(bands)}")
    return plane[..., [bands.index(band) for band in instrument.band_names]]


def _checked_pair(lr: Any, hr: Any, instrument: Instrument, what: str) -> Pair:
    """Both images of one field, checked against the instrument and each other."""
    lr = _checked_pixels(lr, instrument, instrument.lr_scale_arcsec, f"{what}lr")
    hr = _checked_pixels(hr, instrument, instrument.hr_scale_arcsec, f"{what}hr")
    scale = instrument.rebin
    expected = (scale * lr.shape[0], scale * lr.shape[1])
    if 0 in lr.shape or hr.shape[:2] != expected:
        raise ValueError(f"{what}hr has {hr.shape[0]}x{hr.shape[1]} pixels, but {scale} times the "
                         f"{lr.shape[0]}x{lr.shape[1]} pixels of lr is {expected[0]}x{expected[1]}; "
                         f"{scale} is the scale of {instrument.name}")
    return lr, hr


def _checked_fields(lr: Any, hr: Any, instrument: Instrument, what: str) -> list[Pair]:
    """The pairs of two stacks or sequences of fields."""
    for name, fields in (("lr", lr), ("hr", hr)):
        if isinstance(fields, Image) or (isinstance(fields, np.ndarray) and fields.ndim not in (1, 4)):
            raise ValueError(f"{what}{name} must hold several fields, shape (N, height, width, channels), "
                             f"got {fields.shape}")
    if len(lr) != len(hr):
        raise ValueError(f"{what}lr has {len(lr)} fields and {what}hr has {len(hr)}")
    if len(lr) == 0:
        raise ValueError(f"{what}lr and {what}hr are empty")
    return [_checked_pair(x, y, instrument, f"{what}field {i}: ")
            for i, (x, y) in enumerate(zip(lr, hr, strict=True))]


def _scene_drawer(scenes: Any) -> Callable[[np.random.Generator], Any] | None:
    """How to draw a new scene, or None if ``scenes`` is a pool."""
    for method in ("draw_with_stars", "draw"):
        draw = getattr(scenes, method, None)
        if draw is not None and not isinstance(scenes, type):
            return partial(_draw_by_keyword, draw)
    if callable(scenes) and not isinstance(scenes, type):
        return scenes
    if hasattr(scenes, "__getitem__") and hasattr(scenes, "__len__"):
        if isinstance(scenes, np.ndarray) and scenes.ndim not in (1, 4):
            raise ValueError(f"an array of scenes must have shape (N, height, width, channels), got "
                             f"{scenes.shape}")
        return None
    raise TypeError(f"scenes must have a draw(rng=...) method, be a function of a random generator or be a "
                    f"sequence of scenes, got {scenes!r}")


def _draw_by_keyword(draw: Callable[..., Any], rng: np.random.Generator) -> Any:
    # Not a lambda, so that SimulatedPairs can be pickled.
    return draw(rng=rng)


def validation_path(train_path: str) -> str:
    """Return the validation file of a training file: ``d/dirty_train.x`` gives ``d/dirty_validate.x``.

    Raises
    ------
    ValueError
        If the name of the file has no ``_train.`` in it.
    """
    folder, name = os.path.split(train_path)
    if "_train." not in name:
        raise ValueError(f"cannot derive the validation file of {name!r}, which has no '_train.' in its "
                         f"name; rename it, or pass validation=(lr_path, hr_path) to RecordPairs")
    return os.path.join(folder, name.replace("_train.", "_validate."))


def _check_stated_grid(path: str, instrument: Instrument, scale_arcsec: float) -> None:
    """Compare the bands and the pixel scale that the first record of a file states with the instrument.

    Records without these fields are accepted.
    """
    record = tf.io.parse_single_example(next(iter(tf.data.TFRecordDataset(path))), {
        "band_names": tf.io.FixedLenFeature([], tf.string, ""),
        "pixel_scale": tf.io.FixedLenFeature([], tf.float32, 0.0)})
    bands, stated = record["band_names"].numpy().decode(), float(record["pixel_scale"].numpy())
    name = os.path.basename(path)
    if bands and tuple(bands.split(",")) != instrument.band_names:
        raise ValueError(f"{name} has the bands {bands}, but {instrument.name} has "
                         f"{','.join(instrument.band_names)}")
    if stated and not math.isclose(stated, scale_arcsec, rel_tol=GRID_SCALE_RTOL):
        raise ValueError(f"{name} has {stated:g} arcsec per pixel, but {instrument.name} has "
                         f"{scale_arcsec:g} on this grid")


def _first_record_pair(lr_path: str, hr_path: str, instrument: Instrument) -> Pair:
    """The first pair of two files, checked."""
    for path in (lr_path, hr_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no TFRecord file {path}")
    names = f"{os.path.basename(lr_path)} and {os.path.basename(hr_path)}"
    try:
        first = next(iter(read_record_pairs(lr_path, hr_path, instrument=instrument, target_fwhm_arcsec=0.0)
                          .take(1).as_numpy_iterator()), None)
    except tf.errors.InvalidArgumentError as error:
        raise ValueError(f"{names} do not hold images with the {len(instrument.bands)} bands of "
                         f"{instrument.name}: {error.message}") from error
    if first is None:
        raise ValueError(f"{names} hold no common record")
    lr, hr = first
    pair = _checked_pair(lr, hr, instrument, f"{names}: ")
    for path, scale in ((lr_path, instrument.lr_scale_arcsec), (hr_path, instrument.hr_scale_arcsec)):
        _check_stated_grid(path, instrument, scale)
    return pair
