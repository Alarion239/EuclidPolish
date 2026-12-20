"""The :class:`Model`: a WDSR network in a checkpoint folder, trained and applied with one stretch.

``Model`` is the training side of the library. To use a trained network, prefer
:func:`~euclid_polish.inference.load_model`, which needs only the folder and cuts large images into tiles.
To train one on data of your own, prefer :func:`euclid_polish.training.api.train`.
"""

from __future__ import annotations

import glob as _glob
import logging
import math
import os as _os
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image import Image, ImageSet, Role
from euclid_polish.inference.checkpoint import latest_checkpoint, read_model_spec
from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.provenance.checkpoint import model_id_of_checkpoint
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training import run_setup
from euclid_polish.training.augmentation import stretch_pair
from euclid_polish.training.brightness import BrightnessConsistency
from euclid_polish.training.data import TrainingData
from euclid_polish.training.forward_onthefly import OnTheFlyForward, member_psf_sets
from euclid_polish.training.inference import (
    infer_checkpoint_artifact_mask,
    infer_checkpoint_asinh_knee,
    infer_checkpoint_asinh_knees,
    infer_checkpoint_learned_output_knee,
    infer_checkpoint_num_res_blocks,
    infer_checkpoint_output_knee,
    load_model_from_checkpoint,
    member_search_dirs,
    reconstruct,
    reconstruct_heads,
)
from euclid_polish.training.losses import LossFunction, reconstruction_loss
from euclid_polish.training.models.output_knee import learned_knee_bounds, middle_knee
from euclid_polish.training.models.wdsr import initialize_weight_norms
from euclid_polish.training.models.wdsr import wdsr as _wdsr_build
from euclid_polish.training.origin import ORIGIN_FILENAME
from euclid_polish.training.pipelines import PairStretch, live_pipeline, record_pipeline
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.run_setup import TrainSettings, loss_floor_e
from euclid_polish.training.settings import NetworkSettings
from euclid_polish.training.trainer import Trainer, seed_everything

__all__ = ["Model", "loss_floor_e", "member_record_paths"]

logger = logging.getLogger(__name__)

#: Relative tolerance of the pixel scale that an Image states, which FITS headers round.
_SCALE_TOLERANCE = 0.01


def _checkpoint_exists(checkpoint_dir: str) -> bool:
    """Return True when a TensorFlow checkpoint is present in ``checkpoint_dir``."""
    return (
        _os.path.isfile(_os.path.join(checkpoint_dir, "checkpoint"))
        or bool(_glob.glob(_os.path.join(checkpoint_dir, "*.index")))
    )


def member_record_paths(
    lr_path: str,
    hr_path: str,
    *,
    starless: bool,
    forward_onthefly: bool,
) -> tuple[str, str, str]:
    """Return the TFRecord paths ``(train_hr, valid_lr, valid_hr)`` of one network.

    Generation writes ``clean_<split>``, the scene without stars, and ``hr_<split>``, the same scene with
    them. A network that removes stars has the first as its target, any other network the second. Live
    training always reads ``clean_train``, because the forward model adds the stars and makes the target.

    Raises
    ------
    ValueError
        If ``lr_path`` has no ``_train.`` in its name, so that no validation path can be derived.
    """
    valid_lr_path = lr_path.replace("_train.", "_validate.")
    if valid_lr_path == lr_path:
        raise ValueError(
            "Cannot derive validation path: expected _train. in filename "
            f"(got {lr_path!r})"
        )

    def regime_target(path: str) -> str:
        head, name = _os.path.split(path)
        if starless or not name.startswith("clean_"):
            return path
        return _os.path.join(head, "hr_" + name[len("clean_"):])

    train_hr_path = hr_path if forward_onthefly else regime_target(hr_path)
    valid_hr_path = regime_target(hr_path.replace("_train.", "_validate."))
    return train_hr_path, valid_lr_path, valid_hr_path


class Model:
    """A WDSR network that lives in a checkpoint folder.

    If the folder holds a checkpoint, the network is loaded from it, with the depth, the bands and the knees
    it was trained with; the arguments that describe the network are then ignored. Otherwise a new network
    with random weights is built. :meth:`load` does the first only.

    Parameters
    ----------
    checkpoint_dir : str
        The folder.
    scale : int, optional
        Output pixels per input pixel along each axis. Default: what the folder records, else the scale of
        ``instrument``, else 2.
    num_res_blocks : int
        Residual blocks of the trunk.
    seed : int, optional
        Seed of the initial weights and of :meth:`train`. ``None`` draws a new one.
    deterministic : bool
        Use TensorFlow's deterministic operations, which are slower.
    init_weights_from : str, optional
        Folder of a network to fork: the new network is a copy of it, with its depth, bands and knees, and
        starts training at step 0. ``checkpoint_dir`` must not hold a checkpoint.
    icnr : bool
        Start the upsampling layers as a nearest-neighbor resize, which has no checkerboard.
    asinh_knee : float, optional
        Electrons. The one knee of the input and the target. ``None``: the stretch scale of the bands, 100 e-
        for Euclid.
    asinh_knees : sequence of float, optional
        Electrons. Several knees: the input is stretched at each of them, and the copies are stacked as
        channels. The network then returns one stretched image per knee, unless one of the next two is set.
    output_knee : float, optional
        Electrons. Return one image, stretched at this knee.
    learn_output_knee : bool
        Make the output knee trainable, one per band, starting at ``output_knee``. The network then returns
        electrons.
    instrument : Instrument, optional
        Bands and pixel grids of a new network. Default: Euclid.

    Raises
    ------
    ValueError
        If the settings of a new network do not fit together, or ``instrument`` does not fit the folder.
    """

    # Defaults for a model whose attributes are set from outside instead of by __init__.
    _instrument: Instrument = EUCLID
    _band_names: tuple[str, ...] = EUCLID.band_names
    _pixel_scale_arcsec: float = EUCLID.lr_scale_arcsec
    _scale: int = EUCLID.rebin
    _asinh_knee: float | None = None
    _asinh_knees: tuple[float, ...] | None = None
    _output_knee: float | None = None
    _learn_output_knee: bool = False
    _random_weights: bool = False

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        scale: int | None = None,
        num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
        seed: int | None = None,
        deterministic: bool = False,
        init_weights_from: str | None = None,
        icnr: bool = False,
        asinh_knee: float | None = None,
        asinh_knees: Sequence[float] | None = None,
        output_knee: float | None = None,
        learn_output_knee: bool = False,
        instrument: Instrument | None = None,
        _load_fn: Callable | None = None,
        _reconstruct_fn: Callable | None = None,
    ) -> None:
        self._checkpoint_dir = _os.fspath(checkpoint_dir)
        self._num_res_blocks = num_res_blocks
        self._seed = seed
        self._deterministic = bool(deterministic)
        self._icnr = bool(icnr)
        if asinh_knee is not None and asinh_knees:
            raise ValueError("pass asinh_knee (one knee) or asinh_knees, not both")
        if output_knee is not None and not asinh_knees:
            raise ValueError("output_knee needs asinh_knees (a multi-knee member)")
        self._asinh_knee = asinh_knee
        self._asinh_knees = tuple(float(q) for q in asinh_knees) if asinh_knees else None
        self._output_knee = float(output_knee) if output_knee is not None else None
        self._learn_output_knee = bool(learn_output_knee)
        #: Where a learned output knee started; None if that is not known here.
        self._learned_knee_start: float | None = None
        self._forked_from = None if init_weights_from is None else _os.fspath(init_weights_from)
        # The initial weights draw from the global generators. train() seeds them again for the data.
        if seed is not None:
            seed_everything(seed, deterministic=self._deterministic)
        self._load_fn: Callable = _load_fn or load_model_from_checkpoint
        self._reconstruct_fn: Callable = _reconstruct_fn or reconstruct
        self.id: ProvId | None = None

        if self._forked_from is not None:
            if _checkpoint_exists(self._checkpoint_dir):
                raise ValueError("init_weights_from requires a virgin target dir; "
                                 f"{self._checkpoint_dir!r} already has a checkpoint.")
            if not _checkpoint_exists(self._forked_from):
                raise ValueError(f"init_weights_from: no checkpoint in {self._forked_from!r}")
        resumes = _load_fn is not None or _checkpoint_exists(self._checkpoint_dir)
        self._set_grid(self._checkpoint_dir if resumes else self._forked_from, instrument, scale)
        if resumes:
            self._load_checkpoint()
        elif self._forked_from is not None:
            self._copy_network(self._forked_from)
        else:
            self._build_network()

    @classmethod
    def load(cls, checkpoint_dir: str | _os.PathLike[str]) -> Self:
        """Load a trained network, and fail if there is none.

        Parameters
        ----------
        checkpoint_dir : path
            A checkpoint folder.

        Raises
        ------
        FileNotFoundError
            If the folder does not exist or holds no TensorFlow checkpoint.
        ValueError
            If the checkpoint does not say what network it is.
        """
        folder = _os.fspath(checkpoint_dir)
        latest_checkpoint(folder)
        return cls(folder, scale=read_model_spec(folder).scale)

    # -- construction --

    def _set_grid(self, source: str | None, instrument: Instrument | None, scale: int | None) -> None:
        """Set the bands, the pixel scale and the upscaling factor.

        ``source`` is the folder that the weights come from, None for a new network. Its ``polish.json``
        decides; folders without one hold Euclid networks.
        """
        spec = None if source is None else run_setup.recorded_spec(source)
        grid = instrument or EUCLID
        names, pixel_scale, recorded_scale = grid.band_names, grid.lr_scale_arcsec, grid.rebin
        if spec is not None:
            if instrument is not None and (spec.bands_in, spec.scale) != (names, recorded_scale):
                raise ValueError(f"{source} holds a network for the bands {spec.bands_in} at {spec.scale}x, "
                                 f"but {grid.name} has {names} at {recorded_scale}x")
            names, pixel_scale, recorded_scale = spec.bands_in, spec.pixel_scale_arcsec, spec.scale
        elif instrument is not None and scale not in (None, recorded_scale):
            raise ValueError(f"scale={scale}, but {grid.name} has {recorded_scale} HR pixels per LR pixel")
        self._instrument = grid
        self._band_names = names
        self._pixel_scale_arcsec = pixel_scale
        self._scale = recorded_scale if scale is None else scale

    def _load_checkpoint(self) -> None:
        """Load the network of this folder with the stretch it was trained with."""
        folder = self._checkpoint_dir
        self._tf_model = self._load_fn(folder, self._scale, self._num_res_blocks)
        self._num_res_blocks = infer_checkpoint_num_res_blocks(folder) or self._num_res_blocks
        self._asinh_knee = infer_checkpoint_asinh_knee(folder)
        self._read_output_contract(folder)
        self.id = model_id_of_checkpoint(folder)
        spec = run_setup.recorded_spec(folder)
        if (infer_checkpoint_artifact_mask(folder) if spec is None else spec.artifact_mask) is not None:
            logger.warning("%s was trained on input with masked NISP artifacts. Model does not mask its "
                           "input; euclid_polish.load_model does", folder)

    def _copy_network(self, source: str) -> None:
        """Start from the network in ``source``, whatever its depth, bands and knees."""
        requested_blocks, requested_knees = self._num_res_blocks, self._asinh_knees
        self._tf_model = self._load_fn(source, self._scale, requested_blocks)
        blocks = infer_checkpoint_num_res_blocks(source)
        if blocks is not None:
            if blocks != requested_blocks:
                print(f"  note: fork source has num_res_blocks={blocks} (requested {requested_blocks}); "
                      "the source's architecture is preserved.")
            self._num_res_blocks = blocks
        # The weights expect inputs stretched as in the source. A knee that the caller names still wins,
        # because it does not change the shape of the network.
        if self._asinh_knee is None:
            self._asinh_knee = infer_checkpoint_asinh_knee(source)
        self._read_output_contract(source)
        if requested_knees is not None and requested_knees != self._asinh_knees:
            raise ValueError(f"fork source trained on knees {self._asinh_knees}; "
                             f"cannot fork it as {requested_knees}")
        print(f"  ✓ fork: architecture + weights from {source}")

    def _read_output_contract(self, folder: str) -> None:
        """Read the knees from ``origin.json``, or from ``polish.json`` if there is no ``origin.json``."""
        has_origin = any(_os.path.isfile(_os.path.join(directory, ORIGIN_FILENAME))
                         for directory in member_search_dirs(folder))
        spec = None if has_origin else run_setup.recorded_spec(folder)
        if spec is not None:
            many = len(spec.knees_e) > 1
            self._asinh_knees = spec.knees_e if many else None
            self._learn_output_knee = spec.output == "electrons"
            self._output_knee = spec.output_knee_e if many and spec.output == "stretched" else None
            # The default stays None, which selects the stretch table of the Euclid bands.
            if not many and self._asinh_knee is None and spec.knees_e[0] != Config.STRETCH_SCALE_E:
                self._asinh_knee = spec.knees_e[0]
            return
        self._asinh_knees = infer_checkpoint_asinh_knees(folder)
        self._learn_output_knee = infer_checkpoint_learned_output_knee(folder) is not None
        self._output_knee = None if self._learn_output_knee else infer_checkpoint_output_knee(folder)

    def _build_network(self) -> None:
        """Build a new network with random weights."""
        if self._learn_output_knee and (not self._asinh_knees or self._output_knee is None):
            raise ValueError("learn_output_knee needs asinh_knees and "
                             "output_knee (its starting value)")
        if not self._asinh_knees and self._asinh_knee is None:
            self._asinh_knee = _common_knee(self._instrument)
        n_bands, n_knees = len(self._band_names), len(self._asinh_knees or (None,))
        single = self._output_knee is not None
        self._tf_model = _wdsr_build(
            scale=self._scale, num_res_blocks=self._num_res_blocks,
            nchan_in=n_bands * n_knees,
            nchan_out=n_bands * (1 if single else n_knees),
            input_knees=n_knees if single else 1,
            icnr=self._icnr,
            learned_output_knee=self._output_knee if self._learn_output_knee else None)
        if self._learn_output_knee:
            self._learned_knee_start, self._output_knee = self._output_knee, None
        self._random_weights = True

    # -- training interface --

    def train(
        self,
        lr_path: str | None = None,
        hr_path: str | None = None,
        steps: int | None = None,
        batch_size: int | None = None,
        *,
        recipe: TrainingRecipe | None = None,
        data: TrainingData | None = None,
        **keywords: Any,
    ) -> int | None:
        """Train the network and keep its best weights in the checkpoint folder.

        The examples come from TFRecord files (``lr_path`` and ``hr_path``) or from ``data``. The settings
        come from keywords or from ``recipe``. After training, the model holds the weights with the best
        validation PSNR, and the folder describes itself for :func:`~euclid_polish.inference.load_model`.

        Parameters
        ----------
        lr_path, hr_path : str, optional
            Training files of the LR inputs and the HR targets, with ``_train.`` in their names; the
            validation files have ``_validate.`` there. With ``forward_onthefly`` the LR file is not read,
            and the clean scenes of ``hr_path`` are observed anew on every visit.
        steps, batch_size : int, optional
            Steps the network shall have when the run ends (default 300 000), and examples per step
            (default 16).
        recipe : TrainingRecipe, optional
            All settings in one object, in place of keywords. Its network settings must be those of this
            model: build it with ``Model(folder, **recipe.model_kwargs())``.
        data : TrainingData, optional
            Source of training and validation pairs, in place of the files.
        **keywords
            Any other setting of :class:`~euclid_polish.training.run_setup.TrainSettings`, and the keywords of
            :meth:`Trainer.train <euclid_polish.training.trainer.Trainer.train>`, such as ``evaluate_every``,
            ``milestones``, ``step_callback`` and ``eval_callback``.

        Returns
        -------
        int or None
            None if the run finished, else the step at which it ended, see :meth:`Trainer.train
            <euclid_polish.training.trainer.Trainer.train>`.

        Raises
        ------
        ValueError
            If settings do not fit together, or a setting is given twice: as a keyword and by ``recipe``, or
            as a keyword and by ``data``.

        Notes
        -----
        Validation uses fixed pairs without augmentation, so that runs with different settings compare.

        The provenance record of a run on ``data`` is written into the checkpoint folder. That of a run on
        files goes to the index of the checkout, ``data/_prov``.
        """
        if (data is None) == (lr_path is None) or (lr_path is None) != (hr_path is None):
            raise ValueError("pass the two files lr_path and hr_path, or data, and not both")
        # The shuffle and the augmentation draw from the global generators when the datasets are built.
        if self._seed is not None:
            seed_everything(self._seed, deterministic=self._deterministic)
        for name, value in (("steps", steps), ("batch_size", batch_size)):
            if value is not None:
                keywords[name] = value
        settings, loop_keywords = run_setup.resolve_settings(
            recipe, keywords, data=None if data is None else data.describe(), seed=self._seed,
            deterministic=self._deterministic)
        if recipe is not None:
            self._check_recipe(recipe)
        run_setup.check_settings(settings, electrons_out=self._learn_output_knee,
                                 electrons_in=settings.forward_onthefly or data is not None)

        brightness = None
        if data is not None:
            train, valid, hr_crop = self._open_data(data, settings)
            run_setup.check_crop(settings, hr_crop, self._scale)
        else:
            run_setup.check_crop(settings, int(settings.hr_crop_size), self._scale)
            hr_crop = int(settings.hr_crop_size)
            assert lr_path is not None and hr_path is not None      # checked above
            train, valid, brightness = self._open_records(lr_path, hr_path, settings)
        train, real_sky = run_setup.with_real_sky(
            train, settings, lr_crop=hr_crop // self._scale, stretch=self.batch_stretch(), seed=self._seed)
        # Built last: the datasets take their seeds from the global generator in the order they are made.
        valid_dataset = valid()

        schedule = run_setup.build_schedule(settings)
        settings = run_setup.gate_plateau_guard(settings)
        isotropy, isotropy_record = run_setup.build_isotropy(settings, len(self._band_names))
        loss = self._member_loss(settings.loss, settings.knee_loss, settings.loss_knees,
                                 settings.loss_floor, settings.knee_tilt, lupton=bool(settings.lupton_loss),
                                 loss_knee_weights=settings.loss_knee_weights)
        record = real_sky.record | isotropy_record | run_setup.print_loss(
            settings, knees=self._asinh_knees, bands=self._instrument.bands, scale=self._scale,
            brightness=brightness)
        network = (self._training_network(mixed_precision=bool(settings.bf16))
                   if settings.xla or settings.bf16 else self._tf_model)
        run_setup.print_step(settings)
        self._write_run_files(settings, record, data, loop_keywords)

        # A run on files keeps its record in the index of the checkout, the default of the trainer.
        record_keywords: dict[str, Any] = (
            {} if data is None else {"provenance_store": ProvStore(self._checkpoint_dir)})
        trainer = Trainer(
            network, loss=loss, learning_rate=schedule, checkpoint_dir=self._checkpoint_dir,
            seed=self._seed, deterministic=self._deterministic,
            knees=self._asinh_knees, output_knee=self._output_knee, output_electrons=self._learn_output_knee,
            asinh_knee=self._asinh_knee, band_names=self._band_names,
            **run_setup.trainer_keywords(settings),
            provenance_fields=run_setup.provenance_fields(settings, record, data),
            # Record batches arrive stretched. All others are in electrons, and the device stretches them.
            batch_stretch=self.batch_stretch() if settings.forward_onthefly or data is not None else None,
            isotropy=isotropy, brightness=brightness,
            equivariance=real_sky.penalty, equivariance_ramp=real_sky.ramp,
            **record_keywords)
        stopped_at = trainer.train(train, valid_dataset, steps=settings.steps, **loop_keywords)
        self._reload()
        return stopped_at

    def _check_recipe(self, recipe: TrainingRecipe) -> None:
        """Raise ValueError if the recipe describes another network than this one."""
        own = {"num_res_blocks": self._num_res_blocks, "seed": self._seed, "asinh_knee": self._asinh_knee,
               "asinh_knees": self._asinh_knees, "learn_output_knee": self._learn_output_knee}
        if not self._learn_output_knee:
            own["output_knee"] = self._output_knee
        wrong = [f"{name}={value!r} (the model has {own[name]!r})"
                 for name, value in recipe.model_kwargs().items()
                 if name in own and value is not None and value != own[name]]
        if wrong:
            raise ValueError(f"the recipe is for another network: {', '.join(wrong)}. Build the model with "
                             "Model(folder, **recipe.model_kwargs())")

    def _open_records(
        self, lr_path: str, hr_path: str, settings: TrainSettings,
    ) -> tuple[tf.data.Dataset, Callable[[], tf.data.Dataset], BrightnessConsistency | None]:
        """Return the training batches, a function that opens the validation batches, and the brightness
        penalty, which needs the PSFs of the live forward model."""
        train_hr_path, valid_lr_path, valid_hr_path = member_record_paths(
            lr_path, hr_path, starless=bool(settings.starless),
            forward_onthefly=bool(settings.forward_onthefly))
        selection = {"noise_aug_rn": float(settings.noise_aug), "bootstrap_keep": settings.bootstrap,
                     "bootstrap_seed": self._seed or 0}
        target_fwhm = float(settings.target_psf_fwhm_arcsec)
        brightness = None
        if settings.forward_onthefly:
            psf_sets, note = member_psf_sets(seed=self._seed, psf_subset=settings.psf_subset)
            if settings.brightness_consistency:
                brightness = run_setup.build_brightness(psf_sets, self._scale)
            forward = run_setup.live_forward(settings, psf_sets, note, seed=self._seed, scale=self._scale)
            train = self._build_onthefly_pipeline(train_hr_path, settings.batch_size, forward, **selection)
        else:
            train = self._build_training_pipeline(lr_path, train_hr_path, settings.batch_size,
                                                  target_fwhm_arcsec=target_fwhm, **selection)

        def valid() -> tf.data.Dataset:
            return self._build_training_pipeline(valid_lr_path, valid_hr_path, settings.batch_size,
                                                 augment=False, target_fwhm_arcsec=target_fwhm)

        return train, valid, brightness

    def _open_data(
        self, data: TrainingData, settings: TrainSettings,
    ) -> tuple[tf.data.Dataset, Callable[[], tf.data.Dataset], int]:
        """Return the training batches in electrons, a function that opens the stretched validation batches,
        and the side of a training crop in HR pixels."""
        grid = data.instrument
        if (grid.band_names, data.scale) != (self._band_names, self._scale):
            raise ValueError(f"the data has the bands {grid.band_names} at {data.scale}x, but the model was "
                             f"built for {self._band_names} at {self._scale}x; build it with "
                             "Model(folder, instrument=data.instrument)")
        if not math.isclose(grid.lr_scale_arcsec, self._pixel_scale_arcsec, rel_tol=_SCALE_TOLERANCE):
            raise ValueError(f"the data has {grid.lr_scale_arcsec:g} arcsec per LR pixel, but the model was "
                             f"built for {self._pixel_scale_arcsec:g}")
        self._instrument = grid
        train = data.train_dataset(batch_size=settings.batch_size, seed=self._seed)
        hr_crop = run_setup.check_batches(train, grid, f"{type(data).__name__}.train_dataset")
        if hr_crop is None:
            raise ValueError(f"{type(data).__name__}.train_dataset must yield crops of one size, with a "
                             f"static shape (tf.ensure_shape sets it), got {train.element_spec}")
        n_batches = int(train.cardinality())        # negative if endless or unknown
        if 0 <= n_batches < settings.steps:
            raise ValueError(f"{type(data).__name__}.train_dataset ends after {n_batches} batches, but the "
                             f"run has {settings.steps} steps; make it endless with .repeat()")

        def valid() -> tf.data.Dataset:
            batches = data.validation_dataset(batch_size=settings.batch_size)
            run_setup.check_batches(batches, grid, f"{type(data).__name__}.validation_dataset")
            return batches.map(self.batch_stretch(), num_parallel_calls=tf.data.AUTOTUNE).prefetch(
                Config.TRAIN_PREFETCH_BATCHES)

        return train, valid, hr_crop

    def _write_run_files(self, settings: TrainSettings, record: dict[str, Any], data: TrainingData | None,
                         loop_keywords: dict[str, Any]) -> None:
        run_setup.write_run_files(
            self._checkpoint_dir, settings,
            NetworkSettings(
                num_res_blocks=self._num_res_blocks,
                asinh_knee=self._asinh_knee, asinh_knees=self._asinh_knees,
                output_knee=self._learned_knee_start if self._learn_output_knee else self._output_knee,
                learn_output_knee=self._learn_output_knee, icnr=self._icnr),
            self._instrument, seed=self._seed, forked_from=self._forked_from, record=record,
            new=not _checkpoint_exists(self._checkpoint_dir),
            learned_knee_bounds=learned_knee_bounds(self._tf_model) if self._learn_output_knee else None,
            data=None if data is None else data.describe(),
            loop={"deterministic": self._deterministic, **loop_keywords})

    def _reload(self) -> None:
        """Take over the weights that training left in the folder."""
        self._random_weights = False
        if _checkpoint_exists(self._checkpoint_dir):
            self._tf_model = self._load_fn(self._checkpoint_dir, self._scale, self._num_res_blocks)
            self.id = model_id_of_checkpoint(self._checkpoint_dir)

    def _build_training_pipeline(self, dirty_path: str, clean_path: str, batch_size: int,
                                 **options: Any) -> tf.data.Dataset:
        """The pipeline of finished pairs, with the stretch and the scale of this model."""
        return record_pipeline(dirty_path, clean_path, batch_size, stretch=self.batch_stretch(),
                               scale=self._scale, **options)

    def _build_onthefly_pipeline(self, clean_path: str, batch_size: int, fwd: OnTheFlyForward,
                                 **options: Any) -> tf.data.Dataset:
        """The pipeline of clean fields that ``fwd`` observes anew on every visit, in electrons."""
        return live_pipeline(clean_path, batch_size, fwd, **options)

    def batch_stretch(self) -> PairStretch:
        """Return the stretch of this model: ``(lr, hr) -> (lr, hr)``, electrons to asinh values.

        With several knees, the stretched copies are stacked along the channels, one knee after the other.
        """
        knee, knees = self._asinh_knee, self._asinh_knees

        def stretch(lr: tf.Tensor, hr: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            return stretch_pair(lr, hr, knee=knee, knees=knees)

        return stretch

    def _member_loss(self, loss_norm: str, knee_loss: str, loss_knees: Sequence[float] | None = None,
                     loss_floor: float | None = None, knee_tilt: float = 0.0, *, lupton: bool = False,
                     loss_knee_weights: Sequence[float] | None = None) -> LossFunction:
        """The reconstruction loss for the knees and the output of this model."""
        bands = self._instrument.bands
        return reconstruction_loss(
            loss_norm, n_bands=len(bands), knees=self._asinh_knees, output_knee=self._output_knee,
            electrons_out=self._learn_output_knee, knee_loss=knee_loss, loss_knees=loss_knees,
            loss_knee_weights=loss_knee_weights, knee_tilt=knee_tilt,
            floor_e=loss_floor_e(float(loss_floor), self._scale, bands) if loss_floor else None,
            softening_e=loss_floor_e(1.0, self._scale, bands) if lupton else None)

    def _training_network(self, *, mixed_precision: bool) -> tf.keras.Model:
        """Return this network rebuilt for faster training steps, with the same weights.

        Its weight norms are initialized at once, because XLA cannot compile the check that the standard build
        makes at every call. With ``mixed_precision`` its residual blocks run in bfloat16. The variables are
        the same, so the checkpoints load into the standard build.
        """
        source = self._tf_model
        initialize_weight_norms(source)
        nchan_in, nchan_out = int(source.input_shape[-1]), int(source.output_shape[-1])
        # A network with one output image reads K copies of its bands, as in load_model_from_checkpoint.
        input_knees = (nchan_in // nchan_out
                       if 1 < nchan_out < nchan_in and nchan_in % nchan_out == 0 else 1)
        bounds = learned_knee_bounds(source)
        # set_weights copies the learned knees, so any starting value inside the bounds will do.
        head = ({} if bounds is None else
                {"learned_output_knee": middle_knee(*bounds), "learned_knee_bounds": bounds})
        network = _wdsr_build(
            scale=self._scale, num_res_blocks=self._num_res_blocks,
            nchan_in=nchan_in, nchan_out=nchan_out, input_knees=input_knees, **head,
            mixed_precision=mixed_precision, eager_weight_norm_init=True)
        network.set_weights(source.get_weights())
        return network

    # -- inference interface --

    def _knee_kw(self) -> dict[str, Any]:
        """Return the keywords of :func:`~euclid_polish.training.inference.reconstruct` for this model."""
        if self._asinh_knees and self._learn_output_knee:
            return {"knees": self._asinh_knees, "output_electrons": True}
        if self._asinh_knees and self._output_knee is not None:
            return {"knees": self._asinh_knees, "output_knee": self._output_knee}
        if self._asinh_knees:
            return {"knees": self._asinh_knees}
        return {} if self._asinh_knee is None else {"knee": self._asinh_knee}

    def _warn_if_untrained(self) -> None:
        if self._random_weights:
            warnings.warn(f"{self._checkpoint_dir} holds no checkpoint, so this model has random weights and "
                          "its output means nothing. Model.load(folder) raises instead.", stacklevel=3)
            self._random_weights = False        # once is enough

    def upsample_heads(self, arr: np.ndarray) -> np.ndarray:
        """Return the image of every knee, for a network that returns one per knee.

        Parameters
        ----------
        arr : ndarray, shape (H, W, C), electrons

        Returns
        -------
        ndarray, shape (K, scale * H, scale * W, C), electrons
            In the order of the knees. :meth:`upsample_array` returns one of them.
        """
        if not self._asinh_knees or self._output_knee is not None or self._learn_output_knee:
            raise ValueError("upsample_heads needs a multi-knee member with one image per knee")
        self._warn_if_untrained()
        return reconstruct_heads(self._tf_model, arr, knees=self._asinh_knees)

    def upsample_array(self, arr: np.ndarray) -> np.ndarray:
        """Super-resolve an array.

        This is the bare network between its stretch and the inverse. Unlike
        :class:`~euclid_polish.inference.SuperResolver`, which :func:`~euclid_polish.inference.load_model`
        returns, it does not mask the NISP artifacts for a network that was trained with that mask, and a NaN
        pixel spreads over the output around it instead of counting as missing data.

        Parameters
        ----------
        arr : ndarray, shape (H, W, C) or (H, W), electrons
            Bands in the order of the network.

        Returns
        -------
        ndarray of float32, shape (scale * H, scale * W, C) or (scale * H, scale * W), electrons
            Without a band axis for a network with one output band and one knee.
        """
        self._warn_if_untrained()
        _lr_display, sr_data = self._reconstruct_fn(self._tf_model, arr, **self._knee_kw())
        return np.asarray(sr_data, dtype=np.float32)

    def upsample(self, lr: Image, *, store: Any = None) -> Image:
        """Super-resolve an observation.

        Parameters
        ----------
        lr : Image, electrons
            May hold its bands in any order, and more bands than the network reads.
        store : ProvStore, optional
            Where the identity of the result is minted. Default: the default store.

        Returns
        -------
        Image, electrons
            Role ``sr``, on the finer pixel grid, with the WCS, ``index`` and ``subset`` of the input. Its
            stamp names this model and the input as parents, as far as they have an identity.

        Raises
        ------
        ValueError
            If a band is missing or the pixel scale is not the one of the network.
        """
        sr = self.upsample_array(self._select_bands(lr))
        lr_id = lr.stamp.id if lr.stamp is not None else None
        parents = tuple(p for p in (self.id, lr_id) if p is not None)
        return Image(
            data=sr, pixel_scale_arcsec=lr.pixel_scale_arcsec / self._scale,
            band_names=self._band_names[:sr.shape[-1] if sr.ndim == 3 else 1],
            is_clean=True, role=Role.SR, index=lr.index, subset=lr.subset,
            fits_wcs=None if lr.fits_wcs is None else lr.fits_wcs.scaled(self._scale),
            stamp=Stamp(id=mint_id(store), parents=parents, schema_version=3, subset=lr.subset))

    def _select_bands(self, lr: Image) -> np.ndarray:
        """Return the bands that the network reads, in its order, after checking the pixel scale."""
        bands = self._band_names
        channels = getattr(self._tf_model, "input_shape", (None,))[-1]
        if channels is not None:                # older networks read VIS alone
            bands = bands[:channels // len(self._asinh_knees or (None,))]
        missing = [band for band in bands if band not in lr.band_names]
        if missing:
            raise ValueError(f"the model reads the bands {bands}; the image has {lr.band_names}, without "
                             f"{', '.join(missing)}")
        if not math.isclose(lr.pixel_scale_arcsec, self._pixel_scale_arcsec, rel_tol=_SCALE_TOLERANCE):
            raise ValueError(f"the model reads images with {self._pixel_scale_arcsec:g} arcsec/pixel, got "
                             f"{lr.pixel_scale_arcsec:g}")
        if bands == lr.band_names:
            return lr.data
        return lr.data[..., [lr.band_names.index(band) for band in bands]]

    def upsample_batch(
        self,
        lr_images: ImageSet,
        *,
        on_progress: Callable | None = None,
        log: Callable | None = None,
    ) -> ImageSet:
        """Super-resolve every image of a set.

        The input is read one image at a time; the results are all kept in memory.

        Parameters
        ----------
        lr_images : ImageSet
        on_progress : callable, optional
            Called as ``on_progress(done, None, text)`` after each image.
        log : callable, optional
            Called with one line of text per image.
        """
        emit = log or (lambda _line: None)
        results = []
        for i, lr in enumerate(lr_images):
            results.append(self.upsample(lr))
            emit(f"SR idx {i} → {results[-1].data.shape}")
            if on_progress:
                on_progress(i + 1, None, f"idx {i}")
        return ImageSet.from_images(results)


def _common_knee(instrument: Instrument) -> float | None:
    """Return the knee of a new network with one knee: the stretch scale of the bands, None for Euclid."""
    if instrument.band_names == EUCLID.band_names:
        return None                             # the stretch has a table of these bands
    scales = {band.asinh_stretch_scale_e for band in instrument.bands}
    if len(scales) > 1:
        raise ValueError(f"the bands of {instrument.name} have different stretch scales {sorted(scales)} e-, "
                         "but a network has one knee for all bands; pass asinh_knee or asinh_knees")
    return float(scales.pop())
