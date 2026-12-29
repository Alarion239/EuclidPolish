"""The steps between a call of ``Model.train`` and the training loop.

``Model.train`` calls these in the order they stand here: settings, checks, examples, penalties, schedule,
loss and the files of the run. The console reads the printed lines, so their wording and order are fixed.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from euclid_polish.inference.spec import SPEC_FILENAME, ModelSpec, read_json_object
from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.psf import PSFSet
from euclid_polish.psf.fingerprint import PSF_KERNELS
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.bright_star_recipe import bright_star_kwargs
from euclid_polish.sky.observation.noise import NOISE_MODEL, NoiseTextureJitter, pixel_scatter_factor
from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.training.checkpoints import last_state_step
from euclid_polish.training.data import TrainingData
from euclid_polish.training.equivariance import (
    HELD_OUT_TILES,
    HELD_OUT_TILES_GRID,
    RealEquivariance,
    central_crops,
    hold_out,
    load_real_tiles,
    paste_artefacts,
    real_crop_dataset,
    tile_positions,
    with_pasted_artefacts,
)
from euclid_polish.training.forward_onthefly import OnTheFlyForward, live_kernels, observation_keywords
from euclid_polish.training.inference import member_search_dirs
from euclid_polish.training.isotropy import MultiScaleIsotropy
from euclid_polish.training.kinds import EUCLID_POLISH, without_retired
from euclid_polish.training.losses import scored_knees
from euclid_polish.training.lr_schedule import WarmupCosineDecay
from euclid_polish.training.origin import read_origin, write_model_spec, write_origin
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.plateau import PlateauGuard, PlateauLRReducer
from euclid_polish.training.real_grid import RealGrid
from euclid_polish.training.recipe import MODEL_SETTINGS, TrainingRecipe, run_wide_settings
from euclid_polish.training.setting_checks import close_names
from euclid_polish.training.settings import (
    FACTS,
    GROUP_OF,
    LEARNED_KNEE_BOUNDS_E,
    TRAIN_GALAXY_FLUX_SCALE_RANGE,
    ExecutionSettings,
    LossSettings,
    NetworkSettings,
    ObservationSettings,
    PenaltySettings,
    SceneSettings,
    ScheduleSettings,
    check_setting,
)
from euclid_polish.training.smooth_light import TRAIN_SMOOTH_LIGHT_RE_ARCSEC
from euclid_polish.training.teacher import Teacher
from euclid_polish.training.trainer import Trainer, stream_seed

logger = logging.getLogger(__name__)

#: Keys of ``origin.json`` that a resumed run must keep for the run to stay one-shot: what it learns and how
#: fast. The network comes from the checkpoint, and the seed, the validations and the execution may differ.
_PLAN_KEYS = tuple(sorted(
    {facts.origin_key for name, facts in FACTS.items() if GROUP_OF[name] not in ("network", "execution")}
    - {"evaluate_every", "milestones", "real_equivariance_tiles"} | {"noise_model", "data"}))
#: What an unset setting stands for, by its key in ``origin.json``.
_UNSET = {facts.origin_key: facts.stands_for for facts in FACTS.values() if facts.stands_for is not None}
#: Offset between the seed of a run and the seed of its real-sky crops.
_REAL_CROPS_SEED = 0x5EA1
#: Added to that seed for the artifacts pasted into the crops; the seed of those in the held-out crops.
_ARTEFACTS_SEED = 0xA27F
#: Evaluations in a row at least ``plateau_rollback_min_gap`` below the best PSNR before the plateau guard
#: restores the best checkpoint. Two filter out single noisy evaluations.
PLATEAU_ROLLBACK_MIN_EVALS = 2


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class TrainSettings(LossSettings, PenaltySettings, ObservationSettings, SceneSettings, ScheduleSettings,
                    ExecutionSettings):
    """The settings of one call of ``Model.train``, flat.

    They are those of a :class:`~euclid_polish.training.recipe.TrainingRecipe` without its network, which
    belongs to ``Model``. The groups in :mod:`~euclid_polish.training.settings` document them. ``Model.train``
    takes some under another keyword (``keyword`` of :class:`~euclid_polish.training.settings.Facts`).

    Parameters
    ----------
    resume_track : {"latest", "psnr"}
        Checkpoint to resume from: the last validation, or the best checkpoint.
    star_prior_payload : dict, optional
        Magnitudes and colors of the stars that the live forward model adds.
    """

    steps: int = ScheduleSettings.steps
    batch_size: int = ScheduleSettings.batch_size
    resume_track: str = "latest"
    star_prior_payload: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Check nothing: :func:`resolve_settings` fills this from a checked recipe."""

    def recipe(self, network: NetworkSettings) -> TrainingRecipe:
        """Return the settings as a checked recipe for this network."""
        names = [name for name, group in GROUP_OF.items() if group != "network"]
        return TrainingRecipe(network=network).replace(**{name: getattr(self, name) for name in names})


#: Settings of one run that no recipe holds.
_RUN_SETTINGS = ("resume_track", "star_prior_payload")
#: Keyword of ``Model.train`` -> setting, for those of a recipe.
_KEYWORDS = {facts.keyword: name for name, facts in FACTS.items() if name not in MODEL_SETTINGS}
#: Keywords of ``Model.train`` that go to ``Trainer.train`` as they are.
_LOOP_KEYWORDS = tuple(name for name, item in inspect.signature(Trainer.train).parameters.items()
                       if item.kind is item.KEYWORD_ONLY and name not in _KEYWORDS)
#: Settings that say how the Euclid examples are made; without effect when a TrainingData makes them.
EXAMPLE_SETTINGS = (*(name for name, group in GROUP_OF.items() if group in ("observation", "scene")),
                    "star_prior_payload")
#: Keywords that ``TrainingData.describe()`` has under another name.
_DATA_NAMES = {"hr_crop_size": "hr_crop", "crops_per_field": "crops_per_scene"}


def resolve_settings(
    recipe: TrainingRecipe | None, keywords: Mapping[str, Any], *, network: NetworkSettings,
    data: Mapping[str, Any] | None, seed: int | None = None, deterministic: bool = False,
) -> tuple[TrainSettings, dict[str, Any]]:
    """Combine a recipe, or the keywords of ``Model.train``, with the defaults, and check the result.

    Parameters
    ----------
    recipe : TrainingRecipe or None
        Supplies the settings. The keywords may then hold only what a recipe does not, such as callbacks.
    keywords : mapping
        What the caller of ``Model.train`` passed.
    network : NetworkSettings
        The network that will train.
    data : mapping or None
        ``TrainingData.describe()`` of the examples; None for Euclid records and the live forward model.
    seed, deterministic
        Those of the model.

    Returns
    -------
    settings : TrainSettings
    loop_keywords : dict
        The keywords that are no setting; they go to ``Trainer.train``.

    Raises
    ------
    ValueError
        If a setting is out of range, if settings do not fit the network or each other, if a keyword competes
        with the recipe or with the data object, or if it asks for a loss or a setting that is gone.
    TypeError
        For a keyword that does not exist.
    """
    given = without_retired(keywords, knees=network.asinh_knees)
    if recipe is not None:
        clash = sorted(given.keys() & _KEYWORDS.keys())
        if clash:
            raise ValueError(f"the recipe holds the training settings, but {clash} were also given as "
                             "keywords; use recipe.replace(...) to change them")
        given = {**recipe.train_kwargs(), **given}
    if data is not None:
        _drop_example_settings(given, data, by_caller=recipe is None)
    chosen = {name: given.pop(keyword) for keyword, name in _KEYWORDS.items() if keyword in given}
    run = {name: given.pop(name) for name in _RUN_SETTINGS if name in given}
    for name in given:
        _check_loop_keyword(name)
    checked = TrainingRecipe(network=network).replace(**{
        "steps": TrainSettings.steps, "batch_size": TrainSettings.batch_size, "seed": seed,
        "deterministic": deterministic, **chosen})
    checked.check_electrons_in(checked.observation.forward_onthefly or data is not None)
    values = {name: value for name, value in checked.settings().items() if GROUP_OF[name] != "network"}
    return TrainSettings(**{**values, "loss": checked.loss_name, **run}), given


def with_the_resumed_run(folder: str, keywords: Mapping[str, Any]) -> dict[str, Any]:
    """Return the keywords of ``Model.train``, with each setting of the whole run that they leave out taken
    from the run in ``folder``, which has a checkpoint.

    Its ``origin.json`` gives them, or their ``absent`` values if it predates them
    (:func:`~euclid_polish.training.recipe.run_wide_settings`), so that no default of today changes the run.
    ``deterministic`` belongs to the model and stays its own.
    """
    own = run_wide_settings(read_origin(folder))
    return {**{FACTS[name].keyword: value for name, value in own.items() if name not in MODEL_SETTINGS},
            **keywords}


def _drop_example_settings(given: dict[str, Any], data: Mapping[str, Any], *, by_caller: bool) -> None:
    """Take the settings of the Euclid examples out of ``given``, because the data object makes the examples.

    They are an error if the caller named them (``by_caller``). A recipe always has them, so there the ones
    that were changed get a note, unless the data object has the same value.
    """
    unused = [name for name in EXAMPLE_SETTINGS if _keyword(name) in given]
    if unused and by_caller:
        raise ValueError(f"{[_keyword(name) for name in unused]} describe the Euclid examples, but the data "
                         "object makes the examples")
    changed = []
    for name in unused:
        keyword = _keyword(name)
        value_of_data = data.get(_DATA_NAMES.get(keyword, keyword))
        if given.pop(keyword) not in (getattr(TrainSettings, name), value_of_data):
            changed.append(keyword)
    if changed:
        print("  note: the data object makes the examples; unused settings of the recipe: "
              + ", ".join(changed))


def _check_loop_keyword(name: str) -> None:
    """Raise a TypeError unless ``name`` is a keyword of ``Trainer.train``."""
    if name in _LOOP_KEYWORDS:
        return
    if name in MODEL_SETTINGS:
        hint = f"; it belongs to the model: Model(folder, {name}=...)"
    elif name in FACTS:
        hint = f"; the setting of that name is the keyword {FACTS[name].keyword!r}"
    else:
        hint = close_names(name, (*_KEYWORDS, *_RUN_SETTINGS, *_LOOP_KEYWORDS))
    raise TypeError(f"Model.train has no keyword {name!r}{hint}")


def _keyword(name: str) -> str:
    return FACTS[name].keyword if name in FACTS else name


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

def seed_of_examples(folder: str, settings: TrainSettings, seed: int | None) -> int | None:
    """Return the seed of the examples of a call of ``Model.train``.

    It is the seed of the run, except for a run that goes on from ``last/`` in its folder: that one draws new
    examples (:func:`~euclid_polish.training.trainer.stream_seed`), since with the same seed it would see
    those of its first steps again. A folder without ``last/`` was trained by an older version, and
    continuing it once more does what it did then.

    Parameters
    ----------
    folder : str
    settings : TrainSettings
    seed : int or None
        That of the run. None draws differently every time and stays None.
    """
    step = _resumed_step(folder, settings)
    return seed if seed is None or step is None else stream_seed(seed, step)


def _resumed_step(folder: str, settings: TrainSettings) -> int | None:
    """The step at which the run goes on from ``last/``; None if it does not."""
    return None if settings.resume_track == "psnr" else last_state_step(folder)


def check_validation_side(settings: TrainSettings, side: int | None) -> None:
    """Raise a ValueError if validation images of ``side`` HR pixels are too small for the full loss.

    None: their size is only known when they are read.
    """
    if side is None or settings.checkpoint_metric != "full_loss" or not settings.isotropy_penalty:
        return
    largest = max(int(window) for window, *_ in settings.effective("isotropy_scales"))
    if side < largest:
        raise ValueError(f"the full loss measures the isotropy penalty in windows of {largest} px, but the "
                         f"validation images have {side} px; use larger ones, or checkpoint_metric='psnr'")


def live_forward(settings: TrainSettings, psf_sets: dict[str, PSFSet], psf_note: str, *, seed: int | None,
                 scale: int) -> OnTheFlyForward:
    """Build the live Euclid forward model and print what it does.

    Parameters
    ----------
    settings : TrainSettings
    psf_sets : dict of str to PSFSet
        PSFs per band name, with the wings that the settings name.
    psf_note : str
        Where they come from, for the log.
    seed : int or None
        Seed of the random scenes.
    scale : int
        HR pixels along the side of an LR pixel.

    Raises
    ------
    ValueError
        If the kernels were clipped and the settings keep negative pixels, or the other way round.
    """
    print(f"  on-the-fly forward: {psf_note} · "
          f"{settings.crops_per_field} × {settings.hr_crop_size}px HR crops/field · "
          f"PSF warp p={settings.psf_warp_prob:g}, "
          f"alpha<= {settings.psf_warp_alpha_max:g}, "
          f"sigma={settings.psf_warp_sigma:g}px · "
          f"dark-core p={settings.saturation_mask_prob:g}")
    forward = OnTheFlyForward(
        psf_sets,
        seed=seed,
        crops_per_field=settings.crops_per_field,
        hr_crop_size=settings.hr_crop_size,
        scale=scale,
        target_fwhm_arcsec=settings.target_psf_fwhm_arcsec,
        star_prior_payload=settings.star_prior_payload,
        galaxy_blur_prob=settings.galaxy_blur_prob,
        galaxy_blur_fwhm_max_arcsec=settings.galaxy_blur_fwhm_max,
        galaxy_flux_scale_prob=settings.galaxy_flux_scale_prob,
        smooth_light_prob=settings.smooth_light_prob,
        nisp_artefacts_mode=settings.nisp_artefacts,
        **{**bright_star_kwargs(settings.bright_stars), **observation_keywords(settings)})
    if forward.keeps_negative_pixels != settings.keeps_negative_pixels:
        raise ValueError("the kernels keep their negative pixels, but psf_negative_pixels is 'clip', which "
                         "origin.json would record; train with psf_negative_pixels='keep'")
    _print_corrections(settings)
    _print_live_forward(forward, settings.bright_stars)
    return forward


def _print_corrections(settings: TrainSettings) -> None:
    on = [f"{name}={getattr(settings, name)}" for name in OBSERVATION_CORRECTIONS
          if getattr(settings, name) != FACTS[name].absent]
    if on:
        print("  corrections of the observation: " + ", ".join(on))


def _print_live_forward(forward: OnTheFlyForward, bright_stars: str) -> None:
    if bright_stars != "off":
        print(f"  bright stars: {bright_stars} (sky/observation/bright_stars.py)")
    print("  blank pixels: " + (
        f"pixels no exposure measured and bright star cores, {forward.blank_pixels.upper()} rates"
        if forward.blank_pixels else "off (legacy rectangular saturation blackout)"))
    if forward.galaxy_blur_prob:
        print(f"  galaxy pre-blur: p={forward.galaxy_blur_prob:g}, FWHM ~ U(0, "
              f"{forward.galaxy_blur_fwhm_max_arcsec:g})\" (stars stay sharp)")
    if forward.galaxy_flux_scale_prob:
        lo, hi = TRAIN_GALAXY_FLUX_SCALE_RANGE
        print(f"  galaxy flux scale: p={forward.galaxy_flux_scale_prob:g}, s ~ LogU({lo:g}, "
              f"{hi:g}) (stars untouched)")
    if forward.smooth_light_prob:
        lo, hi = TRAIN_SMOOTH_LIGHT_RE_ARCSEC
        print(f"  smooth light: p={forward.smooth_light_prob:g}, Sersic r_e ~ LogU({lo:g}, {hi:g})\" "
              "in truth and input (training/smooth_light.py)")
    if forward.nisp_artefacts != "off":
        print(f"  NISP artefacts: {forward.nisp_artefacts} (" + ", then ".join(
            words for modes, words in (
                (nisp_artefacts.PASTING, "real DR1 single-band stamps pasted into the input"),
                (nisp_artefacts.MASKING, "the viewer's single-band mask"))
            if forward.nisp_artefacts in modes) + "; sky/observation/nisp_artefacts.py)")
    if forward.noise_texture_jitter:
        lo, hi = NoiseTextureJitter.exposures
        print(f"  noise texture: randomised ({lo}-{hi} dithered exposures, "
              f"white share up to {NoiseTextureJitter.white_max:g})")
    if forward.inject_stars:
        print(f"  on-the-fly stars: {forward.star_density_arcmin2:.3f} per arcmin²")


def check_batches(dataset: tf.data.Dataset, instrument: Instrument, what: str) -> int | None:
    """Check the batches of a ``TrainingData`` and return the side of the HR images, None if it varies.

    Raises
    ------
    ValueError
        If it is no dataset, or does not hold ``(lr, hr)`` of float32 with the bands and the scale of
        ``instrument``.
    """
    if not isinstance(dataset, tf.data.Dataset):
        raise ValueError(f"{what} must return a tf.data.Dataset, got {type(dataset).__name__}")
    spec = dataset.element_spec
    lr, hr = spec if isinstance(spec, tuple) and len(spec) == 2 else (None, None)
    expected = (f"{what} must yield (lr, hr) of float32 electrons, shapes (B, h, w, {len(instrument.bands)}) "
                f"and (B, {instrument.rebin}*h, {instrument.rebin}*w, {len(instrument.bands)})")
    if not (isinstance(lr, tf.TensorSpec) and isinstance(hr, tf.TensorSpec)):
        raise ValueError(f"{expected}, got {spec}")
    if lr.shape.rank != 4 or hr.shape.rank != 4 or {lr.dtype, hr.dtype} != {tf.float32}:
        raise ValueError(f"{expected}, got {spec}")
    sides_fit = all(small is None or large is None or large == instrument.rebin * small
                    for small, large in zip(lr.shape[1:3], hr.shape[1:3], strict=True))
    if not sides_fit or not {lr.shape[3], hr.shape[3]} <= {len(instrument.bands), None}:
        raise ValueError(f"{expected}, got {spec}")
    height, width = hr.shape[1:3]
    return None if height is None or width is None else min(height, width)


# ---------------------------------------------------------------------------
# Penalties
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RealSky:
    """What :func:`with_real_sky` made.

    Attributes
    ----------
    train : tf.data.Dataset of (lr, hr, real)
        ``(lr, hr)`` without the penalty, and with ``real`` twice, without and with artifacts, if the run
        pastes them.
    penalty : RealEquivariance or None
    held_out : ndarray, shape (N, S, S, C), electrons, or None
        The crops that the full loss is measured on, one per tile that training never sees. None if the run
        selects by PSNR; it then trains on all tiles.
    held_out_pasted : ndarray or None
        The same crops with artifacts, if the run pastes them.
    record : dict
        What only this step knows of the real crops, for the records of the run.
    crop : int
        Side of the real crops, LR pixels.
    """

    train: tf.data.Dataset
    penalty: RealEquivariance | None = None
    held_out: np.ndarray | None = None
    held_out_pasted: np.ndarray | None = None
    record: dict[str, Any] = field(default_factory=dict)
    crop: int = 0


def with_real_sky(
    train: tf.data.Dataset, settings: TrainSettings, *, lr_crop: int, folder: str, pixel_scale_arcsec: float,
    stretch: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]], seed: int | None, kind: str,
) -> RealSky:
    """Add random crops of real sky to every batch, and build the penalty that reads them.

    Parameters
    ----------
    train : tf.data.Dataset of (lr, hr)
    settings : TrainSettings
    lr_crop : int
        Side of the crops, LR pixels.
    folder : str
        Checkpoint folder of the run, which tells whether it goes on.
    pixel_scale_arcsec : float
        Of an LR pixel.
    stretch : callable
        ``(lr, hr) -> (lr, hr)``, from electrons to what the network reads.
    seed : int or None
        Seed of the run; None counts as 0.
    kind : str
        Of the network. EuclidPOLISH has the term in its recipe, so a run of it without says so and records
        it.
    """
    if not settings.real_equivariance:
        if kind != EUCLID_POLISH:
            return RealSky(train)
        print("  real-sky equivariance: OFF (no real tiles), so this run lacks a term of the EuclidPOLISH "
              "recipe (real_equivariance_tiles)")
        return RealSky(train, record={"real_sky_term": "off"})
    path = str(settings.real_equivariance_tiles)
    start, full = settings.effective("real_equivariance_ramp")
    mask = settings.effective("real_equivariance_mask")
    first, last = _ramp_steps(settings)
    tiles = load_real_tiles(path)
    batch = settings.real_equivariance_batch or settings.batch_size
    drawn, held_out = None, None
    record: dict[str, Any] = {"real_equivariance_n_tiles": int(tiles.shape[0]),
                              "real_equivariance_batch": batch}
    if settings.checkpoint_metric == "full_loss":
        positions = tile_positions(path, tiles.shape[0])
        drawn, kept = hold_out(tiles.shape[0], positions, tiles.shape[1] * pixel_scale_arcsec / 3600.0,
                               most=HELD_OUT_TILES_GRID if settings.real_grid else HELD_OUT_TILES)
        held_out = central_crops(tiles, kept, lr_crop)
        record |= {"real_equivariance_n_held_out": len(kept), "real_equivariance_n_training": len(drawn),
                   "real_equivariance_overlap_checked": positions is not None}
    crops_seed = stream_seed(seed or 0, _resumed_step(folder, settings) or 0) + _REAL_CROPS_SEED
    real = real_crop_dataset(tiles, crop=lr_crop, batch_size=batch, seed=crops_seed, indices=drawn)
    held_out_pasted = None
    if settings.real_equivariance_artefacts:
        real = with_pasted_artefacts(real, seed=crops_seed + _ARTEFACTS_SEED)
        train = tf.data.Dataset.zip((train, real)).map(lambda pair, crops: (*pair, *crops)).prefetch(2)
        if held_out is not None:
            # The same ones in every run, so that the full losses of two runs compare.
            held_out_pasted = paste_artefacts(held_out, np.random.default_rng(_ARTEFACTS_SEED))
    else:
        train = tf.data.Dataset.zip((train, real)).map(
            lambda pair, crops: (pair[0], pair[1], crops)).prefetch(2)
    penalty = RealEquivariance(lambda lr: stretch(lr, lr)[0], source=os.path.basename(path),
                               border=mask[0], blank_margin=mask[1])
    print(f"  real-sky equivariance: λ={settings.real_equivariance:g}, {batch} × "
          f"{lr_crop}² LR crops/step from {tiles.shape[0]} tiles "
          f"({path}), ramped in over "
          f"{start * 100:g}–{full * 100:g}% of the run (steps {first}→{last})"
          + (f", masked: {mask[0]} LR px border, {mask[1]} LR px around blank input pixels"
             if any(mask) else ", unmasked"))
    if settings.real_equivariance_artefacts:
        print("  real-sky equivariance: real single-band NISP artefacts pasted into the turned copy, whose "
              "result must be that of the crop without them")
    if drawn is not None and held_out is not None:
        near = tiles.shape[0] - len(drawn) - len(held_out)
        print(f"  real tiles: {len(drawn)} for training, the last {len(held_out)} held out for the full loss"
              + (f", {near} unused because they can overlap those" if near else ""))
        if not record["real_equivariance_overlap_checked"]:
            print(f"  real tiles: {path} has no positions ({os.path.splitext(path)[0]}.json is missing), so "
                  "it was NOT checked whether tiles for training overlap the held-out ones")
    return RealSky(train, penalty, held_out, held_out_pasted, record, lr_crop)


def _ramp_steps(settings: TrainSettings) -> tuple[int, int]:
    """The steps between which the weight of the equivariance penalty grows from 0."""
    start, full = settings.effective("real_equivariance_ramp")
    return round(start * settings.steps), round(full * settings.steps)


def build_penalties(settings: TrainSettings, equivariance: RealEquivariance | None,
                    n_bands: int, scale: int = EUCLID.rebin, teacher: Teacher | None = None) -> Penalties:
    """Put the penalties of the run together with their weights.

    ``equivariance`` is the penalty that :func:`with_real_sky` built for the crops in the batches. ``scale``
    is the number of HR pixels along the side of an LR pixel. ``teacher`` is what that penalty compares with.
    """
    isotropy = None
    if settings.isotropy_penalty:
        isotropy = MultiScaleIsotropy(
            settings.effective("isotropy_scales"), knee_e=settings.effective("isotropy_knee"),
            n_bands=n_bands, tolerance=settings.effective("isotropy_tolerance"))
    real_grid = None
    if settings.real_grid and equivariance is not None:
        # The real crops are Euclid's, whatever the bands of the training data.
        first = EUCLID.bands[0]
        real_grid = RealGrid(light_noise_e=first.mer_rms_e * pixel_scatter_factor(first), n_bands=n_bands,
                             scale=scale, border=equivariance.border, blank_margin=equivariance.blank_margin)
    return Penalties(isotropy=isotropy, isotropy_weight=settings.isotropy_penalty,
                     equivariance=equivariance, equivariance_weight=settings.real_equivariance,
                     equivariance_ramp=(0, 0) if equivariance is None else _ramp_steps(settings),
                     equivariance_every=settings.effective("real_equivariance_every"),
                     real_grid=real_grid, real_grid_weight=settings.real_grid, teacher=teacher)


# ---------------------------------------------------------------------------
# Schedule and loss
# ---------------------------------------------------------------------------

def build_schedule(settings: TrainSettings) -> WarmupCosineDecay:
    """Build the learning-rate schedule: a linear warmup, then a cosine decay that ends with the run."""
    return WarmupCosineDecay(peak_lr=settings.lr_peak, final_lr=settings.lr_final,
                             warmup_steps=settings.lr_warmup_steps, total_steps=settings.steps)


def gate_plateau_guard(settings: TrainSettings) -> TrainSettings:
    """Switch the plateau guard off for a loss without the local optimum that the guard escapes from.

    The optimum is a network that passes the interpolated input through and leaves out every faint source.
    Rare point sources hardly move a mean absolute error, but they dominate a squared one.
    """
    if not settings.plateau_lr_enabled or settings.loss == "l1":
        return settings
    print(f"  plateau LR guard OFF for loss={settings.loss} "
          f"(no degenerate basin off L1 — guard is L1-only)")
    return replace(settings, plateau_lr_enabled=False)


def build_plateau_guard(settings: TrainSettings) -> PlateauGuard | None:
    """Build the guard against a stalled validation, None if it is off."""
    if not settings.plateau_lr_enabled:
        return None
    reducer = PlateauLRReducer(
        mode="max" if settings.plateau_lr_metric == "psnr_stretched" else "min",
        patience=settings.plateau_lr_patience, min_delta=settings.plateau_lr_min_delta,
        min_delta_rel=settings.plateau_lr_min_delta_rel, cooldown=settings.plateau_lr_cooldown)
    return PlateauGuard(
        reducer, metric=settings.plateau_lr_metric, factor=settings.plateau_lr_factor,
        rollback_min_gap=settings.plateau_rollback_min_gap,
        rollback_min_evals=PLATEAU_ROLLBACK_MIN_EVALS,
        recovery=settings.plateau_lr_recovery)


def loss_floor_e(fraction: float, scale: int = 2, bands: Sequence[Band] = EUCLID.bands) -> tuple[float, ...]:
    """Return a fraction of the sky scatter of every band, referred to one HR pixel.

    Parameters
    ----------
    fraction : float
        Fraction of the scatter of single pixels on the LR grid.
    scale : int
        HR pixels along the side of an LR pixel.
    bands : sequence of Band
        Bands with their sky noise ``mer_rms_e``.

    Returns
    -------
    tuple of float, electrons per HR pixel
    """
    check_setting("loss_floor", fraction)
    silent = [band.name for band in bands if not band.mer_rms_e > 0.0]
    if silent:
        raise ValueError(f"loss_floor needs the sky noise mer_rms_e of every band; "
                         f"{', '.join(silent)} has none")
    return tuple(float(fraction) * band.mer_rms_e * pixel_scatter_factor(band) / scale ** 2 for band in bands)


def print_loss(settings: TrainSettings, *, bands: Sequence[Band], scale: int, knees: Sequence[float]) -> None:
    """Print the floor of the loss, if there is one, and the knees it scores, if it leaves some out."""
    if settings.loss_floor:
        floor = loss_floor_e(settings.loss_floor, scale, bands)
        print("  loss floor (e⁻/HR px): "
              + ", ".join(f"{band.name} {f:.3g}" for band, f in zip(bands, floor, strict=True)))
        if settings.scored_knees:
            print("  loss scores the knees (e⁻): " + "; ".join(
                f"{band.name} " + ", ".join(f"{knee:g}" for knee in scored)
                for band, scored in zip(bands, scored_knees(knees, floor), strict=True)))


def print_step(settings: TrainSettings) -> None:
    """Print how the training step is compiled, if not in the plain way."""
    parts = [name for name, on in (("XLA", settings.xla),
                                   ("bf16 blocks", settings.bf16)) if on]
    if parts:
        print("  training step: " + " + ".join(parts))


def provenance_fields(recipe: TrainingRecipe, record: dict[str, Any],
                      data: TrainingData | None) -> dict[str, Any]:
    """Return what the provenance record of the run keeps besides its seed and its length.

    ``record`` is that of :func:`with_real_sky`.
    """
    live = recipe.observation.forward_onthefly
    made_by: dict[str, Any] = {"forward_onthefly": live}
    if live:
        made_by["noise_model"] = NOISE_MODEL
    if data is not None:
        made_by["data"] = data.describe()
    return made_by | recipe.penalties.record() | record


# ---------------------------------------------------------------------------
# Files of the run
# ---------------------------------------------------------------------------

def write_run_files(
    folder: str, recipe: TrainingRecipe, instrument: Instrument, *, forked_from: str | None,
    record: dict[str, Any], new: bool, learned_knee_bounds: tuple[float, float] | None,
    data: Mapping[str, Any] | None, origin: Mapping[str, Any] | None = None,
) -> None:
    """Make a checkpoint folder describe itself, before its first checkpoint.

    ``polish.json`` is always written. ``origin.json`` is written for a new network only: it says how the
    network started, and a resumed run does not change that. A new network replaces the file of a run that
    ended without a checkpoint.

    Parameters
    ----------
    folder : str
        Made if it does not exist.
    recipe : TrainingRecipe
        The settings of the run, with the network that trains, which for a fork is that of its source.
    instrument : Instrument
        Bands and pixel grids of the examples.
    forked_from : str or None
        Folder of the network that the weights come from.
    record : dict
        What :func:`with_real_sky` recorded about the real crops.
    new : bool
        True if the network has not been trained in this folder before.
    learned_knee_bounds : (float, float) or None
        Electrons. None without a learned output knee.
    data : mapping or None
        ``TrainingData.describe()`` of the examples; None for Euclid records and the live forward model.
    origin : mapping, optional
        The content of ``origin.json`` from the caller of ``Model.train``, to which ``record`` is added.
        Default: made from the rest.
    """
    os.makedirs(folder, exist_ok=True)
    bounds = learned_knee_bounds or LEARNED_KNEE_BOUNDS_E
    if new:
        if origin is None:
            origin = _own_origin(recipe, forked_from, bounds, data)
        # An origin of the caller does not know what only the start of the run knows, such as the real tiles.
        write_origin(folder, {**origin, **record})
    else:
        _record_a_changed_plan(folder, {**_own_origin(recipe, forked_from, bounds, data), **record})
    if data is not None and not new:
        _warn_if_relabeled(folder, instrument, data.get("target_fwhm_arcsec"))
    write_model_spec(
        folder, recipe, instrument=instrument, learned_knee_bounds=bounds,
        target_fwhm_arcsec=(recipe.scene.target_psf_fwhm_arcsec if data is None
                            else data.get("target_fwhm_arcsec")))


def _own_origin(recipe: TrainingRecipe, forked_from: str | None, learned_knee_bounds: tuple[float, float],
                data: Mapping[str, Any] | None) -> dict[str, Any]:
    """The content of ``origin.json`` for a run whose caller gives none."""
    origin = recipe.to_origin(op="fork" if forked_from else "add", forked_from=forked_from,
                              learned_knee_bounds=learned_knee_bounds)
    if data is None:
        return origin | live_kernels(recipe.observation)
    for name in EXAMPLE_SETTINGS:
        if name not in ("forward_onthefly", "target_psf_fwhm_arcsec"):
            origin.pop(name, None)
    return origin | {"target_psf_fwhm_arcsec": data.get("target_fwhm_arcsec"), "data": dict(data)}


def _record_a_changed_plan(folder: str, now: Mapping[str, Any]) -> None:
    """Set ``one_shot`` to false in ``origin.json`` if a resumed run has other settings than at its start.

    A file without the key stays as it is: an older version wrote it. A setting that is not set counts as the
    value it stands for.
    """
    recorded = read_origin(folder)
    if not recorded.get("one_shot"):
        return
    now = json.loads(json.dumps(now))        # as the file has it: lists, not tuples
    # The plateau guard is switched off for every loss but l1, whatever was asked for.
    ignored = "plateau_" if now.get("loss_norm") != "l1" else "\0"
    # Rotation pools can lack the names of their kernels, which says nothing about a change.
    keys = (*_PLAN_KEYS, PSF_KERNELS) if recorded.get(PSF_KERNELS) and now.get(PSF_KERNELS) else _PLAN_KEYS
    changed = [key for key in keys
               if not key.startswith(ignored) and _plan_value(recorded, key) != _plan_value(now, key)]
    if not changed:
        return
    print("  this run is no longer one-shot: it was resumed with other values of "
          + ", ".join(f"{key} ({recorded.get(key)!r} -> {now.get(key)!r})" for key in changed))
    write_origin(folder, {**recorded, "one_shot": False})


def _plan_value(origin: Mapping[str, Any], key: str) -> Any:
    value = origin.get(key)
    return _UNSET.get(key) if value is None else value


def _warn_if_relabeled(folder: str, instrument: Instrument, target_fwhm_arcsec: float | None) -> None:
    """Warn if ``polish.json`` gets other zeropoints or another target FWHM than the weights have.

    Other data may be what the caller wants, but until a new best checkpoint is saved the new values describe
    the old weights.
    """
    before = recorded_spec(folder)
    if before is None:
        return
    zeropoints = tuple(band.sim_zeropoint_e for band in instrument.bands)
    for name, old, now in (("zeropoints_ab", before.zeropoints_ab, zeropoints),
                           ("target_fwhm_arcsec", before.target_fwhm_arcsec, target_fwhm_arcsec)):
        if old != now:
            logger.warning("%s: the data of this run changes %s in %s from %s to %s", folder, name,
                           SPEC_FILENAME, old, now)


def recorded_spec(folder: str) -> ModelSpec | None:
    """Read ``polish.json`` of a checkpoint folder or of the run folder above it; None if there is none."""
    for directory in member_search_dirs(folder):
        path = Path(directory) / SPEC_FILENAME
        if path.is_file():
            return ModelSpec.from_dict(read_json_object(path))
    return None
