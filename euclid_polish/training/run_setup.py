"""The steps between a call of ``Model.train`` and the training loop.

``Model.train`` calls these in the order they stand here: settings, checks, examples, penalties, schedule,
loss and the files of the run. The console reads the printed lines, so their wording and order are fixed.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.inference.spec import SPEC_FILENAME, ModelSpec, read_json_object
from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.psf import PSFSet
from euclid_polish.sky.observation.noise import pixel_scatter_factor
from euclid_polish.training.brightness import (
    BRIGHTNESS_KERNEL_PX,
    BRIGHTNESS_SCALES,
    BrightnessConsistency,
    block_noise_factors,
    core_kernel,
)
from euclid_polish.training.data import TrainingData
from euclid_polish.training.equivariance import RealEquivariance, load_real_tiles, real_crop_dataset
from euclid_polish.training.forward_onthefly import (
    OnTheFlyForward,
    bright_star_kwargs,
)
from euclid_polish.training.inference import member_search_dirs
from euclid_polish.training.isotropy import DEFAULT_DECAY, MultiScaleIsotropy, canonical_scales
from euclid_polish.training.loss_names import LOSS_NAMES, plateau_guard_applies
from euclid_polish.training.losses import knee_tilt_weights
from euclid_polish.training.lr_schedule import WarmupCosineDecay
from euclid_polish.training.origin import ORIGIN_FILENAME, write_model_spec, write_origin
from euclid_polish.training.recipe import UNRECORDED, TrainingRecipe, train_keyword
from euclid_polish.training.settings import (
    DEFAULT_EQUIVARIANCE_MASK,
    DEFAULT_EQUIVARIANCE_RAMP,
    DEFAULT_ISOTROPY_KNEE_E,
    DEFAULT_ISOTROPY_SCALES,
    DEFAULT_ISOTROPY_TOLERANCE,
    EQUIVARIANCE_FORM,
    GROUP_OF,
    LEARNED_KNEE_BOUNDS_E,
    ExecutionSettings,
    LossSettings,
    NetworkSettings,
    ObservationSettings,
    PenaltySettings,
    SceneSettings,
    ScheduleSettings,
    setting_default,
)
from euclid_polish.training.target_blur import validate_target_fwhm_arcsec

logger = logging.getLogger(__name__)

#: Offset between the seed of a run and the seed of its real-sky crops.
_REAL_CROPS_SEED = 0x5EA1


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class TrainSettings(LossSettings, PenaltySettings, ObservationSettings, SceneSettings, ScheduleSettings,
                    ExecutionSettings):
    """The settings of one call of ``Model.train``, flat.

    They are those of a :class:`~euclid_polish.training.recipe.TrainingRecipe` without its network, which
    belongs to ``Model``. The groups in :mod:`~euclid_polish.training.settings` document them. ``Model.train``
    takes some under another keyword, see :func:`~euclid_polish.training.recipe.train_keyword`.

    ``Model.train`` has two defaults of its own, 300 000 steps and 16 examples per step, where the recipe has
    100 000 and 4.

    Parameters
    ----------
    resume_track : {"latest", "psnr"}
        Checkpoint to resume from: the newest one, or the one with the best validation PSNR.
    star_prior_payload : dict, optional
        Magnitudes and colors of the stars that the live forward model adds.
    """

    steps: int = 300_000
    batch_size: int = 16
    resume_track: str = "latest"
    star_prior_payload: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Take every value as it is: ``Model.train`` also takes values that no new recipe may have, such as a
        deprecated loss, and :func:`check_settings` judges them."""


#: Settings of one run that no recipe holds.
_RUN_SETTINGS = ("resume_track", "star_prior_payload")
#: Settings that ``Model`` and ``Trainer.train`` take, and not ``Model.train`` itself.
_SET_ELSEWHERE = {"seed", "deterministic", "evaluate_every", "milestones"}
#: Every setting that is a keyword of ``Model.train``.
SETTING_NAMES = (*(name for name, group in GROUP_OF.items()
                   if group != "network" and name not in _SET_ELSEWHERE), *_RUN_SETTINGS)
#: Settings that say how the Euclid examples are made; without effect when a TrainingData makes them.
EXAMPLE_SETTINGS = (*(name for name, group in GROUP_OF.items() if group in ("observation", "scene")),
                    "star_prior_payload")
#: Keyword of ``Model.train`` -> setting.
_KEYWORDS = {train_keyword(name): name for name in SETTING_NAMES}
#: Keywords that ``TrainingData.describe()`` has under another name.
_DATA_NAMES = {"hr_crop_size": "hr_crop", "crops_per_field": "crops_per_scene"}


def resolve_settings(
    recipe: TrainingRecipe | None, keywords: Mapping[str, Any], *, data: Mapping[str, Any] | None,
    seed: int | None = None, deterministic: bool = False,
) -> tuple[TrainSettings, dict[str, Any]]:
    """Combine a recipe, or the keywords of ``Model.train``, with the defaults.

    Parameters
    ----------
    recipe : TrainingRecipe or None
        Supplies the settings. The keywords may then hold only what a recipe does not, such as callbacks.
    keywords : mapping
        What the caller of ``Model.train`` passed.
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
        If a keyword competes with the recipe or with the data object.
    """
    given = dict(keywords)
    if recipe is not None:
        from_recipe = recipe.train_kwargs()
        clash = sorted(keyword for keyword in given
                       if keyword in from_recipe or _KEYWORDS.get(keyword, "") in GROUP_OF)
        if clash:
            raise ValueError(f"the recipe holds the training settings, but {clash} were also given as "
                             "keywords; use recipe.replace(...) to change them")
        given = {**from_recipe, **given}
    if data is not None:
        unused = [keyword for keyword, name in _KEYWORDS.items()
                  if name in EXAMPLE_SETTINGS and keyword in given]
        if unused and recipe is None:
            raise ValueError(f"{unused} describe the Euclid examples, but the data object makes the examples")
        # A setting that the data object has too is not worth a note.
        changed = [keyword for keyword in unused if given.pop(keyword) not in
                   (getattr(TrainSettings, _KEYWORDS[keyword]), data.get(_DATA_NAMES.get(keyword, keyword)))]
        if changed:
            print("  note: the data object makes the examples; unused settings of the recipe: "
                  + ", ".join(changed))
    chosen = {name: given.pop(keyword) for keyword, name in _KEYWORDS.items() if keyword in given}
    chosen |= {name: given[name] for name in ("evaluate_every", "milestones") if name in given}
    settings = TrainSettings(seed=seed, deterministic=deterministic, **chosen)
    validate_target_fwhm_arcsec(settings.target_psf_fwhm_arcsec)
    return settings, given


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_settings(settings: TrainSettings, *, electrons_out: bool, electrons_in: bool) -> None:
    """Raise ValueError for settings that do not fit the network, the examples or each other.

    Parameters
    ----------
    settings : TrainSettings
    electrons_out : bool
        True if the network outputs electrons, through a learned output knee.
    electrons_in : bool
        True if the batches reach the trainer in electrons: from the live forward model or a ``TrainingData``.
    """
    live = settings.forward_onthefly
    if not float(settings.isotropy_penalty) >= 0.0:
        raise ValueError(f"isotropy_penalty must be non-negative, got {settings.isotropy_penalty!r}")
    if not float(settings.real_equivariance) >= 0.0:
        raise ValueError(f"real_equivariance must be non-negative, got {settings.real_equivariance!r}")
    for name in ("isotropy_penalty", "brightness_consistency", "real_equivariance"):
        if getattr(settings, name) and not (electrons_out and electrons_in):
            raise ValueError(f"{name} needs a learned-output-knee member (electrons out) trained on the live "
                             "(on-the-fly) forward model or a TrainingData (electrons in)")
    if settings.brightness_consistency and not live:
        raise ValueError("brightness_consistency compares with the PSF and the noise of Euclid, which only "
                         "the live forward model (forward_onthefly=True) knows; it cannot be used with a "
                         "data object")
    if settings.real_equivariance and not settings.real_equivariance_tiles:
        raise ValueError("real_equivariance needs real_equivariance_tiles (a .npy of real LR tiles)")
    equivariance_ramp_fractions(settings)
    if live:
        return
    for name in ("galaxy_flux_scale_prob", "smooth_light_prob", "galaxy_blur_prob", "noise_texture_jitter"):
        if getattr(settings, name):
            raise ValueError(f"{name} needs the live (on-the-fly) forward model; the scenes and the noise of "
                             "records are fixed")
    if (settings.nisp_artefacts or "off") != "off":
        raise ValueError("nisp_artefacts needs the live (on-the-fly) forward model")


def check_crop(settings: TrainSettings, hr_crop: int, scale: int) -> None:
    """Raise ValueError if a penalty does not fit training crops of ``hr_crop`` HR pixels."""
    windows = [int(window) for window, *_ in isotropy_scales(settings)]
    if settings.isotropy_penalty and max(windows) > hr_crop:
        raise ValueError(f"isotropy windows {windows} must fit the {hr_crop}-px training crops")
    mask = equivariance_mask(settings)
    lr_crop = hr_crop // scale
    if settings.real_equivariance and (len(mask) != 2 or min(mask) < 0 or 2 * mask[0] >= lr_crop):
        raise ValueError("real_equivariance_mask must be (border, blank margin) LR px, both >= 0, the border "
                         f"leaving part of the {lr_crop}-px real crop, "
                         f"got {settings.real_equivariance_mask!r}")


def equivariance_ramp_fractions(settings: TrainSettings) -> tuple[float, float]:
    """Return the fractions of the run between which the equivariance penalty ramps in."""
    ramp = tuple(float(v) for v in (settings.real_equivariance_ramp or DEFAULT_EQUIVARIANCE_RAMP))
    if len(ramp) != 2 or not 0.0 <= ramp[0] <= ramp[1] <= 1.0:
        raise ValueError(f"real_equivariance_ramp must be two fractions 0 <= start <= full "
                         f"<= 1, got {settings.real_equivariance_ramp!r}")
    return ramp


def equivariance_mask(settings: TrainSettings) -> tuple[int, ...]:
    """Return ``(border, blank margin)`` of the equivariance penalty, LR pixels."""
    given = settings.real_equivariance_mask
    return tuple(int(v) for v in (DEFAULT_EQUIVARIANCE_MASK if given is None else given))


def isotropy_scales(settings: TrainSettings) -> tuple[tuple[float, float, float, float], ...]:
    """Return the scales of the isotropy penalty with their weights."""
    return canonical_scales(settings.isotropy_scales or DEFAULT_ISOTROPY_SCALES)


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

def live_forward(settings: TrainSettings, psf_sets: dict[str, PSFSet], psf_note: str, *, seed: int | None,
                 scale: int) -> OnTheFlyForward:
    """Build the live Euclid forward model and print what it does.

    Parameters
    ----------
    settings : TrainSettings
    psf_sets : dict of str to PSFSet
        PSFs per band name.
    psf_note : str
        Where they come from, for the log.
    seed : int or None
        Seed of the random scenes.
    scale : int
        HR pixels along the side of an LR pixel.
    """
    print(f"  on-the-fly forward: {psf_note} · "
          f"{int(settings.crops_per_field)} × {int(settings.hr_crop_size)}px HR crops/field · "
          f"PSF warp p={float(settings.psf_warp_prob):g}, "
          f"alpha<= {float(settings.psf_warp_alpha_max):g}, "
          f"sigma={float(settings.psf_warp_sigma):g}px · "
          f"dark-core p={float(settings.saturation_mask_prob):g}")
    forward = OnTheFlyForward(
        psf_sets,
        seed=seed,
        crops_per_field=int(settings.crops_per_field),
        hr_crop_size=int(settings.hr_crop_size),
        scale=scale,
        starless=bool(settings.starless),
        psf_warp_prob=float(settings.psf_warp_prob),
        psf_warp_alpha_max=float(settings.psf_warp_alpha_max),
        psf_warp_sigma=float(settings.psf_warp_sigma),
        saturation_mask_prob=float(settings.saturation_mask_prob),
        target_fwhm_arcsec=float(settings.target_psf_fwhm_arcsec),
        star_prior_payload=settings.star_prior_payload,
        noise_texture_jitter=bool(settings.noise_texture_jitter),
        galaxy_blur_prob=float(settings.galaxy_blur_prob),
        galaxy_blur_fwhm_max_arcsec=float(settings.galaxy_blur_fwhm_max),
        galaxy_flux_scale_prob=float(settings.galaxy_flux_scale_prob),
        smooth_light_prob=float(settings.smooth_light_prob),
        nisp_artefacts_mode=str(settings.nisp_artefacts or "off"),
        blank_pixels=settings.blank_pixels or None,
        **bright_star_kwargs(settings.bright_stars))
    _print_live_forward(forward, settings.bright_stars or "off")
    return forward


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
        lo, hi = Config.TRAIN_GALAXY_FLUX_SCALE_RANGE
        print(f"  galaxy flux scale: p={forward.galaxy_flux_scale_prob:g}, s ~ LogU({lo:g}, "
              f"{hi:g}) (stars untouched)")
    if forward.smooth_light_prob:
        lo, hi = Config.TRAIN_SMOOTH_LIGHT_RE_ARCSEC
        print(f"  smooth light: p={forward.smooth_light_prob:g}, Sersic r_e ~ LogU({lo:g}, {hi:g})\" "
              "in truth and input (training/smooth_light.py)")
    if forward.nisp_artefacts != "off":
        print(f"  NISP artefacts: {forward.nisp_artefacts} "
              + ("(real DR1 single-band stamps pasted into the input, then "
                 if forward.nisp_artefacts == "real" else "(")
              + "the viewer's single-band mask; sky/observation/nisp_artefacts.py)")
    if forward.noise_texture_jitter:
        lo, hi = Config.NOISE_TEXTURE_JITTER_EXPOSURES
        print(f"  noise texture: randomised ({lo}-{hi} dithered exposures, "
              f"white share up to {Config.NOISE_TEXTURE_JITTER_WHITE_MAX:g})")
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
class RealSkyPenalty:
    """The equivariance penalty and what the trainer needs with it.

    Parameters
    ----------
    penalty : RealEquivariance or None
        None: no penalty.
    ramp : (int, int)
        Steps between which the weight grows from 0.
    record : dict
        What the provenance record keeps.
    """

    penalty: RealEquivariance | None = None
    ramp: tuple[int, int] = (0, 0)
    record: dict[str, Any] = field(default_factory=dict)


def with_real_sky(train: tf.data.Dataset, settings: TrainSettings, *, lr_crop: int,
                  stretch: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]],
                  seed: int | None) -> tuple[tf.data.Dataset, RealSkyPenalty]:
    """Add random crops of real sky to every batch, and build the penalty that reads them.

    Parameters
    ----------
    train : tf.data.Dataset of (lr, hr)
    settings : TrainSettings
    lr_crop : int
        Side of the crops, LR pixels.
    stretch : callable
        ``(lr, hr) -> (lr, hr)``, from electrons to what the network reads.
    seed : int or None
        Seed of the run; None counts as 0.

    Returns
    -------
    train : tf.data.Dataset of (lr, hr, real)
        Unchanged without the penalty.
    real_sky : RealSkyPenalty
    """
    if not settings.real_equivariance:
        return train, RealSkyPenalty()
    path = str(settings.real_equivariance_tiles)
    weight = float(settings.real_equivariance)
    fractions, mask = equivariance_ramp_fractions(settings), equivariance_mask(settings)
    ramp = (round(fractions[0] * int(settings.steps)), round(fractions[1] * int(settings.steps)))
    tiles = load_real_tiles(path)
    batch = int(settings.real_equivariance_batch or settings.batch_size)
    real = real_crop_dataset(tiles, crop=lr_crop, batch_size=batch, seed=(seed or 0) + _REAL_CROPS_SEED)
    train = tf.data.Dataset.zip((train, real)).map(
        lambda pair, crops: (pair[0], pair[1], crops)).prefetch(2)
    penalty = RealEquivariance(lambda lr: stretch(lr, lr)[0], source=os.path.basename(path),
                               border=mask[0], blank_margin=mask[1])
    print(f"  real-sky equivariance: λ={weight:g}, {batch} × "
          f"{lr_crop}² LR crops/step from {int(tiles.shape[0])} tiles "
          f"({settings.real_equivariance_tiles}), ramped in over "
          f"{fractions[0] * 100:g}–{fractions[1] * 100:g}% of the run (steps {ramp[0]}→{ramp[1]})"
          + (f", masked: {mask[0]} LR px border, {mask[1]} LR px around blank input pixels"
             if any(mask) else ", unmasked"))
    return train, RealSkyPenalty(penalty, ramp, {
        "real_equivariance": weight,
        "real_equivariance_tiles": path,
        "real_equivariance_n_tiles": int(tiles.shape[0]),
        "real_equivariance_batch": batch,
        "real_equivariance_ramp": list(fractions),
        "real_equivariance_form": EQUIVARIANCE_FORM,
        "real_equivariance_mask": list(mask),
    })


def build_isotropy(settings: TrainSettings, n_bands: int) -> tuple[MultiScaleIsotropy | None, dict[str, Any]]:
    """Build the isotropy penalty and what the provenance record keeps of it."""
    if not settings.isotropy_penalty:
        return None, {}
    knee = float(settings.isotropy_knee) if settings.isotropy_knee else DEFAULT_ISOTROPY_KNEE_E
    tolerance = (DEFAULT_ISOTROPY_TOLERANCE if settings.isotropy_tolerance is None
                 else float(settings.isotropy_tolerance))
    scales = isotropy_scales(settings)
    penalty = MultiScaleIsotropy(scales, knee_e=knee, n_bands=n_bands, tolerance=tolerance,
                                 decay=0.0 if settings.isotropy_per_batch else DEFAULT_DECAY)
    return penalty, {
        "isotropy_penalty": float(settings.isotropy_penalty),
        "isotropy_knee": knee,
        "isotropy_scales": [list(scale) for scale in scales],
        "isotropy_tolerance": tolerance,
        **({"isotropy_per_batch": True} if settings.isotropy_per_batch else {}),
    }


def build_brightness(psf_sets: Mapping[str, PSFSet], scale: int) -> BrightnessConsistency:
    """Build the brightness penalty from the mean PSF and the noise of every Euclid band."""
    return BrightnessConsistency(
        [core_kernel(psf_sets[band.name].mean().data, BRIGHTNESS_KERNEL_PX) for band in EUCLID.bands],
        [band.mer_rms_e for band in EUCLID.bands],
        [block_noise_factors(band, BRIGHTNESS_SCALES) for band in EUCLID.bands],
        scales=BRIGHTNESS_SCALES, rebin=scale)


# ---------------------------------------------------------------------------
# Schedule and loss
# ---------------------------------------------------------------------------

def build_schedule(settings: TrainSettings) -> WarmupCosineDecay:
    """Build the learning-rate schedule: a linear warmup, then a cosine decay that ends with the run."""
    return WarmupCosineDecay(peak_lr=settings.lr_peak, final_lr=settings.lr_final,
                             warmup_steps=settings.lr_warmup_steps, total_steps=settings.steps)


def gate_plateau_guard(settings: TrainSettings) -> TrainSettings:
    """Switch the plateau guard off for a loss without the local optimum that the guard escapes from."""
    if not settings.plateau_lr_enabled or plateau_guard_applies(settings.loss):
        return settings
    print(f"  plateau LR guard OFF for loss={settings.loss} "
          f"(no degenerate basin off L1 — guard is L1-only)")
    return replace(settings, plateau_lr_enabled=False)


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
    if not (math.isfinite(fraction) and fraction >= 0.0):
        raise ValueError(f"loss_floor must be non-negative, got {fraction!r}")
    silent = [band.name for band in bands if not band.mer_rms_e > 0.0]
    if silent:
        raise ValueError(f"loss_floor and the Lupton loss need the sky noise mer_rms_e of every band; "
                         f"{', '.join(silent)} has none")
    return tuple(float(fraction) * band.mer_rms_e * pixel_scatter_factor(band) / scale ** 2 for band in bands)


def print_loss(settings: TrainSettings, *, knees: Sequence[float] | None, bands: Sequence[Band], scale: int,
               brightness: BrightnessConsistency | None) -> dict[str, Any]:
    """Print the settings of the loss that differ from the plain one, and return them for the record."""
    record: dict[str, Any] = {}
    scored = tuple(settings.loss_knees) if settings.loss_knees else tuple(knees or ())

    def per_band(fraction: float) -> str:
        floor = loss_floor_e(fraction, scale, bands)
        return ", ".join(f"{band.name} {f:.3g}" for band, f in zip(bands, floor, strict=True))

    if settings.loss_knee_weights:
        record["loss_knee_weights"] = [float(w) for w in settings.loss_knee_weights]
        print("  loss knee weights: " + ", ".join(
            f"{q:g} e⁻ {float(w):g}" for q, w in zip(scored, settings.loss_knee_weights, strict=True)))
    if settings.lupton_loss:
        record["lupton_loss"] = True
        print("  Lupton loss: asinh(x / s) per band, s (e⁻/HR px) = " + per_band(1.0))
    if brightness is not None:
        record["brightness_consistency"] = True
        print(f"  brightness consistency: {brightness.describe()}")
    if settings.knee_tilt:
        tilt = float(settings.knee_tilt)
        record["knee_tilt"] = tilt
        print(f"  knee tilt {tilt:+g}: weights " + ", ".join(
            f"{q:g} e⁻ {w:.2f}" for q, w in zip(scored, knee_tilt_weights(scored, tilt, 1), strict=True)))
    if settings.loss_floor:
        print("  loss floor (e⁻/HR px): " + per_band(float(settings.loss_floor)))
    if settings.loss_knees:
        print("  loss knees (e⁻): " + ",".join(f"{q:g}" for q in settings.loss_knees)
              + " of the input knees " + ",".join(f"{q:g}" for q in knees or ()))
    return record


def print_step(settings: TrainSettings) -> None:
    """Print how the training step is compiled, if not in the plain way."""
    parts = [name for name, on in (("XLA", settings.xla),
                                   ("bf16 blocks", settings.bf16)) if on]
    if parts:
        print("  training step: " + " + ".join(parts))


def trainer_keywords(settings: TrainSettings) -> dict[str, Any]:
    """Return the settings that :class:`~euclid_polish.training.trainer.Trainer` takes as they are."""
    same = {keyword: getattr(settings, name) for keyword, name in _KEYWORDS.items()
            if name.startswith("plateau_") or name in ("resume_track", "xla", "steps_per_call",
                                                       "device_prefetch")}
    return same | {"isotropy_weight": float(settings.isotropy_penalty),
                   "equivariance_weight": float(settings.real_equivariance)}


def provenance_fields(settings: TrainSettings, record: Mapping[str, Any],
                      data: TrainingData | None) -> dict[str, Any]:
    """Return what the provenance record of the run keeps besides its seed and its length."""
    made_by: dict[str, Any] = {"forward_onthefly": bool(settings.forward_onthefly)}
    if settings.forward_onthefly:
        made_by["noise_model"] = Config.NOISE_MODEL
    if data is not None:
        made_by["data"] = data.describe()
    return made_by | dict(record)


# ---------------------------------------------------------------------------
# Files of the run
# ---------------------------------------------------------------------------

def write_run_files(
    folder: str, settings: TrainSettings, network: NetworkSettings, instrument: Instrument, *,
    seed: int | None, forked_from: str | None, record: Mapping[str, Any], new: bool,
    learned_knee_bounds: tuple[float, float] | None, data: Mapping[str, Any] | None,
    loop: Mapping[str, Any] | None = None,
) -> None:
    """Make a checkpoint folder describe itself, before its first checkpoint.

    ``polish.json`` is always written. ``origin.json`` is written for a new network only, and never over the
    one of the caller: it says how the network started, and a resumed run does not change that.

    Parameters
    ----------
    folder : str
        Made if it does not exist.
    settings : TrainSettings
    network : NetworkSettings
        What the network is, which for a fork is what its source is.
    instrument : Instrument
        Bands and pixel grids of the examples.
    seed : int or None
    forked_from : str or None
        Folder of the network that the weights come from.
    record : mapping
        What the steps above recorded about the loss and the penalties.
    new : bool
        True if the network has not been trained in this folder before.
    learned_knee_bounds : (float, float) or None
        Electrons. None without a learned output knee.
    data : mapping or None
        ``TrainingData.describe()`` of the examples; None for Euclid records and the live forward model.
    loop : mapping, optional
        Settings of the training loop that ``settings`` does not hold, such as ``evaluate_every``. They are
        recorded, with the rest of the schedule, for a run on ``data`` only; :data:`UNRECORDED
        <euclid_polish.training.recipe.UNRECORDED>` says why.
    """
    os.makedirs(folder, exist_ok=True)
    bounds = learned_knee_bounds or LEARNED_KNEE_BOUNDS_E
    if new and not os.path.exists(os.path.join(folder, ORIGIN_FILENAME)):
        recipe = _recorded_recipe(settings, network, seed, has_data=data is not None)
        origin = recipe.to_origin(op="fork" if forked_from else "add", forked_from=forked_from,
                                  learned_knee_bounds=bounds)
        origin |= {"loss_norm": settings.loss, **record}
        if data is not None:
            for name in EXAMPLE_SETTINGS:
                if name != "target_psf_fwhm_arcsec":
                    origin.pop(name, None)
            used = {name: getattr(settings, name) for name in SETTING_NAMES} | dict(loop or {})
            origin |= {"forward_onthefly": False, "target_psf_fwhm_arcsec": data.get("target_fwhm_arcsec"),
                       **{name: used[name] for name in UNRECORDED if name in used}, "data": dict(data)}
        write_origin(folder, origin)
    if data is not None and not new:
        _warn_if_relabeled(folder, instrument, data.get("target_fwhm_arcsec"))
    masked = (settings.nisp_artefacts or "off") != "off"
    write_model_spec(
        folder,
        TrainingRecipe(network=network).replace(
            forward_onthefly=masked, nisp_artefacts=settings.nisp_artefacts if masked else "off"),
        instrument=instrument, learned_knee_bounds=bounds,
        target_fwhm_arcsec=(float(settings.target_psf_fwhm_arcsec) if data is None
                            else data.get("target_fwhm_arcsec")))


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


def _recorded_recipe(settings: TrainSettings, network: NetworkSettings, seed: int | None, *,
                     has_data: bool) -> TrainingRecipe:
    """Return the recipe with every setting that ``origin.json`` keeps, except the penalties.

    The steps that build the penalties record them, because only they know what stands behind a None, such as
    the number of real crops.
    """
    changes: dict[str, Any] = {}
    for name in SETTING_NAMES:
        if (name in _RUN_SETTINGS or name in UNRECORDED or GROUP_OF[name] == "penalties"
                or (has_data and name in EXAMPLE_SETTINGS)):
            continue
        value, default = getattr(settings, name), setting_default(name)
        changes[name] = type(default)(value) if type(default) in (bool, int) else value
    if settings.loss not in LOSS_NAMES:        # a deprecated loss, which build_loss still knows
        del changes["loss"]
    return TrainingRecipe(network=network, execution=ExecutionSettings(seed=seed)).replace(**changes)
