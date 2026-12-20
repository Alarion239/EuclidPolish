"""All settings of one training run, in one frozen object.

:class:`TrainingRecipe` groups the settings by what they change: the network, the loss, the penalties next
to it, the simulated observation, the scenes, the schedule and the execution. Every setting has one name,
which is also its key in the ``--member-spec`` JSON of ``scripts/train_ensemble.py``, and one check. The
recipe converts to the keyword arguments of :class:`~euclid_polish.model.Model`, to the ``origin.json`` of a
trained member and to plain dicts.

This module imports without TensorFlow.
"""

from __future__ import annotations

import dataclasses
import difflib
import math
import numbers
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Self

from euclid_polish.config import Config
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases
from euclid_polish.sky.observation.bright_stars import canonical_bright_star_recipe
from euclid_polish.training.loss_names import KNEE_LOSS_MODES, LOSS_NAMES

Scales = tuple[tuple[float, float, float, float], ...]

# What ``None`` stands for. The modules that use these values (training.isotropy, training.equivariance and
# training.models.output_knee) take them from here: they import TensorFlow, which this module must not.

#: Electrons per HR pixel. Knee of the stretch in which the isotropy penalty measures the error.
DEFAULT_ISOTROPY_KNEE_E = 0.01
#: ``(window, shortest period, longest period, weight)`` of every scale, in HR pixels. The weight of the 2 to
#: 3 px band gives it the same gradient per unit of anisotropy as the others.
DEFAULT_ISOTROPY_SCALES: Scales = ((64.0, 3.0, 21.0, 1.0), (64.0, 2.0, 3.0, 0.003), (128.0, 21.0, 42.0, 1.0))
#: Relative excess of one direction over its ring that costs nothing. It covers the scatter of the moving
#: average and the small bias of the isotropic expectation.
DEFAULT_ISOTROPY_TOLERANCE = 0.05
#: Fractions of the run at which the weight of the equivariance penalty leaves 0 and at which it is full.
DEFAULT_EQUIVARIANCE_RAMP = (0.2, 0.4)
#: ``(border of the crop, margin around blank input pixels)`` that the equivariance penalty does not charge,
#: LR pixels. A network that recorded no mask was trained without one.
DEFAULT_EQUIVARIANCE_MASK = (4, 4)
#: Name of the present form of the equivariance penalty in ``origin.json``.
EQUIVARIANCE_FORM = "pre_head_mse"
#: Electrons. Bounds of a new learned output knee.
LEARNED_KNEE_BOUNDS_E = (0.01, 1.0e4)

#: The scales of members whose ``origin.json`` has an isotropy penalty but no scales.
LEGACY_ISOTROPY_SCALES: Scales = ((64.0, 3.0, 21.0, 1.0),)

Check = Callable[[str, Any], Any]


# -- checks: each returns the value in its canonical type, or raises a ValueError that names the setting -- #

def _real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _between(low: float, high: float = math.inf, *, above: bool = False, unit: str = "") -> Check:
    """A number in ``[low, high]``, or ``(low, high]`` with ``above``."""
    if math.isinf(high):
        allowed = f"greater than {low:g}{unit}" if above else f"at least {low:g}{unit}"
    else:
        allowed = f"in {'(' if above else '['}{low:g}, {high:g}]{unit}"

    def check(name: str, value: Any) -> float:
        number = _real(name, value)
        if not low <= number <= high or (above and number == low):
            raise ValueError(f"{name} must be {allowed}, got {value!r}")
        return number
    return check


def _whole(low: int) -> Check:
    def check(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < low:
            raise ValueError(f"{name} must be a whole number of at least {low}, got {value!r}")
        return int(value)
    return check


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _one_of(options: Iterable[str]) -> Check:
    options = tuple(options)

    def check(name: str, value: Any) -> str:
        if value not in options:
            raise ValueError(f"{name} must be one of {options}, got {value!r}")
        return value
    return check


def _optional(check: Check) -> Check:
    return lambda name, value: None if value is None else check(name, value)


def _sequence(name: str, value: Any) -> tuple:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{name} must be a list, got {value!r}")
    return tuple(value)


def _positive_list(name: str, value: Any) -> tuple[float, ...]:
    numbers_ = tuple(_real(name, item) for item in _sequence(name, value))
    if not numbers_ or min(numbers_) <= 0:
        raise ValueError(f"{name} must be positive numbers, got {value!r}")
    return numbers_


def _knees(name: str, value: Any) -> tuple[float, ...]:
    knees = _positive_list(name, value)
    if len(knees) < 2 or len(set(knees)) != len(knees):
        raise ValueError(f"{name} needs at least two distinct positive knees, got {value!r}")
    return knees


def _steps(name: str, value: Any) -> tuple[int, ...]:
    return tuple(sorted({_whole(1)(name, step) for step in _sequence(name, value)}))


def _isotropy_scales(name: str, value: Any) -> Scales:
    scales = []
    for item in _sequence(name, value):
        numbers_ = tuple(_real(name, part) for part in _sequence(name, item))
        if len(numbers_) not in (3, 4):
            raise ValueError(f"{name} must hold (window, shortest, longest[, weight]) entries, got {item!r}")
        window, shortest, longest, weight = (*numbers_, 1.0)[:4]
        good_window = window >= 16 and window == int(window)
        if not (good_window and 2 <= shortest < longest <= window / 2 and weight > 0):
            raise ValueError(f"{name} entry {item!r} needs a whole window of at least 16 px, "
                             "2 <= shortest < longest <= window/2 and a positive weight")
        scales.append((window, shortest, longest, weight))
    if not scales:
        raise ValueError(f"{name} must hold at least one scale, got {value!r}")
    return tuple(scales)


def _ramp(name: str, value: Any) -> tuple[float, float]:
    ramp = tuple(_real(name, part) for part in _sequence(name, value))
    if len(ramp) != 2 or not 0 <= ramp[0] <= ramp[1] <= 1:
        raise ValueError(f"{name} must be two fractions 0 <= start <= full <= 1, got {value!r}")
    return ramp


def _mask(name: str, value: Any) -> tuple[int, int]:
    parts = _sequence(name, value)
    if len(parts) != 2:
        raise ValueError(f"{name} must be two whole numbers (border, blank margin), got {value!r}")
    border, margin = (_whole(0)(name, part) for part in parts)
    return border, margin


def _blank_pixels(name: str, value: Any) -> str:
    return _one_of((*blank_pixel_releases(), "off"))(name, value or "off")


def _nisp_artefacts(_name: str, value: Any) -> str:
    return nisp_artefacts.validate_mode(value)


def _bright_stars(_name: str, value: Any) -> str:
    return canonical_bright_star_recipe(value, default_cap=Config.TRAIN_INFIELD_BRIGHT_MAG_MIN)


_PROBABILITY = _between(0, 1)
_POSITIVE = _between(0, above=True)
_NON_NEGATIVE = _between(0)


def _setting(default: Any, check: Check) -> Any:
    """A dataclass field with a default and its check."""
    return field(default=default, metadata={"check": check})


def _close(name: str, known: Collection[str]) -> str:
    """``"; did you mean 'x'?"`` for the known names near ``name``, else the known names."""
    near = difflib.get_close_matches(name, list(known), n=3, cutoff=0.6)
    if near:
        return "; did you mean " + " or ".join(repr(item) for item in near) + "?"
    return f"; the known names are {sorted(known)}"


def _need(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class _Settings:
    """One group of settings: runs every field's check, then the rules between its fields."""

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, item.metadata["check"](item.name, getattr(self, item.name)))
        self._check_together()

    def _check_together(self) -> None:
        """Rules between settings of this group."""


@dataclass(frozen=True)
class NetworkSettings(_Settings):
    """The network and the stretch of its input and output.

    Electrons are stretched as ``asinh(x / knee)``.

    Parameters
    ----------
    num_res_blocks : int
        Residual blocks in the trunk.
    asinh_knee : float or None
        Electrons. The one knee of the input and the target. ``None``: 100 e- in every band.
    asinh_knees : tuple of float or None
        Electrons. Stretch the input at each of these knees and stack the copies as channels. Excludes
        ``asinh_knee``.
    output_knee : float or None
        Electrons; needs ``asinh_knees``. Return one image stretched at this knee, instead of one per knee.
        With ``learn_output_knee`` it is the starting value (``None``: 0.1).
    learn_output_knee : bool
        Make the output knee trainable, one value per band between 0.01 and 10000 e-. The network then returns
        electrons. Needs ``asinh_knees``.
    icnr : bool
        Start the upsampling layer as a nearest-neighbor resize, which has no checkerboard.
    """

    num_res_blocks: int = _setting(Config.DEFAULT_NUM_RES_BLOCKS, _whole(1))
    asinh_knee: float | None = _setting(None, _optional(_POSITIVE))
    asinh_knees: tuple[float, ...] | None = _setting(None, _optional(_knees))
    output_knee: float | None = _setting(None, _optional(_POSITIVE))
    learn_output_knee: bool = _setting(False, _flag)
    icnr: bool = _setting(False, _flag)

    def _check_together(self) -> None:
        _need(not (self.asinh_knee and self.asinh_knees),
              f"set asinh_knee (one knee) or asinh_knees (several), not both; got {self.asinh_knee!r} "
              f"and {self.asinh_knees!r}")
        for name in ("output_knee", "learn_output_knee"):
            _need(self.asinh_knees or not getattr(self, name),
                  f"{name}={getattr(self, name)!r} needs asinh_knees (a multi-knee member)")
        low, high = LEARNED_KNEE_BOUNDS_E
        _need(not self.learn_output_knee or self.output_knee is None or low < self.output_knee < high,
              f"a learned output knee must start inside ({low:g}, {high:g}) e-, "
              f"got output_knee={self.output_knee!r}")

    @property
    def single_image(self) -> bool:
        """bool : Whether a network that reads several knees returns one image."""
        return self.learn_output_knee or self.output_knee is not None


@dataclass(frozen=True)
class LossSettings(_Settings):
    """The reconstruction loss, on stretched images.

    Every setting but ``loss`` applies to a network with ``asinh_knees``.

    Parameters
    ----------
    loss : {"l1", "l2", "l3", "mse"}
        Mean absolute error, root mean square error, cubic root of the mean cube, or mean square error.
    knee_loss : {"plain", "balanced"}
        ``"plain"``: one loss over all channels. ``"balanced"``: the geometric mean of one loss per band and
        knee.
    loss_knees : tuple of float or None
        Electrons. The knees the output is scored at, among ``asinh_knees``. ``None``: all of them.
    loss_floor : float or None
        Floor inside the stretch of the loss, as a fraction of each band's noise per pixel. Detail below it
        earns nothing. ``None`` or 0: no floor. Needs a learned output knee.
    knee_tilt : float
        Knee ``k`` weighs ``k**knee_tilt`` in a balanced loss, so a negative tilt favors faint light. In
        [-2, 2]; 0: equal weights.
    loss_knee_weights : tuple of float or None
        One weight per scored knee of a balanced loss. ``None``: equal weights.
    lupton_loss : bool
        Score one Lupton asinh magnitude per band, softened at the band's noise, instead of the knees. Needs a
        learned output knee.
    """

    loss: str = _setting("l1", _one_of(LOSS_NAMES))
    knee_loss: str = _setting("plain", _one_of(KNEE_LOSS_MODES))
    loss_knees: tuple[float, ...] | None = _setting(None, _optional(_knees))
    loss_floor: float | None = _setting(None, _optional(_NON_NEGATIVE))
    knee_tilt: float = _setting(0.0, _between(-2, 2))
    loss_knee_weights: tuple[float, ...] | None = _setting(None, _optional(_positive_list))
    lupton_loss: bool = _setting(False, _flag)

    def _check_together(self) -> None:
        if self.loss_floor == 0:
            object.__setattr__(self, "loss_floor", None)
        for name in ("knee_tilt", "loss_knee_weights"):
            _need(self.knee_loss == "balanced" or not getattr(self, name),
                  f"{name}={getattr(self, name)!r} needs knee_loss='balanced', got {self.knee_loss!r}")
        replaced = [name for name in ("loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights")
                    if getattr(self, name)]
        _need(not (self.lupton_loss and replaced),
              f"lupton_loss replaces the knee grid: it excludes {', '.join(replaced)}")


@dataclass(frozen=True)
class PenaltySettings(_Settings):
    """Terms added to the loss. Each needs a learned output knee and images in electrons.

    The live forward model and any :class:`~euclid_polish.training.data.TrainingData` give electrons, stored
    records do not.

    Parameters
    ----------
    isotropy_penalty : float
        Weight of the residual-isotropy penalty: on average the error must not prefer a direction, as a
        pixel-axis grid does. 0: off.
    isotropy_knee : float or None
        Electrons. Knee of the stretch the error is measured in. ``None``: 0.01.
    isotropy_scales : tuple of (window, shortest, longest, weight) or None
        Window size and range of periods to judge, high-resolution pixels, and the weight of that range.
        ``None``: ``DEFAULT_ISOTROPY_SCALES``.
    isotropy_per_batch : bool
        Judge each batch alone instead of a moving average over recent batches.
    isotropy_tolerance : float or None
        Relative excess of error power in one direction that costs nothing. ``None``: 0.05.
    real_equivariance : float
        Weight of the real-sky penalty: the result for a flipped or rotated real crop must be the flipped or
        rotated result. 0: off.
    real_equivariance_tiles : str or None
        Path of a ``.npy`` file with the real crops, ``(N, S, S, C)`` float32 electrons.
    real_equivariance_batch : int or None
        Real crops per step. ``None``: ``batch_size``.
    real_equivariance_ramp : (float, float) or None
        Fractions of the run at which the weight leaves 0 and reaches its full value. ``None``: (0.2, 0.4).
    real_equivariance_mask : (int, int) or None
        Low-resolution pixels left out at the edge of a crop and around blank input pixels. ``None``: (4, 4).
    brightness_consistency : bool
        The result, observed again as Euclid would, must match the truth within the noise at several block
        sizes. Needs the live forward model, whose PSFs and noise it uses.
    """

    isotropy_penalty: float = _setting(0.0, _NON_NEGATIVE)
    isotropy_knee: float | None = _setting(None, _optional(_POSITIVE))
    isotropy_scales: Scales | None = _setting(None, _optional(_isotropy_scales))
    isotropy_per_batch: bool = _setting(False, _flag)
    isotropy_tolerance: float | None = _setting(None, _optional(_NON_NEGATIVE))
    real_equivariance: float = _setting(0.0, _NON_NEGATIVE)
    real_equivariance_tiles: str | None = _setting(None, _optional(lambda name, value: str(value)))
    real_equivariance_batch: int | None = _setting(None, _optional(_whole(1)))
    real_equivariance_ramp: tuple[float, float] | None = _setting(None, _optional(_ramp))
    real_equivariance_mask: tuple[int, int] | None = _setting(None, _optional(_mask))
    brightness_consistency: bool = _setting(False, _flag)

    def _check_together(self) -> None:
        for weight in ("isotropy_penalty", "real_equivariance"):
            prefix = weight.removesuffix("_penalty") + "_"
            for item in fields(self):
                value = getattr(self, item.name)
                # A tolerance of 0 is a choice, so 0 does not count as "not set" here.
                unset = value is None or value is False
                if item.name != weight and item.name.startswith(prefix) and not unset:
                    _need(getattr(self, weight), f"{item.name}={value!r} needs a positive {weight}")
        _need(not self.real_equivariance or self.real_equivariance_tiles,
              f"real_equivariance={self.real_equivariance:g} needs real_equivariance_tiles "
              "(a .npy of real LR tiles)")


@dataclass(frozen=True)
class ObservationSettings(_Settings):
    """The simulated observation of a scene.

    Every setting but ``noise_aug`` applies to the live forward model.

    Parameters
    ----------
    forward_onthefly : bool
        Observe every scene anew at each visit, instead of reading one stored observation of it.
    psf_subset : int or None
        Number of PSF clusters the run draws from, chosen by its seed. ``None``: 64.
    psf_warp_prob : float
        Share of exposures whose PSF is distorted by a smooth random field.
    psf_warp_alpha_max : float
        Largest amplitude of that field, high-resolution pixels.
    psf_warp_sigma : float
        Smoothing length of that field, high-resolution pixels.
    saturation_mask_prob : float
        Share of sources above full well that get a blank rectangular core. At most 0.5.
    noise_texture_jitter : bool
        Draw the number of dithered exposures per scene and band, so that no single noise texture is learned.
    noise_aug : float
        Extra Gaussian noise on the input, in units of the read noise. 0: off.
    nisp_artefacts : {"off", "real", "mask"}
        ``"real"``: paste artifacts cut from real NISP images and mask them as at inference. ``"mask"``: the
        mask alone.
    blank_pixels : str
        Blank the pixels that no exposure measured, at the rates of this Euclid release (``"dr1_light2"``,
        ``"q1"``, ...). ``"off"``: none.
    bright_stars : str
        Bright-star effects: ``"off"``, ``"on"`` or a comma list, see
        :func:`~euclid_polish.sky.observation.bright_stars.parse_bright_star_recipe`.
    """

    forward_onthefly: bool = _setting(False, _flag)
    psf_subset: int | None = _setting(None, _optional(_whole(1)))
    psf_warp_prob: float = _setting(Config.TRAIN_PSF_WARP_PROB, _PROBABILITY)
    psf_warp_alpha_max: float = _setting(Config.TRAIN_PSF_WARP_ALPHA_MAX, _NON_NEGATIVE)
    psf_warp_sigma: float = _setting(Config.TRAIN_PSF_WARP_SIGMA, _NON_NEGATIVE)
    saturation_mask_prob: float = _setting(Config.TRAIN_SATURATION_MASK_PROB,
                                           _between(0, Config.TRAIN_SATURATION_MASK_PROB_MAX))
    noise_texture_jitter: bool = _setting(False, _flag)
    noise_aug: float = _setting(0.0, _NON_NEGATIVE)
    nisp_artefacts: str = _setting(Config.TRAIN_NISP_ARTEFACTS, _nisp_artefacts)
    blank_pixels: str = _setting(Config.TRAIN_BLANK_PIXELS, _blank_pixels)
    bright_stars: str = _setting("off", _bright_stars)

    def _check_together(self) -> None:
        for name in ("noise_texture_jitter", "nisp_artefacts", "bright_stars"):
            value = getattr(self, name)
            _need(self.forward_onthefly or value in (False, "off"),
                  f"{name}={value!r} needs the live (on-the-fly) forward model: forward_onthefly")
        _need("trails" not in self.bright_stars.split(",") or self.blank_pixels != "off",
              f"bright_stars={self.bright_stars!r}: trails need blank_pixels (a release), got 'off'")


@dataclass(frozen=True)
class SceneSettings(_Settings):
    """The clean scenes: the crops, the target and the changes drawn at each visit.

    Parameters
    ----------
    crops_per_field : int
        Crops cut from one observed scene (live forward model).
    hr_crop_size : int
        Side of a crop, high-resolution pixels (live forward model).
    bootstrap : float or None
        Share of the scenes this run trains on, chosen by its seed. In (0, 1). ``None``: all.
    starless : bool
        ``True``: the target has no stars, so the network removes them. ``False``: the target keeps them.
    target_psf_fwhm_arcsec : float
        Arcseconds. FWHM of the Gaussian the target is smoothed with. 0: none.
    galaxy_blur_prob : float
        Share of visits in which the galaxies, not the stars, are smoothed. 0: off.
    galaxy_blur_fwhm_max : float
        Arcseconds. The FWHM of that smoothing is uniform between 0 and this value.
    galaxy_flux_scale_prob : float
        Share of visits in which the galaxies are brightened by a random factor, so that extended cores
        saturate. 0: off.
    smooth_light_prob : float
        Share of visits that get a piece of a large smooth galaxy, in target and input. 0: off.
    """

    crops_per_field: int = _setting(8, _whole(1))
    hr_crop_size: int = _setting(256, _whole(1))
    bootstrap: float | None = _setting(None, _optional(_PROBABILITY))
    starless: bool = _setting(False, _flag)
    target_psf_fwhm_arcsec: float = _setting(Config.TARGET_PSF_FWHM_ARCSEC,
                                             _between(0, Config.TARGET_PSF_FWHM_MAX_ARCSEC, unit=" arcsec"))
    galaxy_blur_prob: float = _setting(Config.TRAIN_GALAXY_BLUR_PROB, _PROBABILITY)
    galaxy_blur_fwhm_max: float = _setting(
        Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC,
        _between(0, Config.TARGET_PSF_FWHM_MAX_ARCSEC, above=True, unit=" arcsec"))
    galaxy_flux_scale_prob: float = _setting(Config.TRAIN_GALAXY_FLUX_SCALE_PROB, _PROBABILITY)
    smooth_light_prob: float = _setting(Config.TRAIN_SMOOTH_LIGHT_PROB, _PROBABILITY)

    def _check_together(self) -> None:
        if self.bootstrap in (0.0, 1.0):
            object.__setattr__(self, "bootstrap", None)


@dataclass(frozen=True)
class ScheduleSettings(_Settings):
    """How long and how fast to train.

    The learning rate rises linearly to ``lr_peak``, then falls along a cosine to ``lr_final`` at the last
    step.

    Parameters
    ----------
    steps : int
        Optimizer steps, counted from the start of the network.
    batch_size : int
        Crops per step.
    evaluate_every : int
        Steps between two validations. Checkpoints are saved only there.
    milestones : tuple of int
        Steps whose state is kept for good; multiples of ``evaluate_every``.
    lr_peak, lr_final : float
        Learning rate after the warmup and at the last step.
    lr_warmup_steps : int
        Steps of the warmup.
    plateau_lr_enabled : bool
        Cut the learning rate when validation stalls. It acts on the ``l1`` loss only, whose plateau is a
        solution without faint sources.
    plateau_lr_factor : float
        Factor of one cut, in (0, 1].
    plateau_lr_patience, plateau_lr_cooldown : int
        Steps without progress before a cut, and steps after a cut before the next.
    plateau_lr_min_delta, plateau_lr_min_delta_rel : float
        Progress is an improvement larger than both the absolute and the relative value.
    plateau_lr_min_lr : float
        Lowest learning rate a cut may reach.
    plateau_lr_metric : {"combined_loss", "psnr_stretched"}
        The validation metric that is watched.
    plateau_rollback_min_gap : float
        dB. A stall this far below the best PSNR restores the best checkpoint.
    plateau_lr_recovery : bool
        Undo one cut at each new best PSNR.
    """

    steps: int = _setting(Config.DEFAULT_TRAIN_STEPS, _whole(1))
    batch_size: int = _setting(4, _whole(1))
    evaluate_every: int = _setting(Config.DEFAULT_EVALUATE_EVERY, _whole(1))
    milestones: tuple[int, ...] = _setting((), _steps)
    lr_peak: float = _setting(Config.LR_PEAK, _POSITIVE)
    lr_final: float = _setting(Config.LR_FINAL, _NON_NEGATIVE)
    lr_warmup_steps: int = _setting(Config.LR_WARMUP_STEPS, _whole(0))
    plateau_lr_enabled: bool = _setting(Config.PLATEAU_LR_ENABLED, _flag)
    plateau_lr_factor: float = _setting(Config.PLATEAU_LR_FACTOR, _between(0, 1, above=True))
    plateau_lr_patience: int = _setting(Config.PLATEAU_LR_PATIENCE, _whole(0))
    plateau_lr_min_delta: float = _setting(Config.PLATEAU_LR_MIN_DELTA, _NON_NEGATIVE)
    plateau_lr_min_delta_rel: float = _setting(Config.PLATEAU_LR_MIN_DELTA_REL, _NON_NEGATIVE)
    plateau_lr_cooldown: int = _setting(Config.PLATEAU_LR_COOLDOWN, _whole(0))
    plateau_lr_min_lr: float = _setting(Config.PLATEAU_LR_MIN_LR, _NON_NEGATIVE)
    plateau_lr_metric: str = _setting(Config.PLATEAU_LR_METRIC, _one_of(("combined_loss", "psnr_stretched")))
    plateau_rollback_min_gap: float = _setting(Config.PLATEAU_ROLLBACK_MIN_GAP, _NON_NEGATIVE)
    plateau_lr_recovery: bool = _setting(Config.PLATEAU_LR_RECOVERY, _flag)

    def _check_together(self) -> None:
        bad = [step for step in self.milestones if step % self.evaluate_every]
        _need(not bad, f"milestones {bad} are not multiples of evaluate_every={self.evaluate_every}")


@dataclass(frozen=True)
class ExecutionSettings(_Settings):
    """How the steps are computed. Only ``seed`` changes what is learned.

    Parameters
    ----------
    seed : int or None
        Seed of the initial weights, the data order and the simulated observations. ``None``: a random one.
    deterministic : bool
        Use TensorFlow's deterministic operations, which are slower.
    xla : bool
        Compile the training step with XLA.
    bf16 : bool
        Run the residual blocks in bfloat16 while training. The weights and inference stay float32.
    steps_per_call : int
        Training steps per TensorFlow call.
    device_prefetch : bool
        Copy the next batch to the GPU ahead of time.
    """

    seed: int | None = _setting(None, _optional(_whole(0)))
    deterministic: bool = _setting(False, _flag)
    xla: bool = _setting(False, _flag)
    bf16: bool = _setting(False, _flag)
    steps_per_call: int = _setting(Config.TRAIN_STEPS_PER_CALL, _whole(1))
    device_prefetch: bool = _setting(Config.TRAIN_DEVICE_PREFETCH, _flag)


_GROUPS: dict[str, type[_Settings]] = {
    "network": NetworkSettings,
    "loss": LossSettings,
    "penalties": PenaltySettings,
    "observation": ObservationSettings,
    "scene": SceneSettings,
    "schedule": ScheduleSettings,
    "execution": ExecutionSettings,
}
#: Setting name -> name of its group.
_GROUP_OF = {item.name: group for group, cls in _GROUPS.items() for item in fields(cls)}

#: The settings that a ``--member-spec`` entry may hold; the others are set for the whole run.
MEMBER_SPEC_KEYS = tuple(
    name for name, group in _GROUP_OF.items()
    if group != "schedule" and name not in {"target_psf_fwhm_arcsec", "deterministic", "steps_per_call",
                                            "device_prefetch"})

# Settings that ``Model.train`` and ``MemberTrainSpec`` know under another name.
TRAIN_KEYWORDS = {"loss": "loss_norm", "lupton_loss": "lupton",
                  "target_psf_fwhm_arcsec": "target_fwhm_arcsec",
                  "xla": "jit_compile", "bf16": "mixed_precision"}
_ORIGIN_KEYS = {"steps": "target_steps", "loss": "loss_norm", "xla": "jit_compile", "bf16": "mixed_precision"}

#: Setting -> the setting that switches it on. While that one is off, the setting does nothing and is neither
#: passed to ``Model.train`` nor recorded.
SWITCHES = {
    "knee_loss": "asinh_knees", "loss_knees": "loss_knees", "loss_floor": "loss_floor",
    "knee_tilt": "knee_tilt", "loss_knee_weights": "loss_knee_weights", "lupton_loss": "lupton_loss",
    "noise_texture_jitter": "noise_texture_jitter", "nisp_artefacts": "nisp_artefacts",
    "blank_pixels": "forward_onthefly", "bright_stars": "forward_onthefly",
    "galaxy_blur_prob": "galaxy_blur_prob", "galaxy_blur_fwhm_max": "galaxy_blur_prob",
    "galaxy_flux_scale_prob": "galaxy_flux_scale_prob", "smooth_light_prob": "smooth_light_prob",
    "brightness_consistency": "brightness_consistency",
    **{item.name: switch for switch, prefix in (("isotropy_penalty", "isotropy_"),
                                                ("real_equivariance", "real_equivariance"))
       for item in fields(PenaltySettings) if item.name.startswith(prefix)},
}
#: Values of a switch that is off.
OFF = (None, False, 0, "off")

_STANDS_FOR = {
    "isotropy_knee": DEFAULT_ISOTROPY_KNEE_E, "isotropy_scales": DEFAULT_ISOTROPY_SCALES,
    "isotropy_tolerance": DEFAULT_ISOTROPY_TOLERANCE, "real_equivariance_ramp": DEFAULT_EQUIVARIANCE_RAMP,
    "real_equivariance_mask": DEFAULT_EQUIVARIANCE_MASK,
}

# ``origin.json``, in its order: what every member records, and what only a member that uses it records.
_ORIGIN_ALWAYS = (
    "seed", "steps", "num_res_blocks", "asinh_knee", "target_psf_fwhm_arcsec", "loss", "noise_aug",
    "bootstrap", "forward_onthefly", "batch_size", "psf_subset", "crops_per_field", "hr_crop_size",
    "psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob", "icnr", "starless",
    "xla", "bf16")
_ORIGIN_KNEES = ("asinh_knees", "knee_loss", "loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights",
                 "lupton_loss")
_ORIGIN_IF_USED = (
    "noise_texture_jitter", "galaxy_blur_prob", "galaxy_blur_fwhm_max", "galaxy_flux_scale_prob",
    "smooth_light_prob", "nisp_artefacts", "blank_pixels", "bright_stars", "brightness_consistency",
    "isotropy_penalty", "isotropy_knee", "isotropy_scales", "isotropy_per_batch", "isotropy_tolerance",
    "real_equivariance", "real_equivariance_tiles", "real_equivariance_batch", "real_equivariance_ramp",
    "real_equivariance_mask")
# Constants of the code that belong to a setting's record.
_ORIGIN_FACTS: dict[str, dict[str, Any]] = {
    "galaxy_flux_scale_prob": {"galaxy_flux_scale_range": Config.TRAIN_GALAXY_FLUX_SCALE_RANGE},
    "smooth_light_prob": {"smooth_light_re_arcsec": Config.TRAIN_SMOOTH_LIGHT_RE_ARCSEC,
                          "smooth_light_level_sigma": Config.TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA},
    "nisp_artefacts": {"nisp_artefacts_input_version": nisp_artefacts.INPUT_VERSION},
    "real_equivariance_ramp": {"real_equivariance_form": EQUIVARIANCE_FORM},
}

#: Settings of the schedule and the execution that ``origin.json`` records only for a run on a
#: :class:`~euclid_polish.training.data.TrainingData`. The file of a run of ``scripts/train_ensemble.py`` has
#: a fixed set of keys and leaves them out. A new setting belongs here or in one of the lists above.
UNRECORDED = (
    "evaluate_every", "milestones", "lr_peak", "lr_final", "lr_warmup_steps", "plateau_lr_enabled",
    "plateau_lr_factor", "plateau_lr_patience", "plateau_lr_min_delta", "plateau_lr_min_delta_rel",
    "plateau_lr_cooldown", "plateau_lr_min_lr", "plateau_lr_metric", "plateau_rollback_min_gap",
    "plateau_lr_recovery", "deterministic", "steps_per_call", "device_prefetch")


def _plain(value: Any) -> Any:
    """``value`` with every tuple turned into a list, as JSON has it."""
    return [_plain(item) for item in value] if isinstance(value, (tuple, list)) else value


def check_setting(name: str, value: Any) -> Any:
    """Return ``value`` in the type of the setting ``name``.

    Raises
    ------
    ValueError
        If there is no such setting, or if the value is not valid for it.
    """
    if name not in _GROUP_OF:
        raise ValueError(f"{name!r} is not a training setting{_close(name, _GROUP_OF)}")
    check = next(item.metadata["check"] for item in fields(_GROUPS[_GROUP_OF[name]]) if item.name == name)
    return check(name, value)


def recorded_settings(origin: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings that an ``origin.json`` records, name to value.

    Keys that are not settings, such as ``commit``, are ignored. A missing key mostly says nothing, but for
    these it says what the member was trained with: blank pixels, bright stars and NISP artifacts were off,
    the equivariance penalty was unmasked, and the isotropy penalty used :data:`LEGACY_ISOTROPY_SCALES`. A run
    on a :class:`~euclid_polish.training.data.TrainingData` records its observations under ``data``, not as
    settings, so there the first three say nothing either.

    Raises
    ------
    ValueError
        If a recorded value is not valid.
    """
    found = {name: origin[key] for name in (*_ORIGIN_ALWAYS, *_ORIGIN_KNEES, *_ORIGIN_IF_USED, *UNRECORDED)
             if origin.get(key := _ORIGIN_KEYS.get(name, name)) is not None}
    learned = origin.get("learned_output_knee")
    if learned:
        found.update(learn_output_knee=True, output_knee=learned.get("init_e"))
    elif origin.get("output_knee") is not None:
        found["output_knee"] = origin["output_knee"]
    if "data" not in origin:
        for name in ("blank_pixels", "bright_stars", "nisp_artefacts"):
            found.setdefault(name, "off")
    if found.get("isotropy_penalty"):
        found.setdefault("isotropy_scales", LEGACY_ISOTROPY_SCALES)
    if found.get("real_equivariance"):
        found.setdefault("real_equivariance_mask", (0, 0))
    return {name: check_setting(name, value) for name, value in found.items()}


@dataclass(frozen=True)
class TrainingRecipe:
    """All settings of one training run.

    The defaults are those of ``scripts/train_ensemble.py``, a plain starting point. Use :meth:`small` for a
    first run on a laptop and :meth:`production` for the settings behind the lab's model.

    Parameters
    ----------
    network : NetworkSettings
    loss : LossSettings
    penalties : PenaltySettings
    observation : ObservationSettings
    scene : SceneSettings
    schedule : ScheduleSettings
    execution : ExecutionSettings

    Raises
    ------
    ValueError
        If a setting is out of range, or if two settings do not fit together. The message names them.

    Notes
    -----
    :meth:`to_origin` leaves out the settings that :data:`UNRECORDED` lists; :meth:`to_dict` keeps all.

    Examples
    --------
    >>> recipe = TrainingRecipe().replace(loss="l2", num_res_blocks=16)
    >>> recipe.loss.loss, recipe.network.num_res_blocks
    ('l2', 16)
    >>> TrainingRecipe.from_dict(recipe.to_dict()) == recipe
    True
    """

    network: NetworkSettings = NetworkSettings()
    loss: LossSettings = LossSettings()
    penalties: PenaltySettings = PenaltySettings()
    observation: ObservationSettings = ObservationSettings()
    scene: SceneSettings = SceneSettings()
    schedule: ScheduleSettings = ScheduleSettings()
    execution: ExecutionSettings = ExecutionSettings()

    SETTINGS: ClassVar[tuple[str, ...]] = tuple(_GROUP_OF)
    UNRECORDED: ClassVar[tuple[str, ...]] = UNRECORDED

    def __post_init__(self) -> None:
        for name, cls in _GROUPS.items():
            _need(isinstance(getattr(self, name), cls),
                  f"{name} must be {cls.__name__}, got {type(getattr(self, name)).__name__}")
        self._check_loss()
        self._check_live()
        self._check_crops()

    # -- rules between groups -- #

    def _check_loss(self) -> None:
        knees, loss = self.network.asinh_knees, self.loss
        for name in ("loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights", "lupton_loss"):
            _need(knees or not getattr(loss, name),
                  f"{name}={getattr(loss, name)!r} needs asinh_knees (a multi-knee member)")
        for name in ("loss_floor", "lupton_loss"):
            _need(self.network.learn_output_knee or not getattr(loss, name),
                  f"{name}={getattr(loss, name)!r} needs a learned output knee (learn_output_knee)")
        if loss.loss_knees and loss.loss_knees != knees:
            _need(set(loss.loss_knees) <= set(knees),
                  f"loss_knees {loss.loss_knees} must be among the member's knees {knees}")
            _need(self.network.single_image,
                  f"loss_knees {loss.loss_knees} need a network with one output image: set output_knee or "
                  "learn_output_knee")
        if loss.loss_knee_weights:
            scored = loss.loss_knees or knees
            _need(len(loss.loss_knee_weights) == len(scored),
                  f"loss_knee_weights needs one weight per scored knee ({len(scored)}), "
                  f"got {len(loss.loss_knee_weights)}")

    def _check_live(self) -> None:
        for name in ("isotropy_penalty", "real_equivariance", "brightness_consistency"):
            _need(self.network.learn_output_knee or not getattr(self.penalties, name),
                  f"{name}={getattr(self.penalties, name)!r} needs a learned output knee (learn_output_knee)")
        _need(self.observation.forward_onthefly or not self.penalties.brightness_consistency,
              "brightness_consistency needs the live (on-the-fly) forward model: forward_onthefly")
        for name in ("galaxy_blur_prob", "galaxy_flux_scale_prob", "smooth_light_prob"):
            value = getattr(self.scene, name)
            _need(self.observation.forward_onthefly or not value,
                  f"{name}={value:g} needs the live (on-the-fly) forward model: forward_onthefly")

    def _check_crops(self) -> None:
        size, scale = self.scene.hr_crop_size, Config.DEFAULT_REBIN_FACTOR
        _need(size % scale == 0, f"hr_crop_size must be divisible by the scale {scale}, got {size}")
        if not self.observation.forward_onthefly:
            return      # the data decides the crop, and the run checks the penalties against that one
        if self.penalties.isotropy_penalty:
            windows = [int(item[0]) for item in self.penalties.isotropy_scales or DEFAULT_ISOTROPY_SCALES]
            _need(max(windows) <= size, f"isotropy_scales windows {windows} must fit hr_crop_size={size}")
        if self.penalties.real_equivariance:
            border = (self.penalties.real_equivariance_mask or DEFAULT_EQUIVARIANCE_MASK)[0]
            _need(2 * border < size // scale,
                  f"real_equivariance_mask border {border} leaves nothing of a {size // scale}-px crop")

    # -- flat access -- #

    def settings(self) -> dict[str, Any]:
        """Return every setting as one flat dict, name to value."""
        return {name: getattr(getattr(self, group), name) for name, group in _GROUP_OF.items()}

    def replace(self, **changes: Any) -> Self:
        """Return a copy with other settings.

        Parameters
        ----------
        **changes
            Setting names, whatever their group, or whole groups.

        Raises
        ------
        ValueError
            For a name that is no setting, or for settings that do not fit together.

        Examples
        --------
        >>> TrainingRecipe().replace(steps=5000, lr_warmup_steps=500).schedule.steps
        5000
        """
        groups: dict[str, Any] = {name: changes.pop(name) for name in _GROUPS
                                  if isinstance(changes.get(name), _Settings)}
        per_group: dict[str, dict[str, Any]] = {}
        for name, value in changes.items():
            if name not in _GROUP_OF:
                raise ValueError(f"{name!r} is not a training setting{_close(name, _GROUP_OF)}")
            per_group.setdefault(_GROUP_OF[name], {})[name] = value
        for group, values in per_group.items():
            groups[group] = dataclasses.replace(groups.get(group, getattr(self, group)), **values)
        return dataclasses.replace(self, **groups)

    # -- keywords of Model and Model.train -- #

    def _value(self, name: str) -> Any:
        return getattr(getattr(self, _GROUP_OF[name]), name)

    def _used(self, name: str) -> bool:
        """Whether the setting does anything, given the others."""
        return name not in SWITCHES or self._value(SWITCHES[name]) not in OFF

    def model_kwargs(self) -> dict[str, Any]:
        """Return the keyword arguments of :class:`~euclid_polish.model.Model`.

        Knees that are not set are left out, so that a resumed or forked network keeps its own.
        """
        kwargs: dict[str, Any] = {"num_res_blocks": self.network.num_res_blocks, "seed": self.execution.seed,
                                  "icnr": self.network.icnr}
        for name in ("asinh_knee", "asinh_knees", "output_knee", "learn_output_knee", "deterministic"):
            if self._value(name):
                kwargs[name] = self._value(name)
        return kwargs

    def train_kwargs(self) -> dict[str, Any]:
        """Return the keyword arguments of :meth:`Model.train <euclid_polish.model.Model.train>`.

        The paths of the data are not settings and have to be added. A setting that does nothing, such as
        the knee of a penalty that is off, is left out.
        """
        kwargs = {}
        for name, group in _GROUP_OF.items():
            if group == "network" or name in {"seed", "deterministic"} or not self._used(name):
                continue
            kwargs[TRAIN_KEYWORDS.get(name, name)] = self._value(name)
        if self.penalties.real_equivariance and self.penalties.real_equivariance_mask is None:
            kwargs["real_equivariance_mask"] = DEFAULT_EQUIVARIANCE_MASK
        return kwargs

    # -- plain dicts -- #

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return all settings as JSON types, one dict per group."""
        return {group: {item.name: _plain(self._value(item.name)) for item in fields(cls)}
                for group, cls in _GROUPS.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Mapping[str, Any]]) -> Self:
        """Build a recipe from :meth:`to_dict` output. Missing settings take their defaults.

        Raises
        ------
        ValueError
            For a group or a setting that does not exist, or an invalid value.
        """
        groups = {}
        for group, values in data.items():
            if group not in _GROUPS:
                raise ValueError(f"{group!r} is not a group of settings{_close(group, _GROUPS)}")
            known = [item.name for item in fields(_GROUPS[group])]
            for name in values:
                if name not in known:
                    raise ValueError(f"{name!r} is not a setting of {group!r}{_close(name, known)}")
            groups[group] = _GROUPS[group](**values)
        return cls(**groups)

    # -- origin.json -- #

    def to_origin(self, *, op: str = "add", forked_from: str | None = None,
                  learned_knee_bounds: tuple[float, float] = LEARNED_KNEE_BOUNDS_E) -> dict[str, Any]:
        """Return the content of ``origin.json``, in its fixed order.

        A setting that does nothing is left out; a ``None`` that stands for a default value is written as
        that value. ``created_at`` and ``commit`` are ``None`` until
        :func:`~euclid_polish.training.origin.write_origin` fills them in.

        Parameters
        ----------
        op : {"add", "fork"}
            Whether the network starts from scratch or from another one.
        forked_from : str, optional
            The source of a fork.
        learned_knee_bounds : (float, float)
            Electrons. Bounds of the learned output knee; a fork keeps those of its source.
        """
        origin: dict[str, Any] = {"op": op, "forked_from": forked_from}
        for name in _ORIGIN_ALWAYS:
            origin[_ORIGIN_KEYS.get(name, name)] = _plain(self._value(name))
        origin.update(created_at=None, commit=None)
        if self.observation.forward_onthefly:
            origin["noise_model"] = Config.NOISE_MODEL
        if self.network.asinh_knees:
            for name in _ORIGIN_KNEES:
                self._record(origin, name)
            if self.network.learn_output_knee:
                # Not under ``output_knee``: a reader that does not know the learned knee would take its
                # electrons for a stretched image. Without that key it fails instead.
                low, high = learned_knee_bounds
                origin["learned_output_knee"] = {"init_e": self.network.output_knee,
                                                 "min_e": low, "max_e": high}
            elif self.network.output_knee is not None:
                origin["output_knee"] = self.network.output_knee
        for name in _ORIGIN_IF_USED:
            self._record(origin, name)
        return origin

    def _record(self, origin: dict[str, Any], name: str) -> None:
        value = self._value(name)
        if value is None:
            value = _STANDS_FOR.get(name)
        if not self._used(name) or value is None or value is False:
            return
        origin[name] = _plain(value)
        for key, fact in _ORIGIN_FACTS.get(name, {}).items():
            origin[key] = _plain(fact)

    @classmethod
    def from_origin(cls, origin: Mapping[str, Any]) -> Self:
        """Build the recipe that an ``origin.json`` records.

        Settings the file does not record (:data:`UNRECORDED`, and those of older members) take their
        defaults, except where :func:`recorded_settings` knows better.

        Raises
        ------
        ValueError
            If a recorded value is not valid.
        """
        return cls().replace(**recorded_settings(origin))

    # -- --member-spec -- #

    def to_member_spec(self) -> dict[str, Any]:
        """Return the settings of :data:`MEMBER_SPEC_KEYS` as one ``--member-spec`` entry.

        The other settings hold for a whole run of the script, which takes them as flags. The script reads
        its JSON in :mod:`euclid_polish.training.members`, which also accepts the text forms of its flags.
        This method and :meth:`from_member_spec` are for callers that hold a recipe.
        """
        spec = {name: _plain(self._value(name)) for name in MEMBER_SPEC_KEYS}
        if spec["seed"] is None:
            del spec["seed"]
        return spec

    @classmethod
    def from_member_spec(cls, spec: Mapping[str, Any], *, base: TrainingRecipe | None = None) -> Self:
        """Apply one ``--member-spec`` entry to ``base``, the settings of the run (default: the defaults).

        ``scripts/train_ensemble.py`` does not use this, see :meth:`to_member_spec`.

        Raises
        ------
        ValueError
            For a key that a member spec may not hold, or an invalid value.
        """
        for name in spec:
            if name not in MEMBER_SPEC_KEYS:
                raise ValueError(f"{name!r} is not a member-spec key{_close(name, MEMBER_SPEC_KEYS)}")
        start = cls() if base is None else cls(**{group: getattr(base, group) for group in _GROUPS})
        return start.replace(**spec)

    # -- named recipes -- #

    @classmethod
    def small(cls, steps: int = 2_000) -> Self:
        """Return settings that train on a laptop CPU in minutes.

        Meant for a first run on :class:`~euclid_polish.sky.generation.sersic_scenes.SersicScenes`: a shallow
        network with one knee and an L2 loss. It needs no data files.

        Parameters
        ----------
        steps : int
            Optimizer steps.
        """
        steps = _whole(1)("steps", steps)
        return cls().replace(num_res_blocks=4, loss="l2", hr_crop_size=96, steps=steps,
                             evaluate_every=max(1, steps // 10), lr_peak=1e-3, lr_warmup_steps=steps // 20)

    @classmethod
    def production(cls, real_equivariance_tiles: str | None = None) -> Self:
        """Return the settings of the lab's production model.

        Running them takes a GPU for hours, the generated scene records (``clean_train`` and the validation
        records), the rotated PSF pools and the calibrated star prior. The model itself did not start from
        scratch: it continues a network that had trained for 15 million steps with the same settings,
        without blank pixels and without the equivariance penalty.

        Parameters
        ----------
        real_equivariance_tiles : str, optional
            Path of a ``.npy`` file with real Euclid crops, ``(N, S, S, 4)`` float32 electrons, for the
            real-sky equivariance penalty. The file is not distributed; without it the penalty is off.
        """
        recipe = cls().replace(
            num_res_blocks=16, asinh_knees=(1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4),
            learn_output_knee=True, output_knee=10.0,
            loss="l2", knee_loss="balanced", loss_floor=1.0,
            isotropy_penalty=0.5, isotropy_knee=0.01, isotropy_tolerance=0.05,
            isotropy_scales=tuple((128.0, shortest, longest, 1.0) for shortest, longest in
                                  ((2, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 64))),
            forward_onthefly=True, psf_subset=64,
            psf_warp_prob=1.0, psf_warp_alpha_max=5.0, psf_warp_sigma=3.0,
            saturation_mask_prob=0.5, blank_pixels="dr1",
            steps=900_000, batch_size=4, evaluate_every=5_000, xla=True, bf16=True)
        if real_equivariance_tiles is None:
            return recipe
        return recipe.replace(real_equivariance=0.3, real_equivariance_tiles=real_equivariance_tiles,
                              real_equivariance_batch=2, real_equivariance_ramp=(0.223333, 0.446667),
                              real_equivariance_mask=(4, 4))
