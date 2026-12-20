"""The training settings: one name, type, default and check for each.

The settings stand in groups by what they change: the network, the loss, the penalties next to it, the
simulated observation, the scenes, the schedule and the execution. ``TrainingRecipe`` of
:mod:`euclid_polish.training.recipe` puts the groups together and checks them against each other.

This module imports without TensorFlow.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import Field, dataclass, field, fields
from types import NoneType, UnionType
from typing import Any, get_args, get_origin, get_type_hints

from euclid_polish.config import Config
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases
from euclid_polish.sky.observation.nisp_artefacts import MODES
from euclid_polish.training.loss_names import KNEE_LOSS_MODES, LOSS_NAMES
from euclid_polish.training.setting_checks import (
    NON_NEGATIVE,
    POSITIVE,
    PROBABILITY,
    Check,
    Scales,
    artefact_mode,
    between,
    blank_pixel_release,
    bright_star_recipe,
    close_names,
    distinct_knees,
    flag,
    fraction_pair,
    need,
    one_of,
    optional,
    period_scales,
    pixel_pair,
    positive_list,
    step_list,
    whole,
)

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


def _setting(default: Any, check: Check) -> Any:
    """A dataclass field with a default and its check."""
    return field(default=default, metadata={"check": check})


def _choice(default: str, choices: Iterable[str], check: Check | None = None) -> Any:
    """The field of a setting that is one of a few words; ``check`` is for one that takes other spellings."""
    choices = tuple(choices)
    return field(default=default, metadata={"check": check or one_of(choices), "choices": choices})


@dataclass(frozen=True)
class Settings:
    """One group of settings: runs every field's check, then the rules between its fields."""

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, item.metadata["check"](item.name, getattr(self, item.name)))
        self._check_together()

    def _check_together(self) -> None:
        """Rules between settings of this group."""


@dataclass(frozen=True)
class NetworkSettings(Settings):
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

    num_res_blocks: int = _setting(Config.DEFAULT_NUM_RES_BLOCKS, whole(1))
    asinh_knee: float | None = _setting(None, optional(POSITIVE))
    asinh_knees: tuple[float, ...] | None = _setting(None, optional(distinct_knees))
    output_knee: float | None = _setting(None, optional(POSITIVE))
    learn_output_knee: bool = _setting(False, flag)
    icnr: bool = _setting(False, flag)

    def _check_together(self) -> None:
        need(not (self.asinh_knee and self.asinh_knees),
              f"set asinh_knee (one knee) or asinh_knees (several), not both; got {self.asinh_knee!r} "
              f"and {self.asinh_knees!r}")
        for name in ("output_knee", "learn_output_knee"):
            need(self.asinh_knees or not getattr(self, name),
                  f"{name}={getattr(self, name)!r} needs asinh_knees (a multi-knee member)")
        low, high = LEARNED_KNEE_BOUNDS_E
        need(not self.learn_output_knee or self.output_knee is None or low < self.output_knee < high,
              f"a learned output knee must start inside ({low:g}, {high:g}) e-, "
              f"got output_knee={self.output_knee!r}")

    @property
    def single_image(self) -> bool:
        """bool : Whether a network that reads several knees returns one image."""
        return self.learn_output_knee or self.output_knee is not None


@dataclass(frozen=True)
class LossSettings(Settings):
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

    loss: str = _choice("l1", LOSS_NAMES)
    knee_loss: str = _choice("plain", KNEE_LOSS_MODES)
    loss_knees: tuple[float, ...] | None = _setting(None, optional(distinct_knees))
    loss_floor: float | None = _setting(None, optional(NON_NEGATIVE))
    knee_tilt: float = _setting(0.0, between(-2, 2))
    loss_knee_weights: tuple[float, ...] | None = _setting(None, optional(positive_list))
    lupton_loss: bool = _setting(False, flag)

    def _check_together(self) -> None:
        if self.loss_floor == 0:
            object.__setattr__(self, "loss_floor", None)
        for name in ("knee_tilt", "loss_knee_weights"):
            need(self.knee_loss == "balanced" or not getattr(self, name),
                  f"{name}={getattr(self, name)!r} needs knee_loss='balanced', got {self.knee_loss!r}")
        replaced = [name for name in ("loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights")
                    if getattr(self, name)]
        need(not (self.lupton_loss and replaced),
              f"lupton_loss replaces the knee grid: it excludes {', '.join(replaced)}")


@dataclass(frozen=True)
class PenaltySettings(Settings):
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

    isotropy_penalty: float = _setting(0.0, NON_NEGATIVE)
    isotropy_knee: float | None = _setting(None, optional(POSITIVE))
    isotropy_scales: Scales | None = _setting(None, optional(period_scales))
    isotropy_per_batch: bool = _setting(False, flag)
    isotropy_tolerance: float | None = _setting(None, optional(NON_NEGATIVE))
    real_equivariance: float = _setting(0.0, NON_NEGATIVE)
    real_equivariance_tiles: str | None = _setting(None, optional(lambda name, value: str(value)))
    real_equivariance_batch: int | None = _setting(None, optional(whole(1)))
    real_equivariance_ramp: tuple[float, float] | None = _setting(None, optional(fraction_pair))
    real_equivariance_mask: tuple[int, int] | None = _setting(None, optional(pixel_pair))
    brightness_consistency: bool = _setting(False, flag)

    def _check_together(self) -> None:
        for weight in ("isotropy_penalty", "real_equivariance"):
            prefix = weight.removesuffix("_penalty") + "_"
            for item in fields(self):
                value = getattr(self, item.name)
                # A tolerance of 0 is a choice, so 0 does not count as "not set" here.
                unset = value is None or value is False
                if item.name != weight and item.name.startswith(prefix) and not unset:
                    need(getattr(self, weight), f"{item.name}={value!r} needs a positive {weight}")
        need(not self.real_equivariance or self.real_equivariance_tiles,
              f"real_equivariance={self.real_equivariance:g} needs real_equivariance_tiles "
              "(a .npy of real LR tiles)")


@dataclass(frozen=True)
class ObservationSettings(Settings):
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
        :func:`~euclid_polish.sky.observation.bright_star_recipe.parse_bright_star_recipe`.
    """

    forward_onthefly: bool = _setting(False, flag)
    psf_subset: int | None = _setting(None, optional(whole(1)))
    psf_warp_prob: float = _setting(Config.TRAIN_PSF_WARP_PROB, PROBABILITY)
    psf_warp_alpha_max: float = _setting(Config.TRAIN_PSF_WARP_ALPHA_MAX, NON_NEGATIVE)
    psf_warp_sigma: float = _setting(Config.TRAIN_PSF_WARP_SIGMA, NON_NEGATIVE)
    saturation_mask_prob: float = _setting(Config.TRAIN_SATURATION_MASK_PROB,
                                           between(0, Config.TRAIN_SATURATION_MASK_PROB_MAX))
    noise_texture_jitter: bool = _setting(False, flag)
    noise_aug: float = _setting(0.0, NON_NEGATIVE)
    nisp_artefacts: str = _choice(Config.TRAIN_NISP_ARTEFACTS, MODES, artefact_mode)
    blank_pixels: str = _choice(Config.TRAIN_BLANK_PIXELS, (*blank_pixel_releases(), "off"),
                                blank_pixel_release)
    bright_stars: str = _setting("off", bright_star_recipe)

    def _check_together(self) -> None:
        for name in ("noise_texture_jitter", "nisp_artefacts", "bright_stars"):
            value = getattr(self, name)
            need(self.forward_onthefly or value in (False, "off"),
                  f"{name}={value!r} needs the live (on-the-fly) forward model: forward_onthefly")
        need("trails" not in self.bright_stars.split(",") or self.blank_pixels != "off",
              f"bright_stars={self.bright_stars!r}: trails need blank_pixels (a release), got 'off'")


@dataclass(frozen=True)
class SceneSettings(Settings):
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

    crops_per_field: int = _setting(8, whole(1))
    hr_crop_size: int = _setting(256, whole(1))
    bootstrap: float | None = _setting(None, optional(PROBABILITY))
    starless: bool = _setting(False, flag)
    target_psf_fwhm_arcsec: float = _setting(Config.TARGET_PSF_FWHM_ARCSEC,
                                             between(0, Config.TARGET_PSF_FWHM_MAX_ARCSEC, unit=" arcsec"))
    galaxy_blur_prob: float = _setting(Config.TRAIN_GALAXY_BLUR_PROB, PROBABILITY)
    galaxy_blur_fwhm_max: float = _setting(
        Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC,
        between(0, Config.TARGET_PSF_FWHM_MAX_ARCSEC, above=True, unit=" arcsec"))
    galaxy_flux_scale_prob: float = _setting(Config.TRAIN_GALAXY_FLUX_SCALE_PROB, PROBABILITY)
    smooth_light_prob: float = _setting(Config.TRAIN_SMOOTH_LIGHT_PROB, PROBABILITY)

    def _check_together(self) -> None:
        if self.bootstrap in (0.0, 1.0):
            object.__setattr__(self, "bootstrap", None)


@dataclass(frozen=True)
class ScheduleSettings(Settings):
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
        Lowest learning rate of every step, with or without cuts. An ``lr_final`` below it is not reached.
    plateau_lr_metric : {"combined_loss", "psnr_stretched"}
        The validation metric that is watched.
    plateau_rollback_min_gap : float
        dB. A stall this far below the best PSNR restores the best checkpoint.
    plateau_lr_recovery : bool
        Undo one cut at each new best PSNR.
    """

    steps: int = _setting(Config.DEFAULT_TRAIN_STEPS, whole(1))
    batch_size: int = _setting(4, whole(1))
    evaluate_every: int = _setting(Config.DEFAULT_EVALUATE_EVERY, whole(1))
    milestones: tuple[int, ...] = _setting((), step_list)
    lr_peak: float = _setting(Config.LR_PEAK, POSITIVE)
    lr_final: float = _setting(Config.LR_FINAL, NON_NEGATIVE)
    lr_warmup_steps: int = _setting(Config.LR_WARMUP_STEPS, whole(0))
    plateau_lr_enabled: bool = _setting(Config.PLATEAU_LR_ENABLED, flag)
    plateau_lr_factor: float = _setting(Config.PLATEAU_LR_FACTOR, between(0, 1, above=True))
    plateau_lr_patience: int = _setting(Config.PLATEAU_LR_PATIENCE, whole(0))
    plateau_lr_min_delta: float = _setting(Config.PLATEAU_LR_MIN_DELTA, NON_NEGATIVE)
    plateau_lr_min_delta_rel: float = _setting(Config.PLATEAU_LR_MIN_DELTA_REL, NON_NEGATIVE)
    plateau_lr_cooldown: int = _setting(Config.PLATEAU_LR_COOLDOWN, whole(0))
    plateau_lr_min_lr: float = _setting(Config.PLATEAU_LR_MIN_LR, NON_NEGATIVE)
    plateau_lr_metric: str = _choice(Config.PLATEAU_LR_METRIC, ("combined_loss", "psnr_stretched"))
    plateau_rollback_min_gap: float = _setting(Config.PLATEAU_ROLLBACK_MIN_GAP, NON_NEGATIVE)
    plateau_lr_recovery: bool = _setting(Config.PLATEAU_LR_RECOVERY, flag)

    def _check_together(self) -> None:
        bad = [step for step in self.milestones if step % self.evaluate_every]
        need(not bad, f"milestones {bad} are not multiples of evaluate_every={self.evaluate_every}")


@dataclass(frozen=True)
class ExecutionSettings(Settings):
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

    seed: int | None = _setting(None, optional(whole(0)))
    deterministic: bool = _setting(False, flag)
    xla: bool = _setting(False, flag)
    bf16: bool = _setting(False, flag)
    steps_per_call: int = _setting(Config.TRAIN_STEPS_PER_CALL, whole(1))
    device_prefetch: bool = _setting(Config.TRAIN_DEVICE_PREFETCH, flag)


GROUPS: dict[str, type[Settings]] = {
    "network": NetworkSettings,
    "loss": LossSettings,
    "penalties": PenaltySettings,
    "observation": ObservationSettings,
    "scene": SceneSettings,
    "schedule": ScheduleSettings,
    "execution": ExecutionSettings,
}
#: Setting name -> name of its group.
GROUP_OF = {item.name: group for group, cls in GROUPS.items() for item in fields(cls)}


def _field_of(name: str) -> Field[Any]:
    """The dataclass field of a setting; a ``ValueError`` if there is no such setting."""
    if name not in GROUP_OF:
        raise ValueError(f"{name!r} is not a training setting{close_names(name, GROUP_OF)}")
    return next(item for item in fields(GROUPS[GROUP_OF[name]]) if item.name == name)


def setting_default(name: str) -> Any:
    """Return the default of the setting ``name``."""
    return _field_of(name).default


def setting_choices(name: str) -> tuple[str, ...] | None:
    """Return the words that the setting ``name`` can be, ``None`` if it is not a choice of words."""
    return _field_of(name).metadata.get("choices")


def setting_type(name: str) -> type:
    """Return the type of the setting ``name`` when it is set: bool, int, float, str or tuple."""
    hint = get_type_hints(GROUPS[GROUP_OF[_field_of(name).name]])[name]
    if isinstance(hint, UnionType):
        hint = next(part for part in get_args(hint) if part is not NoneType)
    return get_origin(hint) or hint


def check_setting(name: str, value: Any) -> Any:
    """Return ``value`` in the type of the setting ``name``.

    Raises
    ------
    ValueError
        If there is no such setting, or if the value is not valid for it.
    """
    return _field_of(name).metadata["check"](name, value)
