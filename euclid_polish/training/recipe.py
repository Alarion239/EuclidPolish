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
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Self

from euclid_polish.config import Config
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.training.setting_checks import close_names, need, whole
from euclid_polish.training.settings import (
    DEFAULT_EQUIVARIANCE_MASK,
    DEFAULT_EQUIVARIANCE_RAMP,
    DEFAULT_ISOTROPY_KNEE_E,
    DEFAULT_ISOTROPY_SCALES,
    DEFAULT_ISOTROPY_TOLERANCE,
    EQUIVARIANCE_FORM,
    GROUP_OF,
    GROUPS,
    LEARNED_KNEE_BOUNDS_E,
    LEGACY_ISOTROPY_SCALES,
    ExecutionSettings,
    LossSettings,
    NetworkSettings,
    ObservationSettings,
    PenaltySettings,
    SceneSettings,
    ScheduleSettings,
    Settings,
    check_setting,
)

#: The settings that a ``--member-spec`` entry may hold; the others are set for the whole run.
MEMBER_SPEC_KEYS = tuple(
    name for name, group in GROUP_OF.items()
    if group != "schedule" and name not in {"target_psf_fwhm_arcsec", "deterministic", "steps_per_call",
                                            "device_prefetch"})

# The settings with a second name: the keyword of ``Model.train``, and the key in ``origin.json``.
_OTHER_NAMES = {
    "steps": ("steps", "target_steps"),
    "loss": ("loss_norm", "loss_norm"),
    "lupton_loss": ("lupton", "lupton_loss"),
    "target_psf_fwhm_arcsec": ("target_fwhm_arcsec", "target_psf_fwhm_arcsec"),
    "xla": ("jit_compile", "jit_compile"),
    "bf16": ("mixed_precision", "mixed_precision"),
}


def train_keyword(name: str) -> str:
    """Return the keyword of :meth:`Model.train <euclid_polish.model.Model.train>` for a setting."""
    return _OTHER_NAMES[name][0] if name in _OTHER_NAMES else name


def _origin_key(name: str) -> str:
    return _OTHER_NAMES[name][1] if name in _OTHER_NAMES else name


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
             if origin.get(key := _origin_key(name)) is not None}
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

    SETTINGS: ClassVar[tuple[str, ...]] = tuple(GROUP_OF)
    UNRECORDED: ClassVar[tuple[str, ...]] = UNRECORDED

    def __post_init__(self) -> None:
        for name, cls in GROUPS.items():
            need(isinstance(getattr(self, name), cls),
                  f"{name} must be {cls.__name__}, got {type(getattr(self, name)).__name__}")
        self._check_loss()
        self._check_live()
        self._check_crops()

    # -- rules between groups -- #

    def _check_loss(self) -> None:
        knees, loss = self.network.asinh_knees or (), self.loss
        for name in ("loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights", "lupton_loss"):
            need(knees or not getattr(loss, name),
                  f"{name}={getattr(loss, name)!r} needs asinh_knees (a multi-knee member)")
        for name in ("loss_floor", "lupton_loss"):
            need(self.network.learn_output_knee or not getattr(loss, name),
                  f"{name}={getattr(loss, name)!r} needs a learned output knee (learn_output_knee)")
        if loss.loss_knees and loss.loss_knees != knees:
            need(set(loss.loss_knees) <= set(knees),
                  f"loss_knees {loss.loss_knees} must be among the member's knees {knees}")
            need(self.network.single_image,
                  f"loss_knees {loss.loss_knees} need a network with one output image: set output_knee or "
                  "learn_output_knee")
        if loss.loss_knee_weights:
            scored = loss.loss_knees or knees
            need(len(loss.loss_knee_weights) == len(scored),
                  f"loss_knee_weights needs one weight per scored knee ({len(scored)}), "
                  f"got {len(loss.loss_knee_weights)}")

    def _check_live(self) -> None:
        for name in ("isotropy_penalty", "real_equivariance", "brightness_consistency"):
            need(self.network.learn_output_knee or not getattr(self.penalties, name),
                  f"{name}={getattr(self.penalties, name)!r} needs a learned output knee (learn_output_knee)")
        need(self.observation.forward_onthefly or not self.penalties.brightness_consistency,
              "brightness_consistency needs the live (on-the-fly) forward model: forward_onthefly")
        for name in ("galaxy_blur_prob", "galaxy_flux_scale_prob", "smooth_light_prob"):
            value = getattr(self.scene, name)
            need(self.observation.forward_onthefly or not value,
                  f"{name}={value:g} needs the live (on-the-fly) forward model: forward_onthefly")

    def _check_crops(self) -> None:
        size, scale = self.scene.hr_crop_size, Config.DEFAULT_REBIN_FACTOR
        need(size % scale == 0, f"hr_crop_size must be divisible by the scale {scale}, got {size}")
        if not self.observation.forward_onthefly:
            return      # the data decides the crop, and the run checks the penalties against that one
        if self.penalties.isotropy_penalty:
            windows = [int(item[0]) for item in self.penalties.isotropy_scales or DEFAULT_ISOTROPY_SCALES]
            need(max(windows) <= size, f"isotropy_scales windows {windows} must fit hr_crop_size={size}")
        if self.penalties.real_equivariance:
            border = (self.penalties.real_equivariance_mask or DEFAULT_EQUIVARIANCE_MASK)[0]
            need(2 * border < size // scale,
                  f"real_equivariance_mask border {border} leaves nothing of a {size // scale}-px crop")

    # -- flat access -- #

    def settings(self) -> dict[str, Any]:
        """Return every setting as one flat dict, name to value."""
        return {name: getattr(getattr(self, group), name) for name, group in GROUP_OF.items()}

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
        groups: dict[str, Any] = {name: changes.pop(name) for name in GROUPS
                                  if isinstance(changes.get(name), Settings)}
        per_group: dict[str, dict[str, Any]] = {}
        for name, value in changes.items():
            if name not in GROUP_OF:
                raise ValueError(f"{name!r} is not a training setting{close_names(name, GROUP_OF)}")
            per_group.setdefault(GROUP_OF[name], {})[name] = value
        for group, values in per_group.items():
            groups[group] = dataclasses.replace(groups.get(group, getattr(self, group)), **values)
        return dataclasses.replace(self, **groups)

    # -- keywords of Model and Model.train -- #

    def _value(self, name: str) -> Any:
        return getattr(getattr(self, GROUP_OF[name]), name)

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
        for name, group in GROUP_OF.items():
            if group == "network" or name in {"seed", "deterministic"} or not self._used(name):
                continue
            kwargs[train_keyword(name)] = self._value(name)
        if self.penalties.real_equivariance and self.penalties.real_equivariance_mask is None:
            kwargs["real_equivariance_mask"] = DEFAULT_EQUIVARIANCE_MASK
        return kwargs

    # -- plain dicts -- #

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return all settings as JSON types, one dict per group."""
        return {group: {item.name: _plain(self._value(item.name)) for item in fields(cls)}
                for group, cls in GROUPS.items()}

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
            if group not in GROUPS:
                raise ValueError(f"{group!r} is not a group of settings{close_names(group, GROUPS)}")
            known = [item.name for item in fields(GROUPS[group])]
            for name in values:
                if name not in known:
                    raise ValueError(f"{name!r} is not a setting of {group!r}{close_names(name, known)}")
            groups[group] = GROUPS[group](**values)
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
            origin[_origin_key(name)] = _plain(self._value(name))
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
                raise ValueError(f"{name!r} is not a member-spec key{close_names(name, MEMBER_SPEC_KEYS)}")
        start = cls() if base is None else cls(**{group: getattr(base, group) for group in GROUPS})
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
        steps = whole(1)("steps", steps)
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
