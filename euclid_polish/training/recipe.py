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

from euclid_polish import _training_defaults as defaults
from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation.noise import NOISE_MODEL
from euclid_polish.training.kinds import EUCLID_POLISH, RETIRED, loss_for, network_kind, without_retired
from euclid_polish.training.setting_checks import Whole, close_names, need
from euclid_polish.training.settings import (
    DEFAULT_EQUIVARIANCE_MASK,
    DEFAULT_ISOTROPY_KNEE_E,
    DEFAULT_ISOTROPY_TOLERANCE,
    DEFAULT_PSF_SUBSET,
    FACTS,
    GROUP_OF,
    GROUPS,
    LEARNED_KNEE_BOUNDS_E,
    OFF,
    REAL_GRID_WINDOW_PX,
    TEACHER_PATCH_PX,
    ExecutionSettings,
    LossSettings,
    NetworkSettings,
    ObservationSettings,
    PenaltySettings,
    Recorded,
    SceneSettings,
    ScheduleSettings,
    Settings,
    check_real_grid_scale,
    check_setting,
)
from euclid_polish.training.target_blur import check_star_blur

#: The settings that :class:`~euclid_polish.model.Model` takes; ``Model.train`` takes all others.
MODEL_SETTINGS = (*(name for name, group in GROUP_OF.items() if group == "network"), "seed", "deterministic")

#: Optimizer steps of EuclidPOLISH: a run of 3 000 000 steps and the 1 000 000 that added smooth light to it,
#: which are what its settings were found with (docs/decisions/training.md#the-euclidpolish-recipe).
ONE_SHOT_STEPS = 4_000_000
#: ``(window, shortest period, longest period, weight)`` in HR pixels of the isotropy penalty of EuclidPOLISH.
_ISOTROPY_SCALES = tuple((128.0, shortest, longest, 1.0) for shortest, longest in
                         ((2, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 64)))

#: Settings of the schedule and the execution that hold for every member of a run of
#: ``scripts/train_ensemble.py``. The ``origin.json`` files that runs of the script wrote before 21 December
#: 2026 do not record them.
UNRECORDED = tuple(name for name, facts in FACTS.items() if facts.recorded is Recorded.RUN_WIDE)

#: The order of the keys in ``origin.json``. A key that is not listed, such as that of a new setting, comes
#: after them.
_ORIGIN_ORDER = (
    "op", "forked_from", "seed", "target_steps", "num_res_blocks", "asinh_knee", "target_psf_fwhm_arcsec",
    "loss_norm", "noise_aug", "bootstrap", "forward_onthefly", "batch_size", "psf_subset", "crops_per_field",
    "hr_crop_size", "psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob", "icnr",
    "starless", "jit_compile", "mixed_precision", "created_at", "commit", "one_shot", "noise_model",
    "asinh_knees", "knee_loss", "loss_floor", "scored_knees", "learned_output_knee", "noise_texture_jitter",
    "galaxy_blur_prob", "galaxy_blur_fwhm_max", "galaxy_flux_scale_prob", "galaxy_flux_scale_range",
    "smooth_light_prob", "smooth_light_re_arcsec", "smooth_light_level_sigma",
    "nisp_artefacts", "nisp_artefacts_input_version",
    "blank_pixels", "bright_stars", "isotropy_penalty", "isotropy_knee", "isotropy_scales",
    "isotropy_tolerance", "real_equivariance", "real_equivariance_tiles", "real_equivariance_batch",
    "real_equivariance_ramp", "real_equivariance_form", "real_equivariance_mask", "real_equivariance_every",
    "optimizer", "real_grid", "real_equivariance_target", "real_equivariance_artefacts")


def _plain(value: Any) -> Any:
    """``value`` with every tuple turned into a list, as JSON has it."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return [_plain(item) for item in value] if isinstance(value, (tuple, list)) else value


def recorded_settings(origin: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings that an ``origin.json`` records, name to value.

    Keys that are not settings, such as ``commit``, are ignored. A missing key mostly says nothing, but for
    some settings that a continued member keeps it says what the member was trained with (``absent`` of
    :class:`Facts <euclid_polish.training.settings.Facts>`): it had no blank pixels, for example. A run on a
    :class:`~euclid_polish.training.data.TrainingData` records its observations under ``data``, not as
    settings, so there a missing key always says nothing.

    Raises
    ------
    RetiredError
        If the member was trained with a network, a loss or a setting that is gone.
    ValueError
        If a recorded value is not valid.
    """
    if origin.get("asinh_knees"):
        # A network with several knees that does not say how it combined them took a plain mean.
        origin = {"knee_loss": "plain", **origin}
    origin = without_retired(origin, knees=origin.get("asinh_knees"))
    found = {name: origin[facts.origin_key] for name, facts in FACTS.items()
             if facts.recorded is not Recorded.IN_OUTPUT_KNEE and origin.get(facts.origin_key) is not None}
    learned = origin.get("learned_output_knee")
    if learned:
        found.update(learn_output_knee=True, output_knee=learned.get("init_e"))
    if "data" not in origin:
        for name, facts in FACTS.items():
            if facts.kept and facts.absent is not None and (facts.absent in OFF or found.get(facts.switch)):
                found.setdefault(name, facts.absent)
    network_kind(len(found.get("asinh_knees", ())) or 1, learned_output_knee=bool(learned))
    return {name: check_setting(name, value) for name, value in found.items()}


def run_wide_settings(origin: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings of a whole run (:data:`UNRECORDED`) that an ``origin.json`` gives, name to value.

    A file that lacks one was written before runs recorded it, and gives its ``absent`` value (:class:`Facts
    <euclid_polish.training.settings.Facts>`): what continuing such a member has used, whatever today's
    default is.

    Raises
    ------
    ValueError
        If a recorded value is not valid.
    """
    return {name: check_setting(name, origin.get(FACTS[name].origin_key, FACTS[name].absent))
            for name in UNRECORDED}


@dataclass(frozen=True)
class TrainingRecipe:
    """All settings of one training run.

    There are two models: :meth:`polish` gives the settings of POLISH and :meth:`euclid_polish` those of
    EuclidPOLISH. Each is one-shot: the network trains from random weights in one run, and no setting is
    changed on the way. Use :meth:`small` for a first run on a laptop. The defaults are those of
    ``scripts/train_ensemble.py``: POLISH for the steps and batch size of the lab's latest runs.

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
        self._check_kind()
        self._check_live()
        self._check_crops()

    # -- rules between groups -- #

    def _check_kind(self) -> None:
        kind = self.network.kind
        loss_for(kind, self.loss.loss)
        for name in ("loss_floor", "scored_knees", "isotropy_penalty", "real_equivariance"):
            need(kind == EUCLID_POLISH or not self._value(name),
                  f"{name}={self._value(name)!r} needs a learned output knee (learn_output_knee)")
        need(self.loss.loss_floor or not self.loss.scored_knees,
             f"scored_knees={self.loss.scored_knees!r} needs a noise floor of the loss (loss_floor)")

    def _check_live(self) -> None:
        for name in ("galaxy_blur_prob", "galaxy_flux_scale_prob", "smooth_light_prob"):
            value = getattr(self.scene, name)
            need(self.observation.forward_onthefly or not value,
                  f"{name}={value:g} needs the live (on-the-fly) forward model: forward_onthefly")
        check_star_blur(self.observation.star_positions, self.scene.target_psf_fwhm_arcsec)

    def _check_crops(self) -> None:
        size, scale = self.scene.hr_crop_size, EUCLID.rebin
        need(size % scale == 0, f"hr_crop_size must be divisible by the scale {scale}, got {size}")
        # Otherwise the data decides the crop, and the run checks the penalties against that one.
        if self.observation.forward_onthefly:
            check_crop(self.penalties, size, scale)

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
        network = groups.get("network", self.network)
        changes = without_retired(changes, knees=changes.get("asinh_knees", network.asinh_knees))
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

    @property
    def loss_name(self) -> str:
        """str : The loss the network trains with, ``loss`` or the default of its kind."""
        return loss_for(self.network.kind, self.loss.loss)

    def _used(self, name: str) -> bool:
        return getattr(self, GROUP_OF[name]).uses(name)

    def check_electrons_in(self, electrons_in: bool) -> None:
        """Raise a ValueError if a penalty needs training images in electrons that the run does not have.

        Parameters
        ----------
        electrons_in : bool
            True for the live forward model and for a :class:`~euclid_polish.training.data.TrainingData`.
        """
        for name in ("isotropy_penalty", "real_equivariance"):
            need(electrons_in or not self._value(name),
                  f"{name}={self._value(name):g} needs training images in electrons, which records are not: "
                  "use the live (on-the-fly) forward model (forward_onthefly) or a TrainingData")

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
        return {facts.keyword: self._value(name) if name != "loss" else self.loss_name
                for name, facts in FACTS.items() if name not in MODEL_SETTINGS and self._used(name)}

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
            values = without_retired(values, knees=data.get("network", {}).get("asinh_knees"))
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

        ``one_shot`` says that the network starts from random weights with all its settings fixed; a resumed
        run that changes them sets it to false. A setting that does nothing is left out; a ``None`` that
        stands for a default value is written as that value. ``created_at`` and ``commit`` are ``None`` until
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
        origin: dict[str, Any] = {"op": op, "forked_from": forked_from, "created_at": None, "commit": None,
                                  "one_shot": op == "add"}
        for group in GROUPS:
            origin |= getattr(self, group).record()
        origin[FACTS["loss"].origin_key] = self.loss_name
        # The console and older commits read these settings of older versions.
        origin |= {name: RETIRED[name] for name in ("noise_aug", "bootstrap", "starless")}
        if self.observation.forward_onthefly:
            origin["noise_model"] = NOISE_MODEL
        if self.network.kind == EUCLID_POLISH:
            origin["knee_loss"] = RETIRED["knee_loss"]
            # Not under ``output_knee``: a reader that does not know the learned knee would take its
            # electrons for a stretched image. Without that key it fails instead.
            low, high = learned_knee_bounds
            origin["learned_output_knee"] = {"init_e": self.network.output_knee, "min_e": low, "max_e": high}
        ordered = {key: origin.pop(key) for key in _ORIGIN_ORDER if key in origin}
        return _plain(ordered | origin)

    @classmethod
    def from_origin(cls, origin: Mapping[str, Any]) -> Self:
        """Build the recipe that an ``origin.json`` records.

        The settings of the whole run that an older file lacks take the values of its time
        (:func:`run_wide_settings`), and so do the PSF warp and the blackout, unless the run had a data
        object of its own. Other settings that the file does not record take their defaults, except where
        :func:`recorded_settings` knows better.

        Raises
        ------
        ValueError
            If a recorded value is not valid.
        """
        of_its_time = {} if "data" in origin else {
            name: facts.absent for name, facts in FACTS.items()
            if facts.recorded is Recorded.ALWAYS and facts.absent is not None}
        return cls().replace(**(of_its_time | run_wide_settings(origin) | recorded_settings(origin)))

    # -- named recipes -- #

    @classmethod
    def polish(cls, steps: int = ScheduleSettings.steps) -> Self:
        """Return the settings of POLISH, the network of Connor et al. (2022) in the bands of the data.

        It has one knee, 32 residual blocks and the mean absolute error as its loss. Its PSF warp of up to 20
        pixels is that of the original, four times the default.

        Parameters
        ----------
        steps : int
            Optimizer steps.
        """
        return cls().replace(num_res_blocks=32, loss="l1", psf_warp_alpha_max=20.0,
                             saturation_mask_prob=0.2, **_pace(steps))

    @classmethod
    def euclid_polish(cls, steps: int = ONE_SHOT_STEPS, *,
                      real_equivariance_tiles: str | None = None) -> Self:
        """Return the complete recipe of EuclidPOLISH, which trains a network from random weights in one run.

        It has eight knees from 0.001 to 10000 e-, a learned output knee per band that starts at 10 e-, 16
        residual blocks, the balanced loss with the noise floor, the isotropy penalty, the live Euclid forward
        model with its changes of the scenes (smooth light from the first step), 4 000 000 steps, and the
        full loss to select the best checkpoint. It needs the generated scene records, the rotated PSF pools,
        the calibrated star prior, crops of at least 128 high-resolution pixels and a GPU for two days.

        The corrections of the simulated observation (``lr_pixels``, ``source_noise``, ``defect_rates``,
        ``psf_warp_center``, ``psf_negative_pixels``, ``psf_wings``, ``star_positions``) and of the loss
        (``scored_knees``) are off, and the training galaxies are not kept apart from those of the test
        (``test_sources``). They stay off until two networks, trained with and without them, have been
        compared. ``recipe.replace(...)`` switches them on; docs/forward_model.md says which belong together
        and which records they need.

        With a :class:`~euclid_polish.training.data.TrainingData` of your own, the settings of the observation
        and of the scenes have no effect: the data makes the examples.

        Parameters
        ----------
        steps : int
            Optimizer steps. The schedule, and with it the ramp of the real-sky penalty, follows them.
        real_equivariance_tiles : str, optional
            Path of a ``.npy`` file with real Euclid crops, ``(N, S, S, 4)`` float32 electrons, for the
            real-sky equivariance penalty. The file is not distributed; without it the term is off, which the
            run says at its start and records.
        """
        recipe = cls().replace(
            # The network and the loss.
            num_res_blocks=16, asinh_knees=(1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4),
            learn_output_knee=True, output_knee=10.0, icnr=False, loss="l2", loss_floor=1.0,
            isotropy_penalty=0.5, isotropy_knee=DEFAULT_ISOTROPY_KNEE_E,
            isotropy_tolerance=DEFAULT_ISOTROPY_TOLERANCE, isotropy_scales=_ISOTROPY_SCALES,
            # The observation and the scenes.
            forward_onthefly=True, psf_subset=DEFAULT_PSF_SUBSET, blank_pixels="dr1",
            noise_texture_jitter=True, galaxy_blur_prob=0.5, galaxy_flux_scale_prob=0.05,
            smooth_light_prob=0.2,
            # The execution, the selection and the schedule.
            xla=True, bf16=True, checkpoint_metric="full_loss", batch_size=defaults.BATCH_SIZE,
            **_pace(steps))
        if real_equivariance_tiles is None:
            return recipe
        return recipe.replace(real_equivariance=0.3, real_equivariance_tiles=real_equivariance_tiles,
                              real_equivariance_batch=2, real_equivariance_ramp=(0.223333, 0.446667),
                              real_equivariance_mask=DEFAULT_EQUIVARIANCE_MASK)

    @classmethod
    def small(cls, steps: int = 2_000) -> Self:
        """Return settings that train on a laptop CPU in minutes.

        Meant for a first run on :class:`~euclid_polish.sky.generation.sersic_scenes.SersicScenes`: a shallow
        POLISH network with an L2 loss. It needs no data files.

        Parameters
        ----------
        steps : int
            Optimizer steps.
        """
        steps = Whole(1)("steps", steps)
        return cls().replace(num_res_blocks=4, loss="l2", hr_crop_size=96, steps=steps,
                             evaluate_every=max(1, steps // 10), lr_peak=1e-3, lr_warmup_steps=steps // 20)


def check_crop(penalties: PenaltySettings, hr_crop: int, scale: int) -> None:
    """Raise a ValueError if a penalty does not fit training crops of ``hr_crop`` high-resolution pixels.

    ``scale`` is the number of these pixels along the side of a low-resolution one.
    """
    if penalties.isotropy_penalty:
        windows = [int(window) for window, *_ in penalties.effective("isotropy_scales")]
        need(max(windows) <= hr_crop, f"isotropy_scales windows {windows} must fit the {hr_crop}-px training "
                                      "crops (hr_crop_size, or hr_crop of the data)")
    if penalties.real_equivariance:
        border, lr_crop = penalties.effective("real_equivariance_mask")[0], hr_crop // scale
        need(2 * border < lr_crop,
              f"real_equivariance_mask border {border} leaves nothing of a {lr_crop}-px crop")
        teacher = penalties.effective("real_equivariance_target") == "teacher"
        need(not teacher or lr_crop >= TEACHER_PATCH_PX[1],
             f"real_equivariance_target='teacher' needs crops of at least {TEACHER_PATCH_PX[1]} LR "
             f"pixels, for its blank patches; these have {lr_crop}")
        if penalties.real_grid:
            check_real_grid_scale(scale)
        need(not penalties.real_grid or 2 * border * scale + REAL_GRID_WINDOW_PX <= hr_crop,
             f"real_grid needs room for a window of {REAL_GRID_WINDOW_PX} px in the {hr_crop}-px crops, "
             f"inside the border of real_equivariance_mask, {border} LR px")


def _pace(steps: int) -> dict[str, int]:
    """The steps of a run, its validations and its warmup, shorter for a short run."""
    steps = Whole(1)("steps", steps)
    return {"steps": steps, "evaluate_every": max(1, min(5_000, steps // 10)),
            "lr_warmup_steps": min(ScheduleSettings.lr_warmup_steps, steps // 10)}
