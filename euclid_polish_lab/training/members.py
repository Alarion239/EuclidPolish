"""Training runs of the lab: from the options of a run to one job per network.

``scripts/train_ensemble.py`` trains networks that live in ``<base>/member_NN/``. A run adds members,
continues them or forks them. :func:`plan_members` turns its options into one :class:`MemberTrainSpec` per
member, and :func:`~euclid_polish_lab.ensemble.train_members` trains that list.
"""

from __future__ import annotations

import contextlib
import glob
import os
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from os import PathLike
from typing import Any

from euclid_polish.forward.record_sets.description import (
    FREE_SCENE_SETTINGS,
    INFIELD_SETTINGS,
    SCENE_CORRECTIONS,
    STAR_SETTINGS,
    MissingDescriptionError,
    RecordedScenes,
    read_recorded_scenes,
    scene_differences,
)
from euclid_polish.forward.record_sets.observation import (
    ABSENT_SETTINGS,
    RecordedObservation,
    observation_differences,
    read_recorded_observation,
    recorded_held_out_clusters,
    recorded_test_sources,
)
from euclid_polish.forward.record_sets.provenance import record_noise_model
from euclid_polish.instrument import EUCLID
from euclid_polish.io.holdout import SHARED
from euclid_polish.psf.cluster_positions import held_out_clusters
from euclid_polish.psf.fingerprint import PSF_KERNELS, kernel_differences, kernel_fingerprints
from euclid_polish.sky.observation.noise import NOISE_MODEL
from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.training.checkpoints import complete_the_end, last_state_step
from euclid_polish.training.equivariance import check_real_tiles
from euclid_polish.training.forward_onthefly import (
    describe_live_observation,
    live_infield_stars,
    live_star_population,
    require_usable_pools,
)
from euclid_polish.training.inference import checkpoint_step
from euclid_polish.training.kinds import POLISH, RETIRED
from euclid_polish.training.origin import checkpoint_exists, read_origin
from euclid_polish.training.recipe import TrainingRecipe, recorded_settings, run_wide_settings
from euclid_polish.training.settings import (
    FACTS,
    ExecutionSettings,
    LossSettings,
    NetworkSettings,
    ObservationSettings,
    PenaltySettings,
    Recorded,
    SceneSettings,
    ScheduleSettings,
)
from euclid_polish_lab.training.setting_text import (
    check_knee_loss,
    keeps_recorded,
    member_settings,
    read_setting,
)

NETWORK_SETTINGS = tuple(item.name for item in fields(NetworkSettings))


@dataclass(frozen=True, kw_only=True)
class MemberTrainSpec(NetworkSettings, LossSettings, PenaltySettings, ObservationSettings, SceneSettings):
    """One member's job within a run: its settings, flat, and what to do with them.

    The groups in :mod:`~euclid_polish.training.settings` document the settings. The other ones of the
    schedule and the execution hold for the whole run, see :meth:`recipe`.

    The network of a continued or forked member comes from its checkpoint or its source, so the network
    settings only matter for ``op="add"``.

    Parameters
    ----------
    name : str
        Folder name, ``member_NN``.
    seed : int
        Seed of the weights, the data order and the simulated observations.
    target_steps : int
        Step at which the training ends, counted from the start of the network.
    op : {"add", "continue", "fork"}
        Start from random weights, resume this member, or start from the weights of another one.
    run_steps : int
        Steps this run executes, for the progress bar: ``target_steps``, or what is left of it.
    init_from : str or None
        Checkpoint folder a fork takes its weights from.
    forked_from : str or None
        Name of that source, for the record.
    num_res_blocks : int
        Depth of a new member. 0: the depth of the run.
    xla, bf16 : bool
        See :class:`~euclid_polish.training.settings.ExecutionSettings`.
    optimizer : str or None
        See :class:`~euclid_polish.training.settings.ScheduleSettings`.
    """

    name: str
    seed: int
    target_steps: int
    op: str = "add"
    run_steps: int = 0
    init_from: str | None = None
    forked_from: str | None = None
    num_res_blocks: int = 0
    xla: bool = ExecutionSettings.xla
    bf16: bool = ExecutionSettings.bf16
    optimizer: str | None = ScheduleSettings.optimizer

    def __post_init__(self) -> None:
        """Check nothing: whether the settings fit together depends on the network, so :meth:`recipe` does."""

    def network(self, num_res_blocks: int = NetworkSettings.num_res_blocks) -> NetworkSettings:
        """Return the network settings; ``num_res_blocks`` is the depth when the spec sets none."""
        values = {name: getattr(self, name) for name in NETWORK_SETTINGS}
        return NetworkSettings(**{**values, "num_res_blocks": self.num_res_blocks or num_res_blocks})

    def recipe(self, network: NetworkSettings | None = None, **run: Any) -> TrainingRecipe:
        """Return the settings of this job as a checked recipe.

        Parameters
        ----------
        network : NetworkSettings, optional
            The network that will train, when a checkpoint and not this spec decides it.
        **run
            Settings that hold for the whole run, such as ``batch_size`` and ``lr_peak``.

        Raises
        ------
        ValueError
            If a setting is out of range, or if two settings do not fit together.
        """
        network = network or self.network()
        values = {item.name: getattr(self, item.name) for item in fields(self)
                  if item.name in FACTS and item.name not in NETWORK_SETTINGS}
        if network.kind == POLISH:
            # A run may set these for all its members, for those that have knees.
            values["loss_floor"] = values["scored_knees"] = None
        recipe = TrainingRecipe(network=network).replace(**values, steps=int(self.target_steps), **run)
        recipe.check_electrons_in(self.forward_onthefly)
        return recipe

    def describe(self) -> str:
        """Return one line for the log: the seed, the steps and every setting that is on."""
        words = (*self._loss_words(), *self._data_words(), *self._penalty_words(), *self._run_words())
        return " ".join((f"{self.name}:", f"seed={self.seed}", f"target_steps={self.target_steps}", *words))

    def _loss_words(self) -> Iterable[str]:
        yield f"loss={self.loss}"
        if self.target_psf_fwhm_arcsec:
            yield f'target_psf_fwhm={self.target_psf_fwhm_arcsec:g}"'
        if self.asinh_knee is not None:
            yield f"asinh_knee={self.asinh_knee:g}e"
        if not self.asinh_knees:
            return
        yield f"asinh_knees={_joined(self.asinh_knees)}e"
        yield f"knee_loss={RETIRED['knee_loss']}"
        if self.loss_floor:
            yield f"loss_floor={self.loss_floor:g}σ"
        if self.scored_knees:
            yield f"scored_knees={self.scored_knees}"
        yield f"output_knee={self.output_knee:g}e (learned)"

    def _data_words(self) -> Iterable[str]:
        if self.noise_texture_jitter:
            yield "noise_texture=jittered"
        if self.galaxy_blur_prob:
            yield f'galaxy_blur=p{self.galaxy_blur_prob:g}/fwhm<={self.galaxy_blur_fwhm_max:g}"'
        if self.galaxy_flux_scale_prob:
            yield f"galaxy_flux_scale=p{self.galaxy_flux_scale_prob:g}"
        if self.smooth_light_prob:
            yield f"smooth_light=p{self.smooth_light_prob:g}"
        if self.nisp_artefacts != "off":
            yield f"nisp_artefacts={self.nisp_artefacts}"
        if self.forward_onthefly:
            yield f"blank_pixels={self.blank_pixels}"
            if self.bright_stars != "off":
                yield f"bright_stars={self.bright_stars}"
            for name in (*OBSERVATION_CORRECTIONS, "test_sources"):
                if getattr(self, name) != FACTS[name].absent:
                    yield f"{name}={getattr(self, name)}"

    def _penalty_words(self) -> Iterable[str]:
        if self.isotropy_penalty:
            yield f"isotropy={self.isotropy_penalty:g}@{self.effective('isotropy_knee'):g}e"
            yield "scales=" + ",".join(":".join(f"{part:g}" for part in scale)
                                       for scale in self.effective("isotropy_scales"))
            if self.isotropy_tolerance is not None:
                yield f"tolerance={self.isotropy_tolerance:g}"
        if self.real_equivariance:
            parts = [os.path.basename(str(self.real_equivariance_tiles))]
            if self.real_equivariance_batch:
                parts.append(f"{self.real_equivariance_batch}/step")
            if self.real_equivariance_ramp:
                parts.append("ramp {:g}→{:g}".format(*self.real_equivariance_ramp))
            if self.real_equivariance_mask is not None:
                parts.append("mask {}/{} px".format(*self.real_equivariance_mask))
            if (self.real_equivariance_every or 1) > 1:
                parts.append(f"every {self.real_equivariance_every} steps")
            if self.effective("real_equivariance_target") == "teacher":
                parts.append("teacher")
            if self.real_equivariance_artefacts:
                parts.append(f"artefacts {self.real_equivariance_artefacts}")
            yield f"real_equivariance={self.real_equivariance:g}({', '.join(parts)})"
        if self.real_grid:
            yield f"real_grid={self.real_grid:g}"

    def _run_words(self) -> Iterable[str]:
        if self.forward_onthefly:
            yield (f"forward=onthefly(psf_subset={self.psf_subset or 'dflt'}, "
                   f"{self.crops_per_field} crops/field, "
                   f"warp=p{self.psf_warp_prob:g}/a{self.psf_warp_alpha_max:g}/s{self.psf_warp_sigma:g} · "
                   f"dark-core=p{self.saturation_mask_prob:g})")
        if self.icnr:
            yield "icnr" + ("" if self.op == "add" else "(ignored: not an add)")
        if self.optimizer:
            yield f"optimizer={self.optimizer}"
        if self.xla:
            yield "xla"
        if self.bf16:
            yield "bf16"
        if self.init_from:
            yield f"init_from={self.init_from}"


def _joined(values: Iterable[float]) -> str:
    return ",".join(f"{value:g}" for value in values)


@dataclass(frozen=True, kw_only=True)
class RunOptions:
    """What a run shall train, as the arguments of ``scripts/train_ensemble.py`` say it.

    Parameters
    ----------
    mode : {"add", "continue", "fork"}
        Train new members, continue existing ones, or start new ones from the weights of another.
    flags : mapping
        Name of a training setting -> its value for the whole run, as text or in its type.
    entries : sequence of dict
        What each member changes of it, by position, as
        :func:`~euclid_polish_lab.training.setting_text.member_entries` gives it. Members past its end change
        nothing.
    base_seed : int
        Seed of the first member; the others follow. Negative: a random one.
    count : int or None
        Number of new members. Default: 5, or 1 for a fork.
    new_names : sequence of str
        Names for the new members. Those without one, or whose name is taken, get the next free one.
    members : sequence of str
        The members to continue.
    extra_steps, target_steps : int or None
        Continue by so many steps, or up to this one. Default: 50,000 more.
    fork_from : str
        The source of a fork.
    fork_track : {"psnr", "loss"}
        Which of the best checkpoints of the source to take.
    task : int or None
        Train only the member at this position. Several jobs of one array share the rest of the options.
    """

    mode: str
    flags: Mapping[str, Any]
    entries: Sequence[dict[str, Any]] = ()
    base_seed: int = -1
    count: int | None = None
    new_names: Sequence[str] = ()
    members: Sequence[str] = ()
    extra_steps: int | None = None
    target_steps: int | None = None
    fork_from: str = ""
    fork_track: str = "psnr"
    task: int | None = None

    def entry(self, i: int) -> dict[str, Any]:
        """Return what member ``i`` changes."""
        return self.entries[i] if i < len(self.entries) else {}

    def positions(self, count: int) -> Sequence[int]:
        """Return the positions of the members to train, out of ``count``."""
        if self.task is None:
            return range(count)
        if not 0 <= self.task < count:
            raise ValueError(f"SLURM_ARRAY_TASK_ID={self.task} is outside 0..{count - 1}")
        return (self.task,)


# -- member folders -- #

def _member_index(name: str) -> int | None:
    tail = str(name).removeprefix("member_")
    return int(tail) if tail.isdigit() else None


def _next_free_name(base: str, *, start_past: int = -1) -> str:
    used = [_member_index(os.path.basename(d)) for d in glob.glob(os.path.join(base, "member_*"))]
    return f"member_{max([start_past, *(i for i in used if i is not None)]) + 1:02d}"


def _claim(base: str, name: str) -> bool:
    """Create the folder of a new member. False if it exists: another job was faster."""
    try:
        os.makedirs(os.path.join(base, name), exist_ok=False)
    except FileExistsError:
        return False
    return True


def _claim_fresh_name(base: str, wanted: str | None, *, reserved: Sequence[str]) -> str:
    """Create the folder of a new member and return its name.

    Queued jobs may have been given the same name. Creating the folder is the claim: the job that fails moves
    on, past every name in ``reserved``, until it creates one.
    """
    if wanted and _claim(base, wanted):
        return wanted
    start_past = max([i for i in map(_member_index, reserved) if i is not None], default=-1)
    while not _claim(base, shifted := _next_free_name(base, start_past=start_past)):
        pass
    if wanted:
        print(f"  ⚠ {wanted} already exists on disk — shifted to {shifted}")
    return shifted


def _fresh_names(base: str, new_names: Sequence[str], k: int) -> list[str]:
    """Claim ``k`` new members: those of ``new_names`` first, then free ones."""
    reserved = new_names[:k]
    wanted = [*reserved, *([None] * (k - len(reserved)))]
    return [_claim_fresh_name(base, name, reserved=reserved) for name in wanted]


# -- what a continued member keeps -- #

# The network of a continued member comes from its checkpoint. The flags of the run do not change the others,
# because the form that continues a member sends only the steps.
_KEPT = tuple(name for name, facts in FACTS.items() if facts.kept and name not in NETWORK_SETTINGS)


def _recorded(name: str, origin: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that a member's ``origin.json`` records."""
    try:
        return recorded_settings(origin)
    except ValueError as exc:
        raise ValueError(f"{name}: recorded {exc}") from exc


def continue_identity(name: str, member_dir: str | PathLike[str], run: Mapping[str, Any],
                      override: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings of a continued member that come from its ``origin.json``, and not from the flags.

    ``run`` holds the settings as the run has them; each one that gives way is reported. ``override`` is the
    member's ``--member-spec`` entry: what it names changes on purpose, except the target.
    """
    recorded = _recorded(name, read_origin(member_dir))
    kept = {setting: recorded[setting] for setting in _KEPT if keeps_recorded(setting, recorded, override)}
    for setting, value in kept.items():
        if run.get(setting) != value:
            print(f"  ↺ {name}: keeping recorded {FACTS[setting].keyword}={value!r} "
                  f"(run-wide value was {run.get(setting)!r})")
    return kept


def continued_run_settings(member_dir: str | PathLike[str], run: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings of the whole run for the member that continues in ``member_dir``.

    Those that ``run`` names hold. The others are those of the member's own run (:func:`run_wide_settings
    <euclid_polish.training.recipe.run_wide_settings>`), so that no default of today changes them.
    """
    return run_wide_settings(read_origin(member_dir)) | dict(run)


#: Start of the lines that name a recorded value which a continued run does not keep.
CHANGED_PREFIX = "  ↻ "


def _report_changes(spec: MemberTrainSpec, recorded: Mapping[str, Any], batch_size: int) -> None:
    """Print every recorded setting that this run trains with another value."""
    for setting, before in recorded.items():
        facts = FACTS[setting]
        if setting in NETWORK_SETTINGS or facts.recorded is Recorded.RUN_WIDE or setting == "steps":
            continue
        after = batch_size if setting == "batch_size" else spec.effective(setting)
        if before != after:
            print(f"{CHANGED_PREFIX}{spec.name}: changing recorded {facts.keyword}={before!r} to {after!r}")


# -- specs -- #

def _recorded_network(recorded: Mapping[str, Any]) -> NetworkSettings:
    return NetworkSettings(**{name: recorded[name] for name in NETWORK_SETTINGS if name in recorded})


def continued_from(folder: str) -> int | None:
    """Return the step that a continued member goes on from: its last validation (``last/``), or its best
    checkpoint in the folder of a run of an older version. None without a checkpoint."""
    if not checkpoint_exists(folder):
        return None
    last = last_state_step(folder)
    return checkpoint_step(folder) if last is None else last


def _continue_specs(options: RunOptions, base: str, base_seed: int) -> list[MemberTrainSpec]:
    if not options.members:
        raise ValueError("--mode continue needs --members")
    target = options.target_steps
    extra = 50_000 if options.extra_steps is None else options.extra_steps
    if target is not None and target <= 0:
        raise ValueError("--target-steps must be positive")
    if target is None and extra <= 0:
        raise ValueError("--extra-steps must be positive")
    batch_size = options.flags["batch_size"]
    specs = []
    for i in options.positions(len(options.members)):
        name, override = options.members[i], options.entry(i)
        folder = os.path.join(base, name)
        step = continued_from(folder)
        if step is None:
            raise ValueError(f"{name}: no checkpoint to continue from in {folder}")
        if target is not None and step >= target:
            if complete_the_end(folder, target):
                print(f"  ✓ {name}: final/ did not hold the end of the run; made it from the last validation")
            print(f"  ✓ {name}: already at step {step:,} (target {target:,}); nothing to train")
            continue
        settings = member_settings(options.flags, override)
        settings.update(continue_identity(name, folder, settings, override))
        spec = MemberTrainSpec(
            name=name, seed=read_setting("seed", override.get("seed", base_seed + i)), op="continue",
            target_steps=target if target is not None else step + extra,
            run_steps=target - step if target is not None else extra, **settings)
        origin = read_origin(folder)
        recorded = _recorded(name, origin)
        network = _recorded_network(recorded) if origin else spec.network()
        check_knee_loss(options.flags, override, network.asinh_knees)
        spec.recipe(network, batch_size=batch_size)
        _report_changes(spec, recorded, batch_size)
        specs.append(spec)
    return specs


def _fork_source(options: RunOptions, base: str) -> tuple[dict[str, Any], NetworkSettings | None]:
    """Where a fork takes its weights from, and the network there if its ``origin.json`` tells it."""
    if not options.fork_from:
        raise ValueError("--mode fork needs --fork-from")
    member = os.path.join(base, options.fork_from)
    weights = os.path.join(member, "loss_best") if options.fork_track == "loss" else member
    if not checkpoint_exists(weights):
        raise ValueError(f"fork source has no checkpoint: {weights}")
    origin = read_origin(member)
    return ({"init_from": weights, "forked_from": f"{options.fork_from}·{options.fork_track}"},
            _recorded_network(_recorded(options.fork_from, origin)) if origin else None)


def _new_specs(options: RunOptions, base: str, base_seed: int) -> list[MemberTrainSpec]:
    flags, wanted = options.flags, options.new_names
    k = int(options.count or (1 if options.mode == "fork" else 5))
    positions = options.positions(k)
    source, source_network = _fork_source(options, base) if options.mode == "fork" else ({}, None)
    if options.task is not None and (len(wanted) != k or len(set(wanted)) != k):
        raise ValueError("array add/fork requires one unique --member-name per task")
    specs = []
    for i in positions:
        override = options.entry(i)
        settings = member_settings(flags, override)
        if options.mode == "add":
            settings["num_res_blocks"] = read_setting("num_res_blocks",
                                                override.get("num_res_blocks", flags["num_res_blocks"]))
        spec = MemberTrainSpec(
            name="", seed=read_setting("seed", override.get("seed", base_seed + i)), op=options.mode,
            target_steps=int(flags["steps"]), run_steps=int(flags["steps"]), **{**settings, **source})
        network = source_network or spec.network()
        check_knee_loss(flags, override, network.asinh_knees)
        spec.recipe(network, batch_size=flags["batch_size"])
        specs.append(spec)
    # Folders are claimed last, so that a bad setting leaves none behind.
    names = (_fresh_names(base, wanted, k) if options.task is None
             else [_claim_fresh_name(base, wanted[options.task], reserved=wanted)])
    return [replace(spec, name=name) for spec, name in zip(specs, names, strict=True)]


def plan_members(options: RunOptions, base: str | PathLike[str]) -> list[MemberTrainSpec]:
    """Return the jobs of a run, one per member.

    In ``add`` and ``fork`` mode this creates the folders of the new members (:func:`release_new_members`). A
    member that has reached its target gets no job, but its ``final/`` if the run was killed before that.

    Parameters
    ----------
    options : RunOptions
    base : path
        The folder that holds ``member_NN/``.

    Raises
    ------
    ValueError
        If the options are not valid, or if a file that describes a member is damaged. A continued member is
        judged by its recorded settings with the changes of this run on top.
    """
    base_seed = int.from_bytes(os.urandom(4), "little") if options.base_seed < 0 else options.base_seed
    plan = _continue_specs if options.mode == "continue" else _new_specs
    return plan(options, os.fspath(base), base_seed)


def release_new_members(specs: Iterable[MemberTrainSpec], base: str | PathLike[str]) -> None:
    """Remove the folders that :func:`plan_members` made for jobs that are refused, so that their numbers are
    free again. A folder with a file in it stays."""
    for spec in specs:
        if spec.op != "continue":
            with contextlib.suppress(OSError):
                os.rmdir(os.path.join(base, spec.name))


# -- what a run reads -- #

def require_usable_inputs(specs: Iterable[MemberTrainSpec], *, psf_dir: str | None = None) -> None:
    """The rotation pools of live training and the real cutouts have to be there and to fit the settings.

    Only headers are read. ``psf_dir`` is the folder of the pools; the setting ``euclid_psf_dir`` by default.

    Raises
    ------
    ValueError
        Naming the member and what is missing or wrong.
    """
    for spec in specs:
        try:
            if spec.forward_onthefly:
                require_usable_pools(psf_dir, psf_wings=spec.psf_wings,
                                     keep_negative_pixels=spec.keeps_negative_pixels)
            if spec.real_equivariance:
                check_real_tiles(str(spec.real_equivariance_tiles), spec.hr_crop_size // EUCLID.rebin)
        except (FileNotFoundError, ValueError) as error:
            raise ValueError(f"{spec.name}: {error}") from error


def required_record_names(specs: Collection[MemberTrainSpec]) -> list[str]:
    """Return the names of the record files that these jobs read.

    Every job reads the clean scenes and the validation pair, whose target is ``hr_validate``. Only a member
    that does not observe its scenes live needs ``dirty_train`` and ``hr_train``, which a generation for live
    training does not write.
    """
    names = ["clean_train", "dirty_validate", "clean_validate", "hr_validate"]
    return names if all(spec.forward_onthefly for spec in specs) else ["dirty_train", *names, "hr_train"]


def _record_noise_model(path: str) -> str | None:
    """The noise model that a record file was generated with, from the provenance store or its description."""
    try:
        found = record_noise_model(path)
        if found is None and (recorded := read_recorded_observation(path)) is not None:
            found = recorded.settings.get("noise_model")
        return found
    except MissingDescriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - reported; the callers then refuse to train
        print(f"  ⚠ cannot read noise-model provenance of {path}: {exc}")
        return None


def require_current_validation_noise_model(specs: Iterable[MemberTrainSpec], validation_path: str) -> None:
    """Live training has to validate on records with the noise it trains with."""
    if not any(spec.forward_onthefly for spec in specs):
        return
    observed = _record_noise_model(validation_path)
    if observed != NOISE_MODEL:
        raise ValueError(
            "dirty_validate was generated with noise model "
            f"{observed or 'unrecorded'}, but on-the-fly training uses "
            f"{NOISE_MODEL}; regenerate the validation split")


def require_matching_record_noise_models(specs: Iterable[MemberTrainSpec], training_path: str,
                                         validation_path: str) -> None:
    """Training and validation records have to share a noise model."""
    if not any(not spec.forward_onthefly for spec in specs):
        return
    training = _record_noise_model(training_path)
    validation = _record_noise_model(validation_path)
    if training != validation:
        raise ValueError(
            "dirty_train and dirty_validate use different noise models "
            f"({training or 'unrecorded'} versus {validation or 'unrecorded'}); "
            "regenerate both record splits")


def _recorded_observation(path: str) -> RecordedObservation | None:
    """The observation that a record file was generated with, from its provenance."""
    try:
        return read_recorded_observation(path)
    except MissingDescriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - reported; the caller then says that nothing was compared
        print(f"  ⚠ cannot read observation provenance of {path}: {exc}")
        return None


def _recorded_scenes(path: str) -> RecordedScenes:
    """How the scenes of a record file were made, from its provenance."""
    try:
        return read_recorded_scenes(path)
    except MissingDescriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - reported; such a file is treated as one that says nothing
        print(f"  ⚠ cannot read scene provenance of {path}: {exc}")
        return RecordedScenes({}, complete=False)


def _scene_mismatches(live: Collection[MemberTrainSpec], scenes_path: str, validation_path: str,
                      star_prior: Mapping[str, Any] | None) -> tuple[list[str], list[str]]:
    """How the scenes that training visits differ from those of the validation, and what is only likely.

    The stars are a scene setting of records, but live training draws its own into scenes without stars. An
    older file does not say whether it has bright ones in the field, so that difference is only likely.
    """
    training, validation = _recorded_scenes(scenes_path), _recorded_scenes(validation_path)
    names = None if training.complete and validation.complete else SCENE_CORRECTIONS
    known = [f"scenes: {line}" for line in scene_differences(
        validation.settings, training.settings, names, where="in clean_train",
        ignore=(*FREE_SCENE_SETTINGS, *STAR_SETTINGS, *INFIELD_SETTINGS))]
    if star_prior is not None and validation.complete:
        known += [f"stars: {line}" for line in scene_differences(
            validation.settings, live_star_population(star_prior), STAR_SETTINGS, where="in training")]
    infield = [f"{spec.name}: {line}" for spec in live for line in scene_differences(
        validation.settings, live_infield_stars(spec), INFIELD_SETTINGS, where="in training")]
    return (known + infield, []) if validation.complete else (known, infield)


def _observation_mismatches(live: Collection[MemberTrainSpec],
                            recorded: RecordedObservation | None) -> tuple[list[str], list[str]]:
    """How the observation of the validation differs from live training, and what is only likely.

    A correction is known to be off in records that do not describe themselves.
    """
    settings = {} if recorded is None else recorded.settings

    def lines(names: tuple[str, ...]) -> list[str]:
        return [f"{spec.name}: {line}" for spec in live for line in observation_differences(
            settings, describe_live_observation(spec), names=names)]

    corrections = lines(OBSERVATION_CORRECTIONS)
    if recorded is None:
        return corrections, []
    rest = lines(tuple(name for name in dict.fromkeys((*ABSENT_SETTINGS, *settings))
                       if name not in OBSERVATION_CORRECTIONS))
    return (rest + corrections, []) if recorded.complete else (corrections, rest)


def _kernel_mismatches(recorded: RecordedObservation, psf_dir: str | None) -> list[str]:
    """How the measured kernels of the training differ from those of the validation. Says it if one side does
    not name its kernels."""
    ours = kernel_fingerprints(psf_dir, for_training=True)
    if recorded.psf_kernels is None:
        print("  ⚠ dirty_validate does not say with which PSF kernels it was observed, so they were not "
              "compared with those of the training")
    elif ours is None:
        print("  ⚠ the rotation pools of the training do not say from which PSF kernels they were built, so "
              "they were not compared with those of dirty_validate; build the pools again with "
              "scripts/pregenerate_psf_rotations.py to have them checked")
    else:
        return kernel_differences(recorded.psf_kernels, ours, where="in training")
    return []


def report_changed_kernels(specs: Iterable[MemberTrainSpec], base: str | PathLike[str], *,
                           psf_dir: str | None = None) -> None:
    """Print every continued member that now trains on other measured kernels than ``origin.json`` names."""
    for spec in specs:
        if spec.op != "continue" or not spec.forward_onthefly:
            continue
        before = read_origin(os.path.join(base, spec.name)).get(PSF_KERNELS)
        now = kernel_fingerprints(psf_dir, for_training=True)
        if before is not None and now is not None:
            for line in kernel_differences(before, now, where="now", recorded_in="origin.json"):
                print(f"{CHANGED_PREFIX}{spec.name}: changing recorded {line}")


def require_validation_of_the_live_observation(
        specs: Iterable[MemberTrainSpec], scenes_path: str, validation_path: str, *,
        star_prior: Mapping[str, Any] | None = None, psf_dir: str | None = None,
        allow_mismatch: bool = False) -> None:
    """Live training has to validate on scenes that were made and observed like its own.

    All settings of the scenes and of the observation are compared, and the measured kernels. The side of a
    field can differ, and the settings that only make training images more varied are left out. Records made
    before 22 December 2026 do not say how they were observed, so their differences are only printed. They
    have none of the corrections of the scenes and the observation, which are younger, so training with one of
    these on is known to differ from them.

    Parameters
    ----------
    specs : iterable of MemberTrainSpec
    scenes_path : str
        The file of the ``clean_train`` records.
    validation_path : str
        The file of the ``dirty_validate`` records.
    star_prior : mapping, optional
        The star population of the training. Without it the stars are not compared, except the bright ones.
    psf_dir : str, optional
        The folder of the kernels of the training; the setting ``euclid_psf_dir`` by default.
    allow_mismatch : bool, optional
        Print the differences and train anyway.

    Raises
    ------
    ValueError
        Naming each setting that differs, for every member; or if nothing describes a stamped file.
    """
    live = [spec for spec in specs if spec.forward_onthefly]
    if not live:
        return
    try:
        known, likely = _scene_mismatches(live, scenes_path, validation_path, star_prior)
        recorded = _recorded_observation(validation_path)
    except MissingDescriptionError as error:
        _refuse_undescribed(error, allow_mismatch)
        return
    if recorded is None:
        print("  ⚠ dirty_validate does not say how it was observed, so only the corrections were compared "
              "with live training; regenerate the validation split to have it checked")
    more_known, more_likely = _observation_mismatches(live, recorded)
    known, likely = known + more_known, likely + more_likely
    if recorded is not None:
        known += _kernel_mismatches(recorded, psf_dir)
    title = "dirty_validate was made or observed differently than the images of live training:"
    if known and not allow_mismatch:
        raise ValueError("\n    ".join((title, *known, *likely)) + "\n  regenerate the split that is "
                         "different, train with its settings, or pass --allow-observation-mismatch")
    if known or likely:
        print("  ⚠ " + "\n    ".join((title, *known, *likely)))


def require_matching_test_sources(specs: Iterable[MemberTrainSpec], paths: Iterable[str], *,
                                  allow_undescribed: bool = False) -> None:
    """The records and live training have to keep the same galaxies and PSF clusters for the test.

    A file whose records have a stamp that nothing describes is an error, or counts as ``"shared"`` with
    ``allow_undescribed``.
    """
    live = [spec for spec in specs if spec.forward_onthefly]
    if not live:
        return
    recorded = {}
    for path in paths:
        try:
            recorded[path] = _test_sources(path)
        except MissingDescriptionError as error:
            _refuse_undescribed(error, allow_undescribed)
            recorded[path] = SHARED
    for spec in live:
        for path, value in recorded.items():
            if value != spec.test_sources:
                raise ValueError(f"{spec.name} trains with test_sources={spec.test_sources!r}, but {path} "
                                 f"was generated with {value!r}; the test is only held out if both agree")


def require_matching_held_out_clusters(specs: Iterable[MemberTrainSpec], observed_paths: Iterable[str], *,
                                       scenes_path: str | None = None, psf_dir: str | None = None) -> None:
    """Training that holds sources out needs kernels that hold out the PSF clusters of the records.

    Parameters
    ----------
    specs : iterable of MemberTrainSpec
    observed_paths : iterable of str
        The files of observed records, of the validation and of the test.
    scenes_path : str, optional
        The file of the ``clean_train`` records. Clean scenes show no kernel, so they need not name clusters,
        but those that they name have to be the same.
    psf_dir : str, optional
        The folder of the kernels of the training; the setting ``euclid_psf_dir`` by default.

    Raises
    ------
    ValueError
        If the records or the kernels of the training do not say where these clusters lie, or if they differ.
    """
    held_out = [spec for spec in specs if spec.forward_onthefly and spec.test_sources != SHARED]
    if not held_out:
        return
    ours = held_out_clusters(psf_dir, for_training=True)
    recorded = {path: recorded_held_out_clusters(path) for path in observed_paths}
    if scenes_path is not None and (named := recorded_held_out_clusters(scenes_path)) is not None:
        recorded[scenes_path] = named
    for path, theirs in recorded.items():
        if theirs != ours:
            raise ValueError(
                f"{held_out[0].name}: the PSF files of the training keep the clusters at {ours} (RA, DEC) "
                f"for the test, but {path} was made with "
                f"{'unrecorded ones' if theirs is None else theirs}; use the PSF files of the records, or "
                "generate the records again")


def _refuse_undescribed(error: MissingDescriptionError, allow: bool) -> None:
    if not allow:
        raise ValueError(f"{error}, or pass --allow-observation-mismatch") from error
    print(f"  ⚠ {error}")


def _test_sources(path: str) -> str:
    try:
        return recorded_test_sources(path)
    except MissingDescriptionError:
        raise
    except Exception as exc:  # noqa: BLE001 - reported; a file that says nothing is older than the split
        print(f"  ⚠ cannot read provenance of {path}: {exc}")
        return SHARED
