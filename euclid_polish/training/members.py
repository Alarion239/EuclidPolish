"""Training runs of ensemble members: from command-line settings to one job per member.

``scripts/train_ensemble.py`` trains networks that live in ``<base>/member_NN/``. A run adds members,
continues them or forks them. :func:`build_specs` turns its arguments into one :class:`MemberTrainSpec` per
member, and :class:`~euclid_polish.ensemble.EnsembleModel` trains that list.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from os import PathLike
from typing import Any, NoReturn

from euclid_polish.config import Config
from euclid_polish.image.collection import ImageSet
from euclid_polish.provenance.defaults import default_store
from euclid_polish.training.forward_onthefly import DEFAULT_PSF_SUBSET
from euclid_polish.training.inference import checkpoint_step
from euclid_polish.training.loss_names import LOSS_NAMES
from euclid_polish.training.models.output_knee import DEFAULT_INIT_KNEE_E
from euclid_polish.training.origin import read_origin
from euclid_polish.training.recipe import (
    DEFAULT_ISOTROPY_KNEE_E,
    DEFAULT_ISOTROPY_SCALES,
    MEMBER_SPEC_KEYS,
    OFF,
    SWITCHES,
    TRAIN_KEYWORDS,
    UNRECORDED,
    ExecutionSettings,
    LossSettings,
    NetworkSettings,
    ObservationSettings,
    PenaltySettings,
    SceneSettings,
    TrainingRecipe,
    check_setting,
    recorded_settings,
)

NETWORK_SETTINGS = ("num_res_blocks", "asinh_knee", "asinh_knees", "output_knee", "learn_output_knee", "icnr")
# Settings of the loss over several knees. A run may set them for all its members: one without several knees
# ignores them.
_KNEE_LOSS_SETTINGS = ("loss_knees", "loss_floor", "knee_tilt", "loss_knee_weights")


@dataclass
class MemberTrainSpec:
    """One member's job within a run.

    Its settings are those of :class:`~euclid_polish.training.recipe.TrainingRecipe`, flat and under the names
    that :meth:`Model.train <euclid_polish.model.Model.train>` uses: ``loss_norm`` is the recipe's ``loss``,
    ``lupton`` its ``lupton_loss``, ``target_fwhm_arcsec`` its ``target_psf_fwhm_arcsec``, ``jit_compile`` its
    ``xla`` and ``mixed_precision`` its ``bf16``. See the recipe for their meaning and units.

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
    num_res_blocks : int or None
        Depth of a new member. ``None``: the depth of the run.
    """

    name: str
    seed: int
    target_steps: int
    op: str = "add"
    run_steps: int = 0
    init_from: str | None = None
    forked_from: str | None = None
    # network
    num_res_blocks: int | None = None
    icnr: bool = NetworkSettings.icnr
    asinh_knee: float | None = None
    asinh_knees: tuple[float, ...] | None = None
    output_knee: float | None = None
    learn_output_knee: bool = NetworkSettings.learn_output_knee
    # loss
    loss_norm: str = LossSettings.loss
    knee_loss: str = LossSettings.knee_loss
    loss_knees: tuple[float, ...] | None = None
    loss_floor: float | None = None
    knee_tilt: float = LossSettings.knee_tilt
    loss_knee_weights: tuple[float, ...] | None = None
    lupton: bool = LossSettings.lupton_loss
    # penalties
    brightness_consistency: bool = PenaltySettings.brightness_consistency
    isotropy_penalty: float = PenaltySettings.isotropy_penalty
    isotropy_knee: float | None = None
    isotropy_scales: tuple[tuple[float, float, float, float], ...] | None = None
    isotropy_per_batch: bool = PenaltySettings.isotropy_per_batch
    isotropy_tolerance: float | None = None
    real_equivariance: float = PenaltySettings.real_equivariance
    real_equivariance_tiles: str | None = None
    real_equivariance_batch: int | None = None
    real_equivariance_ramp: tuple[float, float] | None = None
    real_equivariance_mask: tuple[int, int] | None = None
    # observation
    forward_onthefly: bool = ObservationSettings.forward_onthefly
    psf_subset: int | None = None
    psf_warp_prob: float = ObservationSettings.psf_warp_prob
    psf_warp_alpha_max: float = ObservationSettings.psf_warp_alpha_max
    psf_warp_sigma: float = ObservationSettings.psf_warp_sigma
    saturation_mask_prob: float = ObservationSettings.saturation_mask_prob
    noise_texture_jitter: bool = ObservationSettings.noise_texture_jitter
    noise_aug: float = ObservationSettings.noise_aug
    nisp_artefacts: str = ObservationSettings.nisp_artefacts
    blank_pixels: str = ObservationSettings.blank_pixels
    bright_stars: str = ObservationSettings.bright_stars
    # scene
    crops_per_field: int = SceneSettings.crops_per_field
    hr_crop_size: int = SceneSettings.hr_crop_size
    bootstrap: float | None = None
    starless: bool = SceneSettings.starless
    target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec
    galaxy_blur_prob: float = SceneSettings.galaxy_blur_prob
    galaxy_blur_fwhm_max: float = SceneSettings.galaxy_blur_fwhm_max
    galaxy_flux_scale_prob: float = SceneSettings.galaxy_flux_scale_prob
    smooth_light_prob: float = SceneSettings.smooth_light_prob
    # execution
    jit_compile: bool = ExecutionSettings.xla
    mixed_precision: bool = ExecutionSettings.bf16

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
        values = {name: getattr(self, _field(name)) for name in (*MEMBER_SPEC_KEYS, "target_psf_fwhm_arcsec")
                  if name not in NETWORK_SETTINGS}
        if not network.asinh_knees:
            values.update({name: getattr(LossSettings, name) for name in _KNEE_LOSS_SETTINGS})
        recipe = TrainingRecipe(network=network).replace(**values, steps=int(self.target_steps), **run)
        for name in ("isotropy_penalty", "real_equivariance"):
            if getattr(self, name) and not self.forward_onthefly:
                raise ValueError(f"{name}={getattr(self, name):g} needs images in electrons, which records "
                                 "are not: use the live (on-the-fly) forward model (forward_onthefly)")
        return recipe

    def describe(self) -> str:
        """Return one line for the log: the seed, the steps and every setting that is on."""
        words = (*self._loss_words(), *self._data_words(), *self._penalty_words(), *self._run_words())
        return " ".join((f"{self.name}:", f"seed={self.seed}", f"target_steps={self.target_steps}", *words))

    def _loss_words(self) -> Iterable[str]:
        yield f"loss={self.loss_norm}"
        if self.target_fwhm_arcsec:
            yield f'target_psf_fwhm={self.target_fwhm_arcsec:g}"'
        if self.asinh_knee is not None:
            yield f"asinh_knee={self.asinh_knee:g}e"
        if not self.asinh_knees:
            return
        yield f"asinh_knees={_joined(self.asinh_knees)}e"
        yield f"knee_loss={self.knee_loss}"
        if self.loss_knees:
            yield f"loss_knees={_joined(self.loss_knees)}e"
        if self.loss_floor:
            yield f"loss_floor={self.loss_floor:g}σ"
        if self.knee_tilt:
            yield f"knee_tilt={self.knee_tilt:+g}"
        if self.loss_knee_weights:
            yield f"loss_knee_weights={_joined(self.loss_knee_weights)}"
        if self.lupton:
            yield "lupton_loss"
        if self.brightness_consistency:
            yield "brightness_consistency"
        if self.output_knee is not None:
            yield f"output_knee={self.output_knee:g}e" + (" (learned)" if self.learn_output_knee else "")

    def _data_words(self) -> Iterable[str]:
        if self.noise_aug:
            yield f"noise_aug={self.noise_aug:g}"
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

    def _penalty_words(self) -> Iterable[str]:
        if self.isotropy_penalty:
            yield f"isotropy={self.isotropy_penalty:g}@{self.isotropy_knee or DEFAULT_ISOTROPY_KNEE_E:g}e"
            yield "scales=" + ",".join(":".join(f"{part:g}" for part in scale)
                                       for scale in self.isotropy_scales or DEFAULT_ISOTROPY_SCALES)
            if self.isotropy_per_batch:
                yield "per-batch"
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
            yield f"real_equivariance={self.real_equivariance:g}({', '.join(parts)})"

    def _run_words(self) -> Iterable[str]:
        if self.bootstrap:
            yield f"bootstrap={self.bootstrap:g}"
        if self.forward_onthefly:
            yield (f"forward=onthefly(psf_subset={self.psf_subset or 'dflt'}, "
                   f"{self.crops_per_field} crops/field, "
                   f"warp=p{self.psf_warp_prob:g}/a{self.psf_warp_alpha_max:g}/s{self.psf_warp_sigma:g} · "
                   f"dark-core=p{self.saturation_mask_prob:g})")
        if self.icnr:
            yield "icnr" + ("" if self.op == "add" else "(ignored: not an add)")
        if self.jit_compile:
            yield "xla"
        if self.mixed_precision:
            yield "bf16"
        if self.init_from:
            yield f"init_from={self.init_from}"


def _joined(values: Iterable[float]) -> str:
    return ",".join(f"{value:g}" for value in values)


def _field(setting: str) -> str:
    """The field of :class:`MemberTrainSpec` that holds a setting of the recipe."""
    return TRAIN_KEYWORDS.get(setting, setting)


def _fail(message: object, cause: BaseException | None = None) -> NoReturn:
    """End the script as ``argparse`` does for a bad argument: one line and status 2."""
    print(f"✗ {message}")
    raise SystemExit(2) from cause


# -- settings from flags and --member-spec -- #

_LISTS = ("asinh_knees", "loss_knees", "loss_knee_weights", "isotropy_scales", "real_equivariance_ramp",
          "real_equivariance_mask")
_TEXTS = ("loss", "knee_loss", "nisp_artefacts", "blank_pixels", "bright_stars", "real_equivariance_tiles")
# Flags that take 1 or 0.
_ONE_OR_ZERO = ("forward_onthefly", "starless", "icnr")
_FLAGS = ("learn_output_knee", "lupton_loss", "brightness_consistency", "noise_texture_jitter",
          "isotropy_per_batch", "xla", "bf16")
_WHOLE_NUMBERS = ("seed", "num_res_blocks", "psf_subset", "crops_per_field", "hr_crop_size",
                  "real_equivariance_batch", "real_equivariance_mask")
_ZERO_IS_UNSET = ("asinh_knee", "bootstrap", "psf_subset", "crops_per_field", "real_equivariance_batch")
# The value of a setting that is empty on the command line or null in the JSON: its default, but no blank
# pixels.
_UNSET = {**TrainingRecipe().settings(), "blank_pixels": "off"}


def _number(name: str, value: Any) -> Any:
    """Text as a number, and a whole float as an int where the setting is a whole number."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if name in _WHOLE_NUMBERS and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _list(name: str, value: Any) -> Any:
    """Comma-separated text, or a list, as a list of numbers; of lists of numbers for the isotropy scales."""
    items = [part for part in value.split(",") if part.strip()] if isinstance(value, str) else value
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{name} must be a list, got {value!r}")
    if name != "isotropy_scales":
        return [_number(name, item) for item in items]
    scales = [item.split(":") if isinstance(item, str) else item for item in items]
    if not all(isinstance(scale, (list, tuple)) for scale in scales):
        raise ValueError(f"{name} must be window:shortest:longest[:weight], got {value!r}")
    return [[_number(name, part) for part in scale] for scale in scales]


def _typed(name: str, value: Any) -> Any:
    """The value of a setting from a flag or the JSON, in the recipe's type and checked."""
    if value is None or (isinstance(value, (str, list, tuple)) and not value):
        value = _UNSET[name]
    elif name in _LISTS:
        value = _list(name, value)
    elif name in _TEXTS:
        value = value.strip() if isinstance(value, str) else value
    elif name in _ONE_OR_ZERO:
        value = bool(value) if value in (0, 1) else value
    elif name not in _FLAGS:
        value = _number(name, value)
        if not isinstance(value, bool) and value == 0 and name in _ZERO_IS_UNSET:
            value = _UNSET[name]
    return check_setting(name, value)


def _run_settings(args: argparse.Namespace, override: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of one member by name: the flags of the run under its own ``--member-spec`` entry.

    The seed and the depth are not among them; they depend on the mode.
    """
    names = [name for name in MEMBER_SPEC_KEYS if name not in {"seed", "num_res_blocks"}]
    settings = {name: _typed(name, override.get(name, getattr(args, name))) for name in names}
    settings["target_psf_fwhm_arcsec"] = _typed("target_psf_fwhm_arcsec", args.target_psf_fwhm_arcsec)
    if settings["learn_output_knee"] and settings["output_knee"] is None:
        settings["output_knee"] = DEFAULT_INIT_KNEE_E
    return settings


def _member_overrides(args: argparse.Namespace, k: int) -> list[dict[str, Any]]:
    """One ``--member-spec`` entry per member, by position; ``{}`` for the members a short list leaves out."""
    if not args.member_spec.strip():
        return [{} for _ in range(k)]
    try:
        spec = json.loads(args.member_spec)
    except json.JSONDecodeError as exc:
        _fail(f"--member-spec is not valid JSON: {exc}", exc)
    if not isinstance(spec, list) or not all(isinstance(entry, dict) for entry in spec):
        _fail("--member-spec must be a JSON LIST of objects (one per member)")
    for i, entry in enumerate(spec):
        # A misspelled key would train the member with the defaults, for days.
        bad = set(entry) - set(MEMBER_SPEC_KEYS)
        if bad:
            _fail(f"--member-spec[{i}]: unknown key(s) {sorted(bad)} (allowed: {sorted(MEMBER_SPEC_KEYS)})")
    return [dict(spec[i]) if i < len(spec) else {} for i in range(k)]


def _milestones(value: str | None, evaluate_every: int) -> tuple[int, ...]:
    """``--milestones`` as sorted steps; a step that no validation reaches is an error."""
    if not value:
        return ()
    try:
        steps = sorted({int(float(step)) for step in str(value).split(",") if step.strip()})
    except ValueError as exc:
        _fail(f"--milestones must be comma-separated steps, got {value!r}", exc)
    bad = [step for step in steps if step <= 0 or step % int(evaluate_every)]
    if bad:
        _fail(f"--milestones {bad} are not positive multiples of --evaluate-every {evaluate_every}")
    return tuple(steps)


# -- member folders -- #

def _has_ckpt(d: str) -> bool:
    return (os.path.isfile(os.path.join(d, "checkpoint"))
            or bool(glob.glob(os.path.join(d, "*.index"))))


def _member_index(name: str) -> int | None:
    tail = str(name).removeprefix("member_")
    return int(tail) if tail.isdigit() else None


def _next_free_name(base: str, *, start_past: int = -1) -> str:
    used = [_member_index(os.path.basename(d)) for d in glob.glob(os.path.join(base, "member_*"))]
    return f"member_{max([start_past, *(i for i in used if i is not None)]) + 1:02d}"


def _claim_fresh_name(base: str, wanted: str | None, *, reserved: Sequence[str]) -> str:
    """Create the folder of a new member and return its name.

    Queued jobs may have been given the same name. Creating the folder is the claim: the job that fails moves
    on, past every name in ``reserved``, until it creates one.
    """
    if wanted:
        try:
            os.makedirs(os.path.join(base, wanted), exist_ok=False)
            return wanted
        except FileExistsError:
            pass
    start_past = max([i for i in map(_member_index, reserved) if i is not None], default=-1)
    while True:
        shifted = _next_free_name(base, start_past=start_past)
        try:
            os.makedirs(os.path.join(base, shifted), exist_ok=False)
        except FileExistsError:
            continue
        if wanted:
            print(f"  ⚠ {wanted} already exists on disk — shifted to {shifted}")
        return shifted


def _wanted_names(args: argparse.Namespace) -> list[str]:
    return [name.strip() for name in args.member_names.split(",") if name.strip()]


def _fresh_names(args: argparse.Namespace, base: str, k: int) -> list[str]:
    """Claim ``k`` new members: those of ``--member-names`` first, then free ones."""
    reserved = _wanted_names(args)[:k]
    wanted = [*reserved, *([None] * (k - len(reserved)))]
    return [_claim_fresh_name(base, name, reserved=reserved) for name in wanted]


def _array_index(args: argparse.Namespace, count: int) -> int | None:
    """The member this process trains in ``--array-task`` mode, else ``None``."""
    if not args.array_task:
        return None
    try:
        index = int(os.environ.get("SLURM_ARRAY_TASK_ID", ""))
    except ValueError as exc:
        _fail("--array-task requires integer SLURM_ARRAY_TASK_ID", exc)
    if not 0 <= index < count:
        _fail(f"SLURM_ARRAY_TASK_ID={index} is outside 0..{count - 1}")
    return index


def _read_origin(member_dir: str | PathLike[str]) -> dict[str, Any]:
    """The member's ``origin.json``, ``{}`` if it has none."""
    try:
        return read_origin(member_dir)
    except (OSError, ValueError) as exc:
        _fail(f"cannot read {os.path.join(member_dir, 'origin.json')}: {exc}", exc)


# -- what a continued member keeps -- #

# The settings that define what a member learns, in the order they are reported. The flags of the run do not
# change them, because the form that continues a member sends only the steps.
_KEPT = ("starless", "loss", "target_psf_fwhm_arcsec", "knee_loss", *_KNEE_LOSS_SETTINGS, "lupton_loss",
         "brightness_consistency", "noise_texture_jitter", "galaxy_blur_prob", "galaxy_blur_fwhm_max",
         "galaxy_flux_scale_prob", "smooth_light_prob", "nisp_artefacts", "blank_pixels", "bright_stars",
         "isotropy_penalty", "isotropy_knee", "isotropy_scales", "isotropy_per_batch", "isotropy_tolerance",
         "real_equivariance", "real_equivariance_tiles", "real_equivariance_batch", "real_equivariance_ramp",
         "real_equivariance_mask", "xla", "bf16")
# Not even a --member-spec entry changes these.
_FIXED = ("starless", "target_psf_fwhm_arcsec")
# Kept when off, too: a member that was trained without them goes on without them.
_KEPT_WHEN_OFF = ("starless", "nisp_artefacts", "blank_pixels", "bright_stars")


def _recorded(name: str, origin: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that a member's ``origin.json`` records."""
    if origin.get("loss_norm") not in (None, *LOSS_NAMES):
        if "loss" not in override:
            raise ValueError(f"{name}: recorded loss {origin['loss_norm']!r} is no longer supported; "
                             "choose one with --member-spec '[{\"loss\": ...}]'")
        origin = {key: value for key, value in origin.items() if key != "loss_norm"}
    try:
        return {"starless": False, "knee_loss": "plain", **recorded_settings(origin)}
    except ValueError as exc:
        raise ValueError(f"{name}: recorded {exc}") from exc


def _is_kept(setting: str, recorded: Mapping[str, Any], override: Mapping[str, Any]) -> bool:
    if setting not in recorded or (setting in override and setting not in _FIXED):
        return False
    if setting in _KEPT_WHEN_OFF:
        return True
    if recorded[setting] is False:
        return False
    if setting in _KNEE_LOSS_SETTINGS and override.get("lupton_loss") is True:
        return False                                    # the Lupton loss replaces them
    switch = SWITCHES.get(setting)
    if switch is None:
        return True
    # A continued member keeps its network, so an entry for a network setting switches nothing.
    return recorded.get(switch) not in OFF and (switch not in override or switch in NETWORK_SETTINGS
                                                or _typed(switch, override[switch]) not in OFF)


def _continue_identity(name: str, member_dir: str | PathLike[str], run: Mapping[str, Any],
                       override: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a continued member's spec that come from its ``origin.json``, and not from the flags.

    ``run`` holds the fields as the run sets them; each one that gives way is reported. ``override`` is the
    member's ``--member-spec`` entry: what it names changes on purpose, except the star regime and the target.
    """
    recorded = _recorded(name, _read_origin(member_dir), override)
    kept = {_field(setting): recorded[setting] for setting in _KEPT if _is_kept(setting, recorded, override)}
    for key, value in kept.items():
        if run.get(key) != value:
            print(f"  ↺ {name}: keeping recorded {key}={value!r} (run-wide value was {run.get(key)!r})")
    return kept


#: Start of the lines that name a recorded value which a continued run does not keep.
CHANGED_PREFIX = "  ↻ "


def _report_changes(spec: MemberTrainSpec, recorded: Mapping[str, Any], batch_size: int) -> None:
    """Print every recorded setting that this run trains with another value."""
    stands_for = {"psf_subset": DEFAULT_PSF_SUBSET}
    for setting, before in recorded.items():
        if setting in NETWORK_SETTINGS or setting in UNRECORDED or setting == "steps":
            continue
        key = _field(setting)
        after = batch_size if setting == "batch_size" else getattr(spec, key)
        if (before or stands_for.get(setting, before)) != (after or stands_for.get(setting, after)):
            print(f"{CHANGED_PREFIX}{spec.name}: changing recorded {key}={before!r} to {after!r}")


# -- specs -- #

def _recorded_network(recorded: Mapping[str, Any]) -> NetworkSettings:
    return NetworkSettings(**{name: recorded[name] for name in NETWORK_SETTINGS if name in recorded})


def _continue_specs(args: argparse.Namespace, base: str, base_seed: int) -> list[MemberTrainSpec]:
    names = [name.strip() for name in args.members.split(",") if name.strip()]
    if not names:
        _fail("--mode continue needs --members")
    target = None if args.target_steps is None else int(args.target_steps)
    extra = 50_000 if args.extra_steps is None else int(args.extra_steps)
    if target is not None and target <= 0:
        _fail("--target-steps must be positive")
    if target is None and extra <= 0:
        _fail("--extra-steps must be positive")
    index = _array_index(args, len(names))
    overrides = _member_overrides(args, len(names))
    specs = []
    for i in range(len(names)) if index is None else [index]:
        name, override = names[i], overrides[i]
        folder = os.path.join(base, name)
        step = checkpoint_step(folder) if _has_ckpt(folder) else None
        if step is None:
            _fail(f"{name}: no checkpoint to continue from in {folder}")
        if target is not None and step >= target:
            print(f"  ✓ {name}: already at step {step:,} (target {target:,}); nothing to train")
            continue
        fields = {_field(key): value for key, value in _run_settings(args, override).items()}
        fields.update(_continue_identity(name, folder, fields, override))
        spec = MemberTrainSpec(
            name=name, seed=_typed("seed", override.get("seed", base_seed + i)), op="continue",
            target_steps=target if target is not None else step + extra,
            run_steps=target - step if target is not None else extra, **fields)
        origin = _read_origin(folder)
        recorded = _recorded(name, origin, override)
        # The flags must describe a possible network even though the member keeps its own.
        network = spec.network()
        spec.recipe(_recorded_network(recorded) if origin else network, batch_size=args.batch_size)
        _report_changes(spec, recorded, args.batch_size)
        specs.append(spec)
    return specs


def _new_specs(args: argparse.Namespace, base: str, base_seed: int) -> list[MemberTrainSpec]:
    k = int(args.count or (1 if args.mode == "fork" else 5))
    index = _array_index(args, k)
    source: dict[str, Any] = {}
    source_network: NetworkSettings | None = None
    if args.mode == "fork":
        if not args.fork_from:
            _fail("--mode fork needs --fork-from")
        member = os.path.join(base, args.fork_from)
        weights = os.path.join(member, "loss_best") if args.fork_track == "loss" else member
        if not _has_ckpt(weights):
            _fail(f"fork source has no checkpoint: {weights}")
        origin = _read_origin(member)
        # The star regime is the task the source has learned, like its network: a fork may change its loss or
        # its data, but a form's default must not turn it into a network that erases stars.
        source = {"init_from": weights, "forked_from": f"{args.fork_from}·{args.fork_track}",
                  "starless": bool(origin.get("starless", False))}
        if origin:
            source_network = _recorded_network(_recorded(args.fork_from, origin, {"loss": None}))
    wanted = _wanted_names(args)
    if index is not None and (len(wanted) != k or len(set(wanted)) != k):
        _fail("array add/fork requires one unique --member-name per task")
    overrides = _member_overrides(args, k)
    specs = []
    for i in range(k) if index is None else [index]:
        override = overrides[i]
        fields = {_field(key): value for key, value in _run_settings(args, override).items()}
        depth = override.get("num_res_blocks", args.num_res_blocks) if args.mode == "add" else None
        spec = MemberTrainSpec(
            name="", seed=_typed("seed", override.get("seed", base_seed + i)), op=args.mode,
            target_steps=int(args.steps), run_steps=int(args.steps),
            num_res_blocks=None if depth is None else _typed("num_res_blocks", depth), **{**fields, **source})
        network = spec.network()
        spec.recipe(source_network or network, batch_size=args.batch_size)
        specs.append(spec)
    # Folders are claimed last, so that a bad setting leaves none behind.
    names = (_fresh_names(args, base, k) if index is None
             else [_claim_fresh_name(base, wanted[index], reserved=wanted)])
    return [replace(spec, name=name) for spec, name in zip(specs, names, strict=True)]


def build_specs(args: argparse.Namespace, base: str | PathLike[str]) -> list[MemberTrainSpec]:
    """Return the jobs of a run, one per member.

    In ``add`` and ``fork`` mode this creates the folders of the new members.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of ``scripts/train_ensemble.py``.
    base : path
        The folder that holds ``member_NN/``.

    Raises
    ------
    SystemExit
        With status 2, after one printed line, if the arguments are not valid. A continued member is judged
        by its recorded settings with the changes of this run on top.
    """
    base_seed = int.from_bytes(os.urandom(4), "little") if args.base_seed < 0 else int(args.base_seed)
    build = _continue_specs if args.mode == "continue" else _new_specs
    try:
        return build(args, os.fspath(base), base_seed)
    except ValueError as exc:
        _fail(exc, exc)


# -- records a run reads -- #

def required_record_names(specs: Collection[MemberTrainSpec]) -> list[str]:
    """Return the names of the record files that these jobs read.

    Every job reads the clean scenes and the validation pair. Only a member that does not observe its scenes
    live needs ``dirty_train``, which a generation for live training does not write. A member that keeps the
    stars is judged against ``hr_validate``, and trains against ``hr_train`` if it is not live.
    """
    names = ["clean_train", "dirty_validate", "clean_validate"]
    if any(not spec.forward_onthefly for spec in specs):
        names.insert(0, "dirty_train")
    if any(not spec.starless for spec in specs):
        names.append("hr_validate")
        if any(not spec.starless and not spec.forward_onthefly for spec in specs):
            names.append("hr_train")
    return names


def _load_json_object_arg(inline_json: str, file_path: str, *, label: str) -> dict[str, Any] | None:
    """A JSON object given as text or as a file, but not both; ``None`` if neither."""
    inline = str(inline_json or "").strip()
    path = str(file_path or "").strip()
    if inline and path:
        raise ValueError(f"{label} JSON and file are mutually exclusive")
    if path:
        try:
            with open(path, encoding="utf-8") as handle:
                inline = handle.read().strip()
        except OSError as exc:
            raise ValueError(f"could not read {label} file {path!r}") from exc
    if not inline:
        return None
    try:
        payload = json.loads(inline)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _find_noise_model(value: Any) -> str | None:
    """The first ``noise_model`` entry anywhere in a nested configuration."""
    if isinstance(value, dict):
        direct = value.get("noise_model")
        if isinstance(direct, str) and direct:
            return direct
        values: Iterable[Any] = value.values()
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return None
    return next((found for nested in values if (found := _find_noise_model(nested))), None)


def _record_noise_model(path: str) -> str | None:
    """The noise model that a record file was generated with, from its provenance."""
    try:
        image = next(iter(ImageSet.read(path, num_images=1)))
        stamp = image.prov_stamp()
        if stamp is None or stamp.produced_by is None:
            return None
        process = default_store().get_or_none(stamp.produced_by)
    except Exception as exc:  # noqa: BLE001 - reported; the callers then refuse to train
        print(f"  ⚠ cannot read noise-model provenance of {path}: {exc}")
        return None
    config = getattr(process, "config", None)
    return _find_noise_model(getattr(config, "fields", None))


def _require_current_validation_noise_model(specs: Iterable[MemberTrainSpec], validation_path: str) -> None:
    """Live training has to validate on records with the noise it trains with."""
    if not any(spec.forward_onthefly for spec in specs):
        return
    observed = _record_noise_model(validation_path)
    if observed != Config.NOISE_MODEL:
        raise ValueError(
            "dirty_validate was generated with noise model "
            f"{observed or 'unrecorded'}, but on-the-fly training uses "
            f"{Config.NOISE_MODEL}; regenerate the validation split")


def _require_matching_record_noise_models(specs: Iterable[MemberTrainSpec], training_path: str,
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
