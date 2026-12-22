"""What the parameters of a pipeline step say about the work of a run and its likeness to others."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from euclid_polish.io.tolerant import truthy
from euclid_polish_lab.observability.resource_advisor.slurm_text import parse_float, parse_int

Key = tuple[Any, ...]


@dataclass(frozen=True)
class StepProfile:
    """How a step's task params translate into work and similarity.

    ``units(params)`` is the amount of work (scales time; ``None`` = unknown
    for this plan), ``key(params)`` a categorical similarity key plus its
    human label. ``memory_scales_with_cpus``: the step runs one worker per
    CPU, so memory is compared per CPU. ``time_scales_with_cpus``: those
    workers share the work, so a run measured at more CPUs than planned is
    stretched by the ratio (never shrunk: fewer CPUs is slower, more is not
    reliably faster). ``gpu``: a GPU step (historical steps no longer in the
    registry fall back to this). ``time_needs_units``: without the amount of work
    there is no time advice, because whole runs of past lengths say nothing.
    """

    units: Callable[[Mapping[str, Any]], float | None] | None = None
    units_label: str = ""
    key: Callable[[Mapping[str, Any]], tuple[Key, str]] | None = None
    memory_scales_with_cpus: bool = False
    time_scales_with_cpus: bool = False
    gpu: bool = False
    time_needs_units: bool = False

    @property
    def has_units(self) -> bool:
        return self.units is not None

    def work(self, params: Mapping[str, Any]) -> tuple[float | None, str]:
        """``(units, units_label)`` of a run with ``params``."""
        if self.units is None:
            return None, self.units_label
        try:
            units = self.units(params)
        except (TypeError, ValueError, AttributeError):
            units = None
        return (units if units is not None and units > 0 else None), self.units_label

    def similarity(self, params: Mapping[str, Any]) -> tuple[Key, str]:
        """``(key, key_label)``; ``((), "")`` for a step without a key."""
        if self.key is None:
            return (), ""
        try:
            return self.key(params)
        except (TypeError, ValueError, AttributeError):
            return ("?",), "unreadable params"


_SPLIT_COUNT_PARAM = {"train": "n_train", "validate": "n_valid", "test": "n_test"}
_SPLIT_ALIASES = {"train": "train", "validate": "validate", "valid": "validate",
                  "val": "validate", "test": "test"}
_SPLITS = ("train", "validate", "test")


def _split_list(value: Any) -> list[str]:
    items = value if isinstance(value, list) else str(value or "").split(",")
    return [s for s in dict.fromkeys(_SPLIT_ALIASES.get(str(i).strip().lower(), "")
                                     for i in items) if s]


def _synthetic_plan(params: Mapping[str, Any]) -> tuple[str, list[str]]:
    """``("all" | "splits" | "resume", splits)`` of a generation run.

    ``regenerate_splits`` and ``force`` are the structured knobs; an older
    submission may carry them only in ``extra_flags`` (``--force``,
    ``--regenerate-splits[=]a,b``), which ``run_pipeline.py`` honours too.
    """
    force = truthy(params.get("force"))
    splits = _split_list(params.get("regenerate_splits"))
    if not force and not splits:
        try:
            tokens = shlex.split(str(params.get("extra_flags") or ""))
        except ValueError:
            tokens = []
        for i, token in enumerate(tokens):
            if token == "--force":
                force = True
            elif token.startswith("--regenerate-splits="):
                splits = _split_list(token.split("=", 1)[1])
            elif token == "--regenerate-splits" and i + 1 < len(tokens):
                splits = _split_list(tokens[i + 1])
    if force or set(splits) == set(_SPLITS):
        return "all", list(_SPLITS)
    if splits:
        return "splits", [s for s in _SPLITS if s in splits]
    return "resume", []


def _synthetic_units(params: Mapping[str, Any]) -> float | None:
    """Images actually generated: the regenerated splits' scene counts
    (``None`` for a cache-first resume, whose work depends on the cache)."""
    mode, splits = _synthetic_plan(params)
    if mode == "resume":
        return None
    counts = [parse_int(params.get(_SPLIT_COUNT_PARAM[s])) for s in splits]
    if any(c is None for c in counts):
        return None
    return float(sum(c for c in counts if c is not None))


def _synthetic_key(params: Mapping[str, Any]) -> tuple[Key, str]:
    mode, splits = _synthetic_plan(params)
    what = mode if mode != "splits" else ",".join(sorted(splits))
    image_size = parse_int(params.get("image_size"))
    onthefly = truthy(params.get("onthefly_train"))
    label = {"all": "all splits", "resume": "cache-first resume"}.get(mode, "+".join(splits))
    parts = [label]
    if image_size is not None:
        parts.append(f"{image_size} px")
    if onthefly:
        parts.append("on-the-fly train")
    return (what, image_size, onthefly), " · ".join(parts)


def _ensemble_mode(params: Mapping[str, Any]) -> str:
    return str(params.get("mode") or "add").strip().lower() or "add"


def _ensemble_units(params: Mapping[str, Any]) -> float | None:
    """Training steps per member (= per array task)."""
    if _ensemble_mode(params) == "continue":
        basis = str(params.get("continue_basis") or "extra").strip().lower()
        if basis != "extra":
            return None  # up to an absolute target: depends on each member's step
        return parse_float(params.get("extra_steps"))
    return parse_float(params.get("steps"))


def _member_spec(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = params.get("member_spec")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError:
            raw = []
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _ensemble_key(params: Mapping[str, Any]) -> tuple[Key, str]:
    kind = "continue" if _ensemble_mode(params) == "continue" else "new"
    batch_size = parse_int(params.get("batch_size"))
    hr_crop = parse_int(params.get("hr_crop_size"))
    spec = _member_spec(params)
    run_blocks = parse_int(params.get("num_res_blocks"))
    blocks = {parse_int(item.get("num_res_blocks")) or run_blocks for item in spec} or {run_blocks}
    depth = tuple(sorted(blocks, key=lambda b: (b is None, b or 0)))
    multi_knee = bool(str(params.get("asinh_knees") or "").strip()) or any(
        item.get("asinh_knees") not in (None, "", []) for item in spec)
    no_batch = "batch not recorded" if "_source" in params else "default batch"
    parts = ["new members" if kind == "new" else "continue",
             f"batch {batch_size}" if batch_size is not None else no_batch,
             "/".join(str(b) if b is not None else "default" for b in depth) + " blocks",
             "multi-knee" if multi_knee else "single knee"]
    if hr_crop is not None:
        parts.append(f"crop {hr_crop}")
    return (kind, batch_size, depth, multi_knee, hr_crop), " · ".join(parts)


def _steps_units(params: Mapping[str, Any]) -> float | None:
    return parse_float(params.get("steps"))


PROFILES: dict[str, StepProfile] = {
    "synthetic_generate": StepProfile(
        units=_synthetic_units, units_label="images", key=_synthetic_key,
        # One generation worker per CPU: ≈1.5 GB each (15 GB @ 10, 29–31 @ 20),
        # and validate+test takes ~2x longer at 10 CPUs than at 32.
        memory_scales_with_cpus=True, time_scales_with_cpus=True),
    "ensemble_train": StepProfile(
        units=_ensemble_units, units_label="steps", key=_ensemble_key, gpu=True, time_needs_units=True),
    "train": StepProfile(units=_steps_units, units_label="steps", gpu=True),
    "lensfinder_train": StepProfile(units=_steps_units, units_label="steps", gpu=True),
    "lens_isolation_train": StepProfile(units=_steps_units, units_label="steps", gpu=True),
}
_GENERIC_PROFILE = StepProfile()


def profile_for(step_id: str) -> StepProfile:
    """The step's profile (every other step: no units, empty key)."""
    return PROFILES.get(step_id, _GENERIC_PROFILE)
