"""The words for one line about a run of the job log, and for why it failed.

A training run is named by its models, its steps and only what differs from the recipe that Models › Train
starts such a model with (:func:`~euclid_polish_lab.web.steps.training_settings.recipe_of`):
:class:`~euclid_polish_lab.web.helpers.training_jobs.Summaries` resolves the settings of each model and puts
the line together. A setting that nothing records is not mentioned.

A failure sentence states what the accounting recorded; a run whose cause it did not record has none.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish.training.kinds import EUCLID_POLISH, POLISH
from euclid_polish.training.settings import FACTS, GROUP_OF
from euclid_polish_lab.observability.resource_advisor.slurm_text import parse_memory_mb, parse_time_s
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS
from euclid_polish_lab.web.steps.task_params import TaskParamError, is_blank
from euclid_polish_lab.web.steps.training_settings import ASKED_FOR, SETTING_PARAMS, recipe_forms, recipe_of

#: A summary names at most this many differences and counts the rest.
MAX_DIFFERENCES = 6
KIND_NAMES = {POLISH: "POLISH", EUCLID_POLISH: "EuclidPOLISH"}
_PARAMS = {param.name: param for param in SETTING_PARAMS}
#: The word for a setting in a summary; one that is not listed is named by its key.
WORDS = {
    "num_res_blocks": "depth", "batch_size": "batch", "asinh_knee": "knee", "asinh_knees": "knees",
    "output_knee": "output knee",
    "icnr": "ICNR", "loss_floor": "loss floor", "scored_knees": "scored knees", "galaxy_blur_prob": "blur",
    "galaxy_blur_fwhm_max": "blur FWHM",
    "galaxy_flux_scale_prob": "flux scaling", "smooth_light_prob": "smooth light",
    "isotropy_penalty": "isotropy", "real_equivariance": "equivariance", "psf_warp_prob": "PSF warp",
    "saturation_mask_prob": "saturation mask", "noise_texture_jitter": "noise jitter",
    "real_equivariance_artefacts": "equivariance artifacts", "nisp_artefacts": "NISP artifacts",
    "blank_pixels": "blank pixels", "bright_stars": "bright stars",
    "lr_pixels": "LR pixels", "source_noise": "source noise", "defect_rates": "defect rates",
    "psf_warp_center": "PSF warp center", "psf_negative_pixels": "negative PSF pixels",
    "psf_wings": "PSF wings",
    "star_positions": "star positions", "test_sources": "test sources",
    "target_psf_fwhm_arcsec": "target PSF", "hr_crop_size": "crop",
}
#: The groups whose settings say what a run made. The schedule and the execution say how it ran.
_TELLING = ("network", "loss", "penalties", "observation", "scene")


# ── words ───────────────────────────────────────────────────────────────────


def step_count(steps: int) -> str:
    """``200k``, ``1.5M`` or ``500``."""
    if steps >= 1_000_000:
        return f"{steps / 1_000_000:g}M"
    return f"{steps / 1000:g}k" if steps >= 1000 else str(steps)


def model_numbers(names: Sequence[str]) -> str:
    """``"258"``, ``"199–202, 205"``; a name that is not ``member_<n>`` as it is."""
    numbered = [re.fullmatch(r"member_0*(\d+)", str(name)) for name in names]
    if not all(numbered):
        return ", ".join(map(str, names))
    values = sorted({int(found.group(1)) for found in numbered if found})
    parts: list[str] = []
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[j] + 1:
            j += 1
        parts += [f"{values[i]}–{values[j]}"] if j - i >= 2 else [str(v) for v in values[i:j + 1]]
        i = j + 1
    return ", ".join(parts)


def difference_text(name: str, value: Any, base: Any) -> str:
    word = WORDS.get(name, name.replace("_", " "))
    if name == "forward_onthefly":
        return "live forward model" if value else "stored records"
    if isinstance(value, bool):
        return f"{word} {'on' if value else 'off'}"
    if name == "loss":
        return str(value).upper()
    if name == "asinh_knees" and isinstance(value, tuple):
        return f"{len(value)} knees" if len(value) != len(base or ()) else "other knees"
    if isinstance(value, (int, float)):
        return f"{word} {value:g}"
    return f"{word} {value}" if isinstance(value, str) else f"other {word}"


def retired_words(item: str) -> tuple[str, str]:
    """``(words, setting)`` for a retired ``name=value``; a long value is left out."""
    name, _, value = item.partition("=")
    if name == "learn_output_knee":
        return "several knees without a learned one (retired)", "output knee"
    word = WORDS.get(name, name.replace("_", " "))
    return f"{word}{f' {value}' if len(value) <= 16 else ''} (retired)", word


def listed(parts: Sequence[str]) -> str:
    shown = list(parts[:MAX_DIFFERENCES])
    more = len(parts) - len(shown)
    return ", ".join(shown + ([f"+{more} more"] if more > 0 else []))


# ── training ────────────────────────────────────────────────────────────────


def network_of(values: Mapping[str, Any]) -> str | None:
    """POLISH or EuclidPOLISH, or None when the settings do not say (or are those of a retired network)."""
    if tolerant.truthy(values.get("learn_output_knee")):
        return EUCLID_POLISH
    knees = values.get("asinh_knees")
    knees = tolerant.comma_list(knees) if isinstance(knees, str) else (knees or [])
    if len(knees) > 1:
        return None
    return POLISH if values.get("loss") or values.get("asinh_knee") else None


def _setting(name: str, raw: Any) -> Any:
    """``raw`` in the type of the recipe; None for a value that cannot be read."""
    param = _PARAMS.get(name)
    if param is None or is_blank(raw):
        return None
    with contextlib.suppress(TaskParamError, ValueError, TypeError):
        return param.read(raw)
    return None


def differences(kind: str, values: Mapping[str, Any]) -> dict[str, str]:
    """``{setting: words}`` of the recorded ``values`` that differ from the recipe of ``kind``."""
    recipe = recipe_of(kind).settings()
    telling = set(recipe_forms()[kind]["settings"]) - {ASKED_FOR}
    telling |= {name for name in _PARAMS if GROUP_OF[name] in ("observation", "scene")}
    found: dict[str, str] = {}
    # The batch size is the one setting of how a run ran that changes what it made.
    for name in (name for name in _PARAMS if name == "batch_size"
                 or (name in telling and GROUP_OF[name] in _TELLING)):
        value = _setting(name, values.get(name))
        switch = FACTS[name].switch
        if value is None or (switch and not (_setting(switch, values.get(switch)) or recipe[switch])):
            continue
        base = recipe[name] if recipe[name] is not None else FACTS[name].stands_for
        if value != base:
            found[name] = difference_text(name, value, base)
    return found


# ── the other steps ─────────────────────────────────────────────────────────


def other_step_summary(step_id: str, params: Mapping[str, Any]) -> str:
    """The step and the task params that differ from its defaults; empty for a step no longer registered."""
    step = STEPS.by_id.get(step_id)
    if step is None:
        return ""
    changed = []
    for param in step.task_params:
        raw = params.get(param.name)
        if param.default is None or is_blank(raw):
            continue
        with contextlib.suppress(TaskParamError, ValueError, TypeError):
            if (value := param.parse(raw)) != param.default:
                changed.append(difference_text(param.name, value, param.default))
    return " · ".join(part for part in (step.label, listed(changed)) if part)


# ── failures ────────────────────────────────────────────────────────────────


def duration_text(seconds: float) -> str:
    """``45 s``, ``7 m``, ``12 h 27 m``."""
    if seconds < 60:
        return f"{int(seconds)} s"
    hours, minutes = divmod(round(seconds / 60), 60)
    if not hours:
        return f"{minutes} m"
    return f"{hours} h {minutes} m" if minutes else f"{hours} h"


def _memory_text(mb: float) -> str:
    """``500 MB``, ``32 GB``."""
    return f"{mb:.0f} MB" if mb < 1024 else f"{mb / 1024:.0f} GB"


def _out_of_memory(row: Mapping[str, Any], after: str) -> str:
    used = max(filter(None, (tolerant.finite(row.get(key))
                             for key in ("max_rss_mb", "jobstats_cpu_memory_used_mb"))), default=None)
    asked = tolerant.finite(row.get("alloc_memory_mb")) or parse_memory_mb(str(row.get("req_memory") or ""))
    if used and asked and used >= 0.95 * asked:
        unit, size = ("MB", 1) if asked < 1024 else ("GB", 1024)
        detail = f": used {used / size:.0f} of {asked / size:.0f} {unit}"
    elif used and asked and used >= 0.05 * asked:
        # The peak is sampled, so it can miss the last growth that ended the job.
        detail = f": asked for {_memory_text(asked)} (peak recorded {_memory_text(used)})"
    else:
        # A peak near zero was sampled before the job grew: it says nothing.
        detail = f": asked for {_memory_text(asked)}" if asked else ""
    return f"Out of memory{detail}{after}"


def _timed_out(row: Mapping[str, Any], _after: str) -> str:
    limit = parse_time_s(str(row.get("req_time_limit") or ""))
    return f"Hit the {duration_text(limit)} limit" if limit else "Hit the time limit"


def _failed(row: Mapping[str, Any], _after: str) -> str | None:
    """A sentence for the exit codes that have a fixed meaning; None for any other."""
    code, _, signal = str(row.get("exit_code") or "").partition(":")
    # Only the training script documents what its status 2 means; Python itself exits 2 for a script that
    # it cannot open.
    if code == "2" and row.get("step_id") == "ensemble_train":
        return ("Exit 2: the training script stopped before training: its arguments or the training records "
                "were not usable")
    if code == "126":
        return "Exit 126: a command of the job could not be run"
    if code == "127":
        return "Exit 127: a command of the job was not found"
    return f"Stopped by signal {signal}" if code == "0" and signal not in ("", "0") else None


_FAILURES: dict[str, Callable[[Mapping[str, Any], str], str | None]] = {
    "OUT_OF_MEMORY": _out_of_memory,
    "TIMEOUT": _timed_out,
    "FAILED": _failed,
    "NODE_FAIL": lambda _row, after: f"The compute node failed{after}",
    "BOOT_FAIL": lambda _row, _after: "The compute node did not start",
    "PREEMPTED": lambda _row, after: f"Preempted by another job{after}",
    "CANCELLED": lambda _row, after: f"Cancelled{after}",
}


def failure_sentence(row: Mapping[str, Any], state: str) -> str | None:
    """Why the run ``row`` of the job log, shown in ``state``, did not complete; None when that is unknown
    or it did."""
    explain = _FAILURES.get(state)
    if explain is None:
        return None
    elapsed = tolerant.finite(row.get("elapsed_seconds"))
    return explain(row, f" after {duration_text(elapsed)}" if elapsed else "")
