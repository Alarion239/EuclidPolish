"""Resources for the next run of a step, from the runs of its past."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from euclid_polish.observability.resource_advisor.basis import (
    LEVEL_EXACT,
    LEVEL_SIMILAR,
    MIN_LEVEL_RUNS,
    select_basis,
)
from euclid_polish.observability.resource_advisor.run_usage import (
    _FULL_RUN_STATES,
    OUT_OF_MEMORY,
    TIMEOUT,
    RunUsage,
    _as_runs,
    _clean_units,
)
from euclid_polish.observability.resource_advisor.slurm_text import (
    TIME_CAP_S,
    _gb,
    _human_duration,
    _int,
    _plural,
    format_memory,
    format_time,
    parse_memory_mb,
    parse_time_s,
    round_memory_gb,
    round_time_s,
)
from euclid_polish.observability.resource_advisor.statistics import _round, median, percentile
from euclid_polish.observability.resource_advisor.step_profiles import StepProfile, profile_for

#: ``high`` confidence needs this many runs at ``exact`` / ``similar``.
HIGH_CONFIDENCE_RUNS = 5
#: Headroom over the p90 of memory / time.
HEADROOM = 1.2
#: Time never gets less than this over the p90 estimate.
MIN_TIME_MARGIN_S = 5 * 60
#: An out-of-memory run's request times this is a floor for the next one.
OOM_FLOOR_FACTOR = 1.25
#: A timed-out run that would time out again is given 1.5x its elapsed.
TIMEOUT_BUMP_FACTOR = 1.5
#: CPU steps with a median CPU efficiency below this get fewer CPUs.
CPU_REDUCE_BELOW_EFFICIENCY = 0.35
#: Headroom over the p75 of busy cores when reducing CPUs.
CPU_REDUCE_HEADROOM = 1.3
#: GPU steps are "starved" below this median GPU utilisation (percent) ...
GPU_STARVED_BELOW_UTIL = 60.0
#: ... while their CPUs are this busy (median CPU efficiency).
GPU_STARVED_ABOVE_CPU_EFFICIENCY = 0.75
#: Starved GPU steps get this many times the CPUs their runs had.
GPU_STARVED_CPU_FACTOR = 1.5
#: Per-unit rates come from runs of comparable size: within this factor of
#: the planned work either way (a smoke run's rate is mostly its startup, a
#: big run amortises it).
COMPARABLE_WORK_FACTOR = 4.0
#: At most this many rounds of "change the CPUs, re-match the runs at the
#: new count" (each round only moves the count one way, so it ends sooner).
_MAX_CPU_ROUNDS = 8


#: The resource fields a recommendation covers (the form's names).
RESOURCE_FIELDS = ("n_cpus", "n_gpus", "memory", "time_limit")


GPU_MEMORY_NOTE = (
    "GPU memory is not a signal: TensorFlow preallocates the whole card, so "
    "used GPU memory always reads ~100%."
)


def _clean_current(current: Mapping[str, Any] | None) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in RESOURCE_FIELDS:
        value = (current or {}).get(name)
        text = "" if value is None else str(value).strip()
        out[name] = text or None
    return out


def _fill(current: dict[str, str | None],
          defaults: Mapping[str, Any] | None) -> dict[str, str | None]:
    """``current`` with blanks taken from ``defaults`` (the baseline a
    "keep" rule keeps)."""
    filled = dict(current)
    for name, value in _clean_current(defaults).items():
        if filled.get(name) is None:
            filled[name] = value
    return filled


def _same_value(name: str, current: str | None, recommended: str | None) -> bool:
    """Compare parsed quantities (``"32G"`` == ``"32768M"``), not strings."""
    if current is None or recommended is None:
        return current == recommended
    if name in ("n_cpus", "n_gpus"):
        return _int(current) == _int(recommended)
    if name == "memory":
        a, b = parse_memory_mb(current, bare_unit="G"), parse_memory_mb(recommended, bare_unit="G")
        return a is not None and b is not None and abs(a - b) < 1.0
    a_s, b_s = parse_time_s(current), parse_time_s(recommended)
    return a_s is not None and b_s is not None and abs(a_s - b_s) < 1.0


def recommend(
    step_id: str,
    runs: Iterable[RunUsage | Mapping[str, Any]],
    *,
    params: Mapping[str, Any] | None = None,
    current: Mapping[str, Any] | None = None,
    needs_gpu: bool | None = None,
    fixed_cpus: int | None = None,
    fixed_gpus: int | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resources for the next run of ``step_id`` with task ``params``.

    ``runs`` are ledger rows or :class:`RunUsage` (other steps' are ignored);
    ``current`` the form's ``{n_cpus, n_gpus, memory, time_limit}`` (any may
    be missing: ``defaults`` fill the blanks the "keep" rules keep). Returns
    the API's Recommendation (without ``ok``): ``available`` is false — and
    the current values are echoed — when the step has no usable past run.
    The recommendation is its own recommendation: asking again with its
    resources (after Apply) changes nothing.
    """
    profile = profile_for(step_id)
    params = dict(params or {})
    step_runs = [r for r in _as_runs(runs) if r.step_id == step_id]
    gpu_step = bool(needs_gpu) if needs_gpu is not None else (
        profile.gpu or any((r.gpus or 0) > 0 for r in step_runs))
    form = _clean_current(current)
    base = _fill(form, defaults)
    if fixed_cpus is not None:
        base["n_cpus"] = str(int(fixed_cpus))
    if fixed_gpus is not None:
        base["n_gpus"] = str(int(fixed_gpus))

    planned_units, units_label = profile.work(params)
    key, key_label = profile.similarity(params)
    current_cpus = _int(base.get("n_cpus"))
    basis = select_basis(step_runs, profile, key, key_label, current_cpus)
    notes: list[str] = []
    warnings: list[str] = []
    reasons: dict[str, str] = {}
    if gpu_step:
        notes.append(GPU_MEMORY_NOTE)

    # ---- CPUs --------------------------------------------------------------
    # A new count re-matches the runs at that count (a step whose memory
    # scales with its CPUs has a per-count exact level) until the rule holds
    # there, so memory and time come from runs like the recommended one and
    # asking again after Apply changes nothing.
    rec_cpus = current_cpus
    cpu_note = ""
    if fixed_cpus is None and current_cpus is not None and basis.runs:
        for _ in range(_MAX_CPU_ROUNDS):
            cpus, reason, note = _cpu_rule(basis.runs, gpu_step, rec_cpus)
            if cpus == rec_cpus:
                break
            rec_cpus, reasons["n_cpus"], cpu_note = cpus, reason, note
            basis = select_basis(step_runs, profile, key, key_label, rec_cpus)

    result: dict[str, Any] = {
        "step_id": step_id,
        "available": bool(basis.runs),
        "confidence": "low",
        "resources": dict(base),
        "current": form,
        "changes": [],
        "basis": {
            "level": basis.level,
            "level_label": basis.level_label,
            "n_runs": len(basis.runs),
            "jobids": [r.jobid for r in basis.runs],
            "units": _clean_units(planned_units),
            "units_label": units_label,
            "rate_s_per_unit": None,
        },
        "notes": notes,
        "warnings": warnings,
    }
    if not basis.runs:
        notes.append("No completed, out-of-memory or timed-out run of this step yet: "
                     "nothing to learn from.")
        return result

    n = len(basis.runs)
    if basis.fell_back and basis.level is not None:
        notes.append(f"Fewer than {MIN_LEVEL_RUNS} runs at the closest match: "
                     f"using {basis.level_label}.")
    if cpu_note:
        notes.append(cpu_note)
    if fixed_cpus is not None:
        reasons["n_cpus"] = "fixed for this step"
    if fixed_gpus is not None:
        reasons["n_gpus"] = "fixed for this step"
    if rec_cpus is not None:
        result["resources"]["n_cpus"] = str(rec_cpus)

    # ---- memory ------------------------------------------------------------
    memory_mb, memory_reason = _recommend_memory(basis.runs, profile, rec_cpus)
    if memory_mb is not None:
        result["resources"]["memory"] = format_memory(round_memory_gb(memory_mb))
        reasons["memory"] = memory_reason

    # ---- time --------------------------------------------------------------
    time_s, time_reason, rate = _recommend_time(
        basis.runs, planned_units, units_label, profile, rec_cpus, notes, warnings)
    if time_s is not None:
        result["resources"]["time_limit"] = format_time(time_s)
        reasons["time_limit"] = time_reason
        result["basis"]["rate_s_per_unit"] = _round(rate, 6)

    # ---- confidence ----------------------------------------------------------
    # A step without a key has one kind of run: its step level is "similar".
    alike = basis.level in (LEVEL_EXACT, LEVEL_SIMILAR) or not key
    units_known = rate is not None or not profile.has_units
    if n >= HIGH_CONFIDENCE_RUNS and alike and units_known:
        result["confidence"] = "high"
    elif n >= MIN_LEVEL_RUNS:
        result["confidence"] = "medium"
    if n < MIN_LEVEL_RUNS:
        warnings.append(f"Only {_plural(n, 'past run')} to learn from: treat this as a rough guide.")

    for name in RESOURCE_FIELDS:
        recommended = result["resources"].get(name)
        if recommended is None or _same_value(name, form.get(name), recommended):
            continue
        result["changes"].append({
            "field": name,
            "current": form.get(name),
            "recommended": recommended,
            "reason": reasons.get(name) or "the current field is blank",
        })
    return result


def _cpu_rule(runs: Sequence[RunUsage], gpu_step: bool, cpus: int) -> tuple[int, str, str]:
    """``(cpus, reason, note)`` the basis ``runs`` suggest for a form asking
    ``cpus``; the count unchanged (and blank texts) when the rule keeps it.

    A CPU step whose median efficiency is below 35% gets the p75 of its busy
    cores + 30%. A GPU step never loses CPUs; a starved one (GPU mostly idle
    while its CPUs are busy) gets 1.5x the CPUs its runs had, so asking again
    with that count keeps it.
    """
    full = [r for r in runs if r.state in _FULL_RUN_STATES] or list(runs)
    eff = median(r.cpu_efficiency for r in full)
    if eff is None:
        return cpus, "", ""
    if not gpu_step:
        busy = percentile((r.cores_used for r in full), 75)
        if busy is None or eff >= CPU_REDUCE_BELOW_EFFICIENCY:
            return cpus, "", ""
        fewer = max(1, math.ceil(busy * CPU_REDUCE_HEADROOM - 1e-9))
        if fewer >= cpus:
            return cpus, "", ""
        return fewer, (f"median CPU efficiency {eff:.0%} over {_plural(len(full), 'run')}: "
                       f"p75 {busy:.1f} cores busy (+30%)"), "Fewer CPUs may lengthen the run."
    util = median(r.gpu_util for r in full)
    had = median(r.cpus for r in full)
    if (util is None or had is None or util >= GPU_STARVED_BELOW_UTIL
            or eff <= GPU_STARVED_ABOVE_CPU_EFFICIENCY):
        return cpus, "", ""
    more = math.ceil(had * GPU_STARVED_CPU_FACTOR - 1e-9)
    if more <= cpus:
        return cpus, "", ""
    return more, (f"median GPU utilisation {util:.0f}% while CPU efficiency is {eff:.0%} "
                  f"over {_plural(len(full), 'run')} at {had:g} CPUs (×1.5)"), (
        "GPU waits on the input pipeline (starved): add CPUs.")


def _recommend_memory(runs: Sequence[RunUsage], profile: StepProfile,
                      cpus: int | None) -> tuple[float | None, str]:
    """``(MB before rounding, reason)``; ``(None, "")`` without evidence.

    p90 of the completed / timed-out runs' peaks × 1.2; every out-of-memory
    run of the basis sets a floor of its request × 1.25. Both are per CPU
    (× ``cpus``) when the step's memory scales with its CPUs.
    """
    per_cpu = profile.memory_scales_with_cpus and cpus is not None
    full = [r for r in runs if r.state in _FULL_RUN_STATES and r.peak_mem_mb is not None]
    ooms = [r for r in runs if r.state == OUT_OF_MEMORY and r.req_memory_mb is not None]
    if per_cpu:
        full = [r for r in full if r.cpus]
        ooms = [r for r in ooms if r.cpus]

    def scaled(r: RunUsage, mb: float) -> float:
        return mb / r.cpus * cpus if per_cpu and r.cpus and cpus is not None else mb

    peak = percentile((scaled(r, r.peak_mem_mb) for r in full if r.peak_mem_mb is not None), 90)
    floor = max((scaled(r, r.req_memory_mb) * OOM_FLOOR_FACTOR
                 for r in ooms if r.req_memory_mb is not None), default=None)
    if peak is None and floor is None:
        return None, ""
    parts: list[str] = []
    if peak is not None:
        asked = median(r.req_memory_mb for r in full)
        if per_cpu:
            per = percentile((r.peak_mem_mb / r.cpus for r in full
                              if r.peak_mem_mb is not None and r.cpus), 90) or 0.0
            parts.append(f"p90 peak {per / 1024:.2f} GB/CPU × {cpus} CPUs = {_gb(peak)} "
                         f"over {_plural(len(full), 'run')} (+20%)")
        else:
            of = f" of {_gb(asked)}" if asked else ""
            parts.append(f"p90 peak {_gb(peak)}{of} over {_plural(len(full), 'run')} (+20%)")
    if ooms:
        worst = max(ooms, key=lambda r: r.req_memory_mb or 0.0)
        parts.append(f"{_plural(len(ooms), 'OOM')} at up to {_gb(worst.req_memory_mb or 0.0)}"
                     + (f" ({worst.cpus} CPUs)" if per_cpu else ""))
    mb = max(v for v in (peak * HEADROOM if peak is not None else None, floor) if v is not None)
    return mb, "; ".join(parts)


def _comparable(runs: Sequence[RunUsage], planned_units: float) -> list[RunUsage]:
    """The runs whose work is within :data:`COMPARABLE_WORK_FACTOR` of the plan."""
    lo, hi = planned_units / COMPARABLE_WORK_FACTOR, planned_units * COMPARABLE_WORK_FACTOR
    return [r for r in runs if r.units and lo <= r.units <= hi]


def _recommend_time(runs: Sequence[RunUsage], planned_units: float | None, units_label: str,
                    profile: StepProfile, cpus: int | None, notes: list[str],
                    warnings: list[str]) -> tuple[float | None, str, float | None]:
    """``(seconds, reason, p90 rate or None)``; ``(None, "", None)`` without
    evidence. Appends the units / timeout / cap notes and warnings.

    The per-unit rate is over the runs of comparable size (all sizes when
    none is). On a step whose time scales with its CPUs, a run measured at
    more than the planned ``cpus`` counts as ``elapsed × its CPUs / cpus``.
    """
    timed = [r for r in runs if r.state in _FULL_RUN_STATES and r.elapsed_s]
    if not timed:
        return None, "", None

    def stretch(r: RunUsage) -> float:
        if not profile.time_scales_with_cpus or not r.cpus or not cpus:
            return 1.0
        return max(1.0, r.cpus / cpus)

    def elapsed(r: RunUsage) -> float:
        return (r.elapsed_s or 0.0) * stretch(r)

    with_units = [r for r in timed if r.units]
    per_unit = planned_units is not None and bool(with_units)
    rate: float | None = None
    if per_unit and planned_units is not None:
        used = _comparable(with_units, planned_units)
        if not used:
            used = with_units
            notes.append(f"No past run within {COMPARABLE_WORK_FACTOR:g}× of the planned work: "
                         "the time rate mixes runs of every size.")

        def needed(r: RunUsage) -> float:
            """What ``r`` would take for the planned work (at the planned CPUs)."""
            return elapsed(r) / (r.units or 1.0) * planned_units

        rate = percentile((elapsed(r) / (r.units or 1.0) for r in used), 90) or 0.0
        estimate = rate * planned_units
        unit = units_label[:-1] if units_label.endswith("s") else units_label
        of = " of comparable size" if len(used) < len(with_units) else ""
        reason = (f"p90 {rate:.3g} s/{unit} × {_clean_units(planned_units):,} {units_label} = "
                  f"{_human_duration(estimate)} over {_plural(len(used), 'run')}{of}")
    else:
        if profile.has_units:
            notes.append(
                "Units unknown for this plan (cache-first resume / continue to target): "
                "time from whole-run elapsed." if planned_units is None else
                "No past run with a known amount of work: time from whole-run elapsed.")
        used = timed
        needed = elapsed
        estimate = percentile((elapsed(r) for r in used), 90) or 0.0
        reason = f"p90 elapsed {_human_duration(estimate)} over {_plural(len(used), 'run')}"
    if any(stretch(r) > 1.0 for r in used):
        reason += f", runs at more CPUs stretched to {cpus}"
    seconds = max(estimate * HEADROOM, estimate + MIN_TIME_MARGIN_S)
    # A timed-out run is a lower bound: if it would time out again under the
    # (rounded) recommendation, give it 1.5x what it already ran.
    timeouts = [needed(r) for r in used if r.state == TIMEOUT]
    reason += " (+20%, at least +5 min)"
    if timeouts:
        reason += f"; {_plural(len(timeouts), 'timeout')}"
        longest = max(timeouts)
        if longest >= round_time_s(seconds):
            seconds = longest * TIMEOUT_BUMP_FACTOR
            warnings.append(
                f"A past run timed out after the equivalent of {_human_duration(longest)}: "
                "bumped to 1.5× that.")
    if seconds > TIME_CAP_S:
        warnings.append(f"Capped at {format_time(TIME_CAP_S)} (the partition limit); "
                        "the run may need more.")
    return round_time_s(seconds), reason, rate
