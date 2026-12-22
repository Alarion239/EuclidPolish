"""Resources for the next run of a step, from the runs of its past."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

from euclid_polish_lab.observability.resource_advisor.basis import (
    LEVEL_EXACT,
    LEVEL_SIMILAR,
    LEVEL_STEP,
    MAX_BASIS_RUNS,
    MIN_LEVEL_RUNS,
    Basis,
    select_basis,
)
from euclid_polish_lab.observability.resource_advisor.run_usage import (
    FULL_RUN_STATES,
    OUT_OF_MEMORY,
    TIMEOUT,
    RunUsage,
    as_runs,
    newest_first,
    whole_if_exact,
)
from euclid_polish_lab.observability.resource_advisor.slurm_text import (
    TIME_CAP_S,
    format_memory,
    format_time,
    gigabytes,
    human_duration,
    parse_int,
    parse_memory_mb,
    parse_time_s,
    plural,
    round_memory_gb,
    round_time_s,
)
from euclid_polish_lab.observability.resource_advisor.statistics import median, percentile, rounded
from euclid_polish_lab.observability.resource_advisor.step_profiles import Key, StepProfile, profile_for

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
#: The time comes from the runs of the chosen partition when there are at least this many.
MIN_PARTITION_RUNS = 2
#: One step down, when the time was measured on another partition.
_LESS_SURE = {"high": "medium", "medium": "low", "low": "low"}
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
        return parse_int(current) == parse_int(recommended)
    if name == "memory":
        a, b = parse_memory_mb(current, bare_unit="G"), parse_memory_mb(recommended, bare_unit="G")
        return a is not None and b is not None and abs(a - b) < 1.0
    a_s, b_s = parse_time_s(current), parse_time_s(recommended)
    return a_s is not None and b_s is not None and abs(a_s - b_s) < 1.0


@dataclass(frozen=True)
class _Plan:
    """The run to advise on."""

    step_id: str
    profile: StepProfile
    gpu_step: bool
    units: float | None
    units_label: str
    key: Key
    key_label: str

    @classmethod
    def of(
        cls, step_id: str, params: dict[str, Any], runs: Sequence[RunUsage], needs_gpu: bool | None
    ) -> _Plan:
        profile = profile_for(step_id)
        units, units_label = profile.work(params)
        key, key_label = profile.similarity(params)
        if needs_gpu is None:
            needs_gpu = profile.gpu or any((r.gpus or 0) > 0 for r in runs)
        return cls(step_id, profile, bool(needs_gpu), units, units_label, key, key_label)

    def basis(self, runs: Sequence[RunUsage], cpus: int | None) -> Basis:
        return select_basis(runs, self.profile, self.key, self.key_label, cpus)


@dataclass(frozen=True)
class _Advice:
    """One resource: the form's text, why, and what else the user should know."""

    value: str
    reason: str = ""
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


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
    partition: str | None = None,
    cloned_job: str | None = None,
    max_time_s: float | None = None,
) -> dict[str, Any]:
    """Resources for the next run of ``step_id`` with task ``params``.

    Parameters
    ----------
    step_id : str
        Pipeline step.
    runs : iterable of RunUsage or mapping
        Ledger rows; those of other steps are ignored.
    params : mapping, optional
        Task parameters of the planned run.
    current : mapping, optional
        The form's ``{n_cpus, n_gpus, memory, time_limit}``; any may be missing.
    needs_gpu : bool, optional
        Whether the step uses a GPU (default: what its profile and past runs say).
    fixed_cpus, fixed_gpus : int, optional
        Counts that the step does not let the user change.
    defaults : mapping, optional
        Values of the blank fields of ``current``.
    partition : str, optional
        The partition of the planned run. The time then comes from the runs on it when there are
        :data:`MIN_PARTITION_RUNS`; otherwise the confidence is one step lower and ``measured_on`` names the
        partitions the time was measured on. Memory and CPUs use the runs of every partition.
    cloned_job : str, optional
        The job the planned run repeats. If it ran out of memory, its request is a floor for the memory.
    max_time_s : float, optional
        The longest time the partition allows.

    Returns
    -------
    dict
        The API's Recommendation without ``ok``. ``available`` is false, and the current values come back,
        when the step has no usable past run. The advice is stable: asking again with its own resources
        changes nothing.
    """
    step_runs = [r for r in as_runs(runs) if r.step_id == step_id and r.settings_recorded]
    plan = _Plan.of(step_id, dict(params or {}), step_runs, needs_gpu)
    form = _clean_current(current)
    resources = _fill(form, defaults)
    for name, fixed in (("n_cpus", fixed_cpus), ("n_gpus", fixed_gpus)):
        if fixed is not None:
            resources[name] = str(int(fixed))

    cpus, cpu_advice, basis = _settle_cpus(
        plan, step_runs, parse_int(resources.get("n_cpus")), fixed=fixed_cpus is not None)
    notes = [GPU_MEMORY_NOTE] if plan.gpu_step else []
    warnings: list[str] = []
    result: dict[str, Any] = {
        "step_id": step_id,
        "available": bool(basis.runs),
        "confidence": "low",
        "resources": resources,
        "current": form,
        "changes": [],
        "basis": _describe_basis(plan, basis, partition),
        "measured_on": None,
        "notes": notes,
        "warnings": warnings,
    }
    if not basis.runs:
        notes.append("No completed, out-of-memory or timed-out run of this step yet: "
                     "nothing to learn from.")
        return result
    if basis.fell_back:
        notes.append(f"Fewer than {MIN_LEVEL_RUNS} runs at the closest match: "
                     f"using {basis.level_label}.")

    timed, measured_on, where = _time_runs(plan, step_runs, basis, cpus, partition)
    bound = _lower_bound(plan, step_runs)
    if plan.units is None and plan.profile.time_needs_units:
        time_advice, rate, time_runs = None, None, 0
        notes.append("The number of steps to train is not known, so there is no time advice.")
    else:
        cap = None if max_time_s is None else (max_time_s, partition)
        time_advice, rate, time_runs = _recommend_time(
            timed.runs, plan, cpus, where, on_partition=bool(where) and measured_on is None, bound=bound,
            cap=cap)
    advice = {
        "n_cpus": cpu_advice,
        "n_gpus": None if fixed_gpus is None else _Advice(str(int(fixed_gpus)), "fixed for this step"),
        "memory": _recommend_memory(basis.runs, plan.profile, cpus,
                                    _memory_floors(plan, step_runs, cloned_job)),
        "time_limit": time_advice,
    }
    for name, item in advice.items():
        if item is not None:
            resources[name] = item.value
            notes.extend(item.notes)
            warnings.extend(item.warnings)
    result["basis"]["rate_s_per_unit"] = rounded(rate, 6)
    result["basis"]["time_runs"] = time_runs
    result["basis"]["time_level"] = timed.level if time_runs else None
    result["basis"]["lower_bound"] = (
        None if bound is None else {"jobid": bound.jobid, "seconds": whole_if_exact(bound.elapsed_s)})
    result["measured_on"] = measured_on
    confidence = _confidence(plan, timed, rate)
    if measured_on:
        confidence = _LESS_SURE[confidence]
    if rate is not None and time_runs < MIN_LEVEL_RUNS:
        confidence = _LESS_SURE[confidence]
    result["confidence"] = confidence
    if len(basis.runs) < MIN_LEVEL_RUNS:
        warnings.append(f"Only {plural(len(basis.runs), 'past run')} to learn from: "
                        "treat this as a rough guide.")
    result["changes"] = _changes(form, resources, advice)
    return result


def _timed(runs: Sequence[RunUsage]) -> list[RunUsage]:
    """The runs that say how long one takes."""
    return [r for r in runs if r.state in FULL_RUN_STATES and r.elapsed_s]


def _lower_bound(plan: _Plan, runs: Sequence[RunUsage]) -> RunUsage | None:
    """The longest run of the planned plan (same settings, at most its work) that hit its time limit, on any
    partition: the planned run needs longer than it ran."""
    if plan.units is None:
        return None
    stopped = [r for r in runs if r.state == TIMEOUT and r.elapsed_s and r.key == plan.key
               and r.units and r.units <= plan.units]
    return max(stopped, key=lambda r: r.elapsed_s or 0.0, default=None)


def _memory_floors(plan: _Plan, runs: Sequence[RunUsage], cloned_job: str | None) -> list[RunUsage]:
    """The runs that ran out of memory and that the planned run repeats: those of its plan (same settings, at
    most its work) and the job it is cloned from. Each is a floor, however old it is."""
    return [r for r in runs if r.state == OUT_OF_MEMORY and (
        r.jobid == cloned_job
        or (r.key == plan.key and not (plan.units and r.units and r.units > plan.units)))]


def _time_runs(
    plan: _Plan, runs: Sequence[RunUsage], basis: Basis, cpus: int | None, partition: str | None
) -> tuple[Basis, str | None, str]:
    """The runs the time comes from, ``measured_on`` and the words that say where they ran.

    Partitions differ in speed (a slice of a test GPU is about half a full one), so runs of the chosen
    partition are used alone, at the closest match that has :data:`MIN_PARTITION_RUNS` of them.
    """
    if not partition:
        return basis, None, ""
    there = [r for r in runs if r.partition == partition]
    own = plan.basis(there, cpus)
    if len(_timed(own.runs)) < MIN_PARTITION_RUNS:
        everything = tuple(newest_first(r for r in there if r.counted)[:MAX_BASIS_RUNS])
        own = Basis(LEVEL_STEP, "every run of this step", everything, fell_back=True)
    if len(_timed(own.runs)) >= MIN_PARTITION_RUNS:
        return own, None, f" on {partition}"
    elsewhere = ", ".join(sorted({r.partition for r in _timed(basis.runs)} - {partition, ""}))
    if not elsewhere:
        return basis, None, ""
    return basis, elsewhere, f", measured on {elsewhere}"


def _describe_basis(plan: _Plan, basis: Basis, partition: str | None) -> dict[str, Any]:
    return {
        "level": basis.level,
        "level_label": basis.level_label,
        "n_runs": len(basis.runs),
        "jobids": [r.jobid for r in basis.runs],
        "units": whole_if_exact(plan.units),
        "units_label": plan.units_label,
        "rate_s_per_unit": None,
        "partition": partition,
        "time_runs": 0,
        "time_level": None,
        "lower_bound": None,
    }


def _confidence(plan: _Plan, basis: Basis, rate: float | None) -> str:
    # A step without a key has one kind of run: its step level is "similar".
    alike = basis.level in (LEVEL_EXACT, LEVEL_SIMILAR) or not plan.key
    units_known = rate is not None or not plan.profile.has_units
    if len(basis.runs) >= HIGH_CONFIDENCE_RUNS and alike and units_known:
        return "high"
    return "medium" if len(basis.runs) >= MIN_LEVEL_RUNS else "low"


def _changes(
    form: Mapping[str, str | None], resources: Mapping[str, str | None],
    advice: Mapping[str, _Advice | None],
) -> list[dict[str, str | None]]:
    """The fields of the form whose recommended quantity differs."""
    changes: list[dict[str, str | None]] = []
    for name in RESOURCE_FIELDS:
        recommended, item = resources.get(name), advice.get(name)
        if recommended is None or _same_value(name, form.get(name), recommended):
            continue
        changes.append({
            "field": name,
            "current": form.get(name),
            "recommended": recommended,
            "reason": (item.reason if item is not None else "") or "the current field is blank",
        })
    return changes


# -- CPUs ------------------------------------------------------------------------------------------------

def _settle_cpus(
    plan: _Plan, runs: Sequence[RunUsage], cpus: int | None, *, fixed: bool
) -> tuple[int | None, _Advice | None, Basis]:
    """The CPU count, its advice, and the runs that match at that count.

    A new count re-matches the runs (a step whose memory scales with its CPUs has an exact level per count)
    until the rule holds there. So memory and time come from runs like the recommended one.
    """
    basis = plan.basis(runs, cpus)
    if fixed:
        advice = None if cpus is None else _Advice(str(cpus), "fixed for this step")
        return cpus, advice, basis
    advice = None
    for _ in range(_MAX_CPU_ROUNDS):
        if cpus is None or not basis.runs:
            break
        changed = _cpu_rule(basis.runs, plan.gpu_step, cpus)
        if changed is None:
            break
        cpus, advice = changed
        basis = plan.basis(runs, cpus)
    return cpus, advice, basis


def _cpu_rule(runs: Sequence[RunUsage], gpu_step: bool, cpus: int) -> tuple[int, _Advice] | None:
    """Another CPU count than ``cpus`` that the runs suggest, or ``None`` to keep it."""
    full = [r for r in runs if r.state in FULL_RUN_STATES] or list(runs)
    efficiency = median(r.cpu_efficiency for r in full)
    if efficiency is None:
        return None
    if gpu_step:
        return _more_cpus_for_a_starved_gpu(full, efficiency, cpus)
    return _fewer_idle_cpus(full, efficiency, cpus)


def _fewer_idle_cpus(
    runs: Sequence[RunUsage], efficiency: float, cpus: int
) -> tuple[int, _Advice] | None:
    """The p75 of the busy cores + 30%, when the median efficiency is below 35%."""
    busy = percentile((r.cores_used for r in runs), 75)
    if busy is None or efficiency >= CPU_REDUCE_BELOW_EFFICIENCY:
        return None
    fewer = max(1, math.ceil(busy * CPU_REDUCE_HEADROOM - 1e-9))
    if fewer >= cpus:
        return None
    return fewer, _Advice(
        str(fewer),
        f"median CPU efficiency {efficiency:.0%} over {plural(len(runs), 'run')}: "
        f"p75 {busy:.1f} cores busy (+30%)",
        notes=("Fewer CPUs may lengthen the run.",))


def _more_cpus_for_a_starved_gpu(
    runs: Sequence[RunUsage], efficiency: float, cpus: int
) -> tuple[int, _Advice] | None:
    """1.5x the CPUs the runs had, when the GPU was mostly idle while its CPUs were busy.

    A GPU step never loses CPUs, and asking again with the new count keeps it.
    """
    utilization = median(r.gpu_util for r in runs)
    had = median(r.cpus for r in runs)
    if (utilization is None or had is None or utilization >= GPU_STARVED_BELOW_UTIL
            or efficiency <= GPU_STARVED_ABOVE_CPU_EFFICIENCY):
        return None
    more = math.ceil(had * GPU_STARVED_CPU_FACTOR - 1e-9)
    if more <= cpus:
        return None
    return more, _Advice(
        str(more),
        f"median GPU utilization {utilization:.0f}% while CPU efficiency is {efficiency:.0%} "
        f"over {plural(len(runs), 'run')} at {had:g} CPUs (×1.5)",
        notes=("GPU waits on the input pipeline (starved): add CPUs.",))


# -- memory ----------------------------------------------------------------------------------------------

def _recommend_memory(
    runs: Sequence[RunUsage], profile: StepProfile, cpus: int | None, floors: Sequence[RunUsage] = ()
) -> _Advice | None:
    """The p90 of the peaks x 1.2, and at least 1.25x the request of every out-of-memory run of ``runs``
    and ``floors``; the latter are named in the reason.

    Both are per CPU when the step's memory scales with its CPUs. ``None`` without evidence.
    """
    per_cpu = profile.memory_scales_with_cpus and cpus is not None
    peaks = [(r, r.peak_mem_mb) for r in runs
             if r.state in FULL_RUN_STATES and r.peak_mem_mb is not None and (r.cpus or not per_cpu)]
    named = {r.jobid for r in floors}
    killed = [(r, r.req_memory_mb) for r in [*floors, *(r for r in runs if r.jobid not in named)]
              if r.state == OUT_OF_MEMORY and r.req_memory_mb is not None and (r.cpus or not per_cpu)]

    def at_planned_cpus(run: RunUsage, mb: float) -> float:
        return mb / run.cpus * cpus if per_cpu and run.cpus and cpus is not None else mb

    candidates: list[float] = []
    reasons: list[str] = []
    peak = percentile((at_planned_cpus(r, mb) for r, mb in peaks), 90)
    if peak is not None:
        candidates.append(peak * HEADROOM)
        over = f"over {plural(len(peaks), 'run')} (+20%)"
        if per_cpu:
            each = percentile((mb / r.cpus for r, mb in peaks if r.cpus), 90) or 0.0
            reasons.append(f"p90 peak {each / 1024:.2f} GB/CPU × {cpus} CPUs = {gigabytes(peak)} {over}")
        else:
            asked = median(r.req_memory_mb for r, _ in peaks)
            of = f" of {gigabytes(asked)}" if asked else ""
            reasons.append(f"p90 peak {gigabytes(peak)}{of} {over}")
    if killed:
        candidates.append(max(at_planned_cpus(r, mb) * OOM_FLOOR_FACTOR for r, mb in killed))
        worst, request = max(killed, key=itemgetter(1))
        reasons.append(f"{plural(len(killed), 'OOM')} at up to {gigabytes(request)}"
                       + (f" ({worst.cpus} CPUs)" if per_cpu else ""))
        reasons += [f"job {r.jobid} ran out at {format_memory(round_memory_gb(mb))}"
                    for r, mb in killed if r.jobid in named]
    if not candidates:
        return None
    return _Advice(format_memory(round_memory_gb(max(candidates))), "; ".join(reasons))


# -- time ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _TimedRun:
    """A run with its elapsed time at the planned CPU count."""

    run: RunUsage
    elapsed_s: float
    stretched: bool

    @classmethod
    def of(cls, run: RunUsage, profile: StepProfile, cpus: int | None) -> _TimedRun:
        """A run at more than ``cpus`` is stretched by the ratio on a step whose time scales with its CPUs."""
        stretch = 1.0
        if profile.time_scales_with_cpus and run.cpus and cpus:
            stretch = max(1.0, run.cpus / cpus)
        return cls(run, (run.elapsed_s or 0.0) * stretch, stretch > 1.0)

    @property
    def rate(self) -> float:
        """Seconds per unit of work."""
        return self.elapsed_s / (self.run.units or 1.0)


@dataclass(frozen=True)
class _TimeEstimate:
    """The p90 time of the planned work, and what each run it came from would take for that work."""

    seconds: float
    reason: str
    needed_s: list[tuple[_TimedRun, float]]
    rate: float | None = None
    notes: tuple[str, ...] = ()


def _estimate_from_work(
    runs: Sequence[_TimedRun], planned_units: float, units_label: str, *, on_partition: bool
) -> _TimeEstimate:
    """The rate of the runs of comparable size (of all sizes when none is) times the planned work.

    Among the runs of the chosen partition every larger one is comparable: only a much smaller run is mostly
    startup. Fewer than :data:`HIGH_CONFIDENCE_RUNS` of them give their median, because the p90 of so few is
    about the slowest one.
    """
    low = planned_units / COMPARABLE_WORK_FACTOR
    high = math.inf if on_partition else planned_units * COMPARABLE_WORK_FACTOR
    used = [r for r in runs if r.run.units and low <= r.run.units <= high]
    notes: tuple[str, ...] = ()
    if not used:
        used = list(runs)
        notes = (f"No past run within {COMPARABLE_WORK_FACTOR:g}× of the planned work: "
                 "the time rate mixes runs of every size.",)
    typical = on_partition and len(used) < HIGH_CONFIDENCE_RUNS
    rate = (median(r.rate for r in used) if typical else percentile((r.rate for r in used), 90)) or 0.0
    seconds = rate * planned_units
    unit = units_label[:-1] if units_label.endswith("s") else units_label
    size = " of this size or larger" if on_partition else " of comparable size"
    of = size if len(used) < len(runs) else ""
    return _TimeEstimate(
        seconds,
        f"{'median' if typical else 'p90'} {rate:.3g} s/{unit} × {whole_if_exact(planned_units):,} "
        f"{units_label} = {human_duration(seconds)} over {plural(len(used), 'run')}{of}",
        [(r, r.rate * planned_units) for r in used],
        rate=rate,
        notes=notes)


def _estimate_from_elapsed(runs: Sequence[_TimedRun], plan: _Plan) -> _TimeEstimate:
    seconds = percentile((r.elapsed_s for r in runs), 90) or 0.0
    notes: tuple[str, ...] = ()
    if plan.profile.has_units:
        notes = ("Units unknown for this plan (cache-first resume / continue to target): "
                 "time from whole-run elapsed." if plan.units is None else
                 "No past run with a known amount of work: time from whole-run elapsed.",)
    return _TimeEstimate(
        seconds,
        f"p90 elapsed {human_duration(seconds)} over {plural(len(runs), 'run')}",
        [(r, r.elapsed_s) for r in runs],
        notes=notes)


def _recommend_time(
    runs: Sequence[RunUsage], plan: _Plan, cpus: int | None, where: str = "", *, on_partition: bool = False,
    bound: RunUsage | None = None, cap: tuple[float, str | None] | None = None,
) -> tuple[_Advice | None, float | None, int]:
    """The time limit, the seconds per unit of work (``None`` for what the runs cannot tell) and how many
    runs they came from."""
    timed = [_TimedRun.of(r, plan.profile, cpus) for r in runs
             if r.state in FULL_RUN_STATES and r.elapsed_s]
    if not timed:
        return None, None, 0
    with_units = [r for r in timed if r.run.units]
    if plan.units is not None and with_units:
        estimate = _estimate_from_work(with_units, plan.units, plan.units_label, on_partition=on_partition)
    else:
        estimate = _estimate_from_elapsed(timed, plan)

    reason = estimate.reason + where
    if any(r.stretched for r, _ in estimate.needed_s):
        reason += f", runs at more CPUs stretched to {cpus}"
    reason += " (+20%, at least +5 min)"
    seconds = max(estimate.seconds * HEADROOM, estimate.seconds + MIN_TIME_MARGIN_S)
    warnings: list[str] = []
    # A timed-out run is a lower bound: if it would time out again under the rounded limit, it gets 1.5x
    # what it already ran.
    timeouts = [needed for r, needed in estimate.needed_s if r.run.state == TIMEOUT]
    if timeouts:
        reason += f"; {plural(len(timeouts), 'timeout')}"
        longest = max(timeouts)
        if longest >= round_time_s(seconds):
            seconds = longest * TIMEOUT_BUMP_FACTOR
            warnings.append(
                f"A past run timed out after the equivalent of {human_duration(longest)}: "
                "bumped to 1.5× that.")
    if bound is not None and (bound.elapsed_s or 0.0) >= round_time_s(seconds):
        stopped = bound.elapsed_s or 0.0
        seconds = stopped * TIMEOUT_BUMP_FACTOR
        reason += f"; job {bound.jobid} of this plan hit its limit"
        warnings.append(f"Job {bound.jobid} of this plan ran {human_duration(stopped)} and hit its time "
                        "limit: bumped to 1.5× that.")
    limit = round_time_s(seconds)
    if cap is not None and cap[0] < min(limit, TIME_CAP_S):
        limit = cap[0]
        warnings.append(f"Capped at {format_time(limit)}, the {cap[1]} limit: the plan needs the billed "
                        "partition or a later continuation.")
    elif seconds > TIME_CAP_S:
        warnings.append(f"Capped at {format_time(TIME_CAP_S)} (the partition limit); "
                        "the run may need more.")
    advice = _Advice(format_time(limit), reason, estimate.notes, tuple(warnings))
    return advice, estimate.rate, len(estimate.needed_s)
