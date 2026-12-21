"""Dashboard numbers of one step over all its runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from euclid_polish_lab.observability.resource_advisor.run_usage import (
    FINISHED_BUCKETS,
    STATE_KEYS,
    RunUsage,
    as_runs,
)
from euclid_polish_lab.observability.resource_advisor.statistics import median, percentile, rounded
from euclid_polish_lab.observability.resource_advisor.step_profiles import profile_for

#: Dashboard step order: these first, then by the newest submission.
PINNED_STEPS = ("ensemble_train", "synthetic_generate")


def summarize_step(step_id: str, runs: Iterable[RunUsage | Mapping[str, Any]], *,
                   label: str | None = None, needs_gpu: bool | None = None) -> dict[str, Any]:
    """The API's StepSummary over every row of ``step_id``.

    State counts and ``success_rate`` (completed / finished) cover every row;
    medians and the p90 peak are over the runs that are evidence (completed,
    out-of-memory, timed out); the allocated-vs-used hours are over every
    finished run with an elapsed time (failed and cancelled runs wasted their
    allocation too). An array job counts ONE task's allocation.
    """
    profile = profile_for(step_id)
    step_runs = [r for r in as_runs(runs) if r.step_id == step_id]
    states: dict[str, int] = dict.fromkeys(STATE_KEYS, 0)
    for r in step_runs:
        if r.bucket:
            states[r.bucket] += 1
    finished = sum(states[k] for k in FINISHED_BUCKETS)
    counted = [r for r in step_runs if r.counted]
    spent = [r for r in step_runs if r.bucket in FINISHED_BUCKETS and (r.elapsed_s or 0) > 0]
    gpu_step = bool(needs_gpu) if needs_gpu is not None else (
        profile.gpu or any((r.gpus or 0) > 0 for r in step_runs))

    def hours(pairs: Iterable[tuple[float | None, float | None]], scale: float = 1.0) -> float:
        total = sum(a * (b or 0.0) for a, b in pairs if a is not None)
        return round(total * scale / 3600.0, 3)

    return {
        "step_id": step_id,
        "label": label or step_id,
        "needs_gpu": gpu_step,
        "runs": len(step_runs),
        "states": states,
        "success_rate": rounded(states["completed"] / finished, 4) if finished else None,
        "last_submitted_at": max((r.submitted_at for r in step_runs if r.submitted_at),
                                 default=None),
        "cpu_efficiency": rounded(median(r.cpu_efficiency for r in counted), 4),
        "gpu_util": rounded(median(r.gpu_util for r in counted), 1),
        "mem_ratio": rounded(median(r.mem_ratio for r in counted), 4),
        "time_ratio": rounded(median(r.time_ratio for r in counted), 4),
        "peak_mem_p90_mb": rounded(percentile((r.peak_mem_mb for r in counted), 90), 1),
        "cpu_hours_alloc": hours((r.cpus, r.elapsed_s) for r in spent),
        "cpu_hours_used": hours((r.cores_used, r.elapsed_s) for r in spent),
        "gpu_hours_alloc": hours((r.gpus, r.elapsed_s) for r in spent),
        "gpu_hours_used": hours(
            ((r.gpus or 0) * r.gpu_util / 100.0 if r.gpu_util is not None else None, r.elapsed_s)
            for r in spent),
        "mem_gb_hours_alloc": hours(((r.req_memory_mb, r.elapsed_s) for r in spent), 1 / 1024),
        "mem_gb_hours_used": hours(((r.peak_mem_mb, r.elapsed_s) for r in spent), 1 / 1024),
    }


def order_summaries(summaries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """:data:`PINNED_STEPS` first, then the newest ``last_submitted_at`` first."""
    items = list(summaries)
    pinned = [s for p in PINNED_STEPS for s in items if s["step_id"] == p]
    rest = sorted((s for s in items if s["step_id"] not in PINNED_STEPS),
                  key=lambda s: (s.get("last_submitted_at") or "", s["step_id"]), reverse=True)
    return pinned + rest
