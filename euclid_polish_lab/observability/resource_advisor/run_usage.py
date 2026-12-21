"""One ledger row as numbers: what a run asked for and what it used."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from euclid_polish_lab.observability.job_log import settings_unknown
from euclid_polish_lab.observability.resource_advisor.slurm_text import (
    parse_float,
    parse_int,
    parse_memory_mb,
    parse_time_s,
)
from euclid_polish_lab.observability.resource_advisor.statistics import largest, ratio, rounded
from euclid_polish_lab.observability.resource_advisor.step_profiles import Key, profile_for

COMPLETED = "COMPLETED"
OUT_OF_MEMORY = "OUT_OF_MEMORY"
TIMEOUT = "TIMEOUT"
#: States whose runs are evidence for a recommendation.
COUNTED_STATES = frozenset({COMPLETED, OUT_OF_MEMORY, TIMEOUT})
#: Of those, the runs whose peak memory / utilisation ran to the end (an
#: out-of-memory run was killed partway: only its request is evidence).
FULL_RUN_STATES = frozenset({COMPLETED, TIMEOUT})

#: Summary state bucket of each (normalised) SLURM state.
_STATE_BUCKETS: dict[str, str] = {
    COMPLETED: "completed",
    OUT_OF_MEMORY: "oom",
    TIMEOUT: "timeout", "DEADLINE": "timeout",
    "FAILED": "failed", "NODE_FAIL": "failed", "BOOT_FAIL": "failed",
    "CANCELLED": "cancelled", "PREEMPTED": "cancelled", "REVOKED": "cancelled",
    "RUNNING": "running", "PENDING": "running", "REQUEUED": "running",
    "CONFIGURING": "running", "COMPLETING": "running", "RESIZING": "running",
    "SUSPENDED": "running",
}
STATE_KEYS = ("completed", "oom", "timeout", "failed", "cancelled", "running")
FINISHED_BUCKETS = frozenset({"completed", "oom", "timeout", "failed", "cancelled"})


def normalize_state(value: Any) -> str:
    """``"cancelled by 1234"`` → ``"CANCELLED"``; ``"OOM"`` → ``"OUT_OF_MEMORY"``."""
    words = str(value or "").split()
    state = words[0].upper() if words else ""
    return OUT_OF_MEMORY if state == "OOM" else state


def _parse_params(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    try:
        parsed = json.loads(str(value or "") or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


@dataclass(frozen=True)
class RunUsage:
    """One ledger row, parsed: what the run asked for and what it used."""

    jobid: str
    step_id: str
    submitted_at: str
    state: str
    partition: str
    label: str
    cpus: int | None
    gpus: int | None
    req_memory: str
    req_memory_mb: float | None
    req_time_limit: str
    req_time_s: float | None
    elapsed_s: float | None
    cpu_efficiency: float | None
    cores_used: float | None
    peak_mem_mb: float | None
    mem_ratio: float | None
    time_ratio: float | None
    gpu_util: float | None
    gpu_mem_used_mb: float | None
    units: float | None
    units_label: str
    key: Key
    key_label: str
    params: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    #: False for an imported run whose settings nothing tells: it is no evidence for a next run.
    settings_recorded: bool = True

    @property
    def counted(self) -> bool:
        """Evidence for a recommendation (finished for a resource reason)."""
        return self.state in COUNTED_STATES and (self.elapsed_s or 0) > 0

    @property
    def bucket(self) -> str:
        return _STATE_BUCKETS.get(self.state, "")

    def to_dict(self) -> dict[str, Any]:
        """The API's RunUsage JSON (no params / key: they are large / internal)."""
        return {
            "jobid": self.jobid,
            "submitted_at": self.submitted_at,
            "state": self.state,
            "partition": self.partition,
            "cpus": self.cpus,
            "gpus": self.gpus,
            "req_memory": self.req_memory,
            "req_memory_mb": rounded(self.req_memory_mb, 1),
            "req_time_limit": self.req_time_limit,
            "req_time_s": self.req_time_s,
            "elapsed_s": self.elapsed_s,
            "cpu_efficiency": rounded(self.cpu_efficiency, 4),
            "cores_used": rounded(self.cores_used, 2),
            "peak_mem_mb": rounded(self.peak_mem_mb, 1),
            "mem_ratio": rounded(self.mem_ratio, 4),
            "time_ratio": rounded(self.time_ratio, 4),
            "gpu_util": rounded(self.gpu_util, 1),
            "gpu_mem_used_mb": rounded(self.gpu_mem_used_mb, 1),
            "units": whole_if_exact(self.units),
            "units_label": self.units_label,
            "key_label": self.key_label,
            "label": self.label,
        }


def whole_if_exact(value: float | None) -> float | int | None:
    if value is None:
        return None
    return int(value) if value == int(value) else value


def normalize_row(row: Mapping[str, Any]) -> RunUsage:
    """One ledger row → :class:`RunUsage`. Never raises on bad cells."""
    step_id = str(row.get("step_id") or "")
    profile = profile_for(step_id)
    params = _parse_params(row.get("params_json"))
    cpus = parse_int(row.get("alloc_cpus")) or parse_int(row.get("req_cpus"))
    gpus = parse_int(row.get("alloc_gpus")) or parse_int(row.get("req_gpus"))
    req_memory = str(row.get("req_memory") or "")
    req_memory_mb = parse_memory_mb(req_memory)
    if req_memory_mb is None:
        alloc_mb = parse_float(row.get("alloc_memory_mb"))
        req_memory_mb = alloc_mb if alloc_mb and alloc_mb > 0 else None
    req_time_limit = str(row.get("req_time_limit") or "")
    req_time_s = parse_time_s(req_time_limit)
    elapsed_s = parse_float(row.get("elapsed_seconds"))
    if elapsed_s is not None and elapsed_s < 0:
        elapsed_s = None
    cpu_efficiency = parse_float(row.get("cpu_efficiency"))
    if cpu_efficiency is not None and cpu_efficiency < 0:
        cpu_efficiency = None
    cores_used = (cpu_efficiency * cpus
                  if cpu_efficiency is not None and cpus is not None else None)
    peak_mem_mb = largest(parse_float(row.get("max_rss_mb")),
                               parse_float(row.get("jobstats_cpu_memory_used_mb")))
    gpu_util = parse_float(row.get("jobstats_gpu_util"))
    if gpu_util is None:
        gpu_util = parse_float(row.get("gpu_util_mean"))
    gpu_mem_used_mb = parse_float(row.get("jobstats_gpu_memory_used_mb"))
    if gpu_mem_used_mb is None:
        gpu_mem_used_mb = parse_float(row.get("gpu_mem_peak_mb"))
    units, units_label = profile.work(params)
    key, key_label = profile.similarity(params)
    recorded = not settings_unknown(params)
    if not recorded:
        units, key, key_label = None, ("?",), "settings not recorded"
    return RunUsage(
        jobid=str(row.get("jobid") or ""),
        step_id=step_id,
        submitted_at=str(row.get("submitted_at") or ""),
        state=normalize_state(row.get("state")),
        partition=str(row.get("partition") or ""),
        label=str(row.get("label") or ""),
        cpus=cpus,
        gpus=gpus,
        req_memory=req_memory,
        req_memory_mb=req_memory_mb,
        req_time_limit=req_time_limit,
        req_time_s=req_time_s,
        elapsed_s=elapsed_s,
        cpu_efficiency=cpu_efficiency,
        cores_used=cores_used,
        peak_mem_mb=peak_mem_mb,
        mem_ratio=ratio(peak_mem_mb, req_memory_mb),
        time_ratio=ratio(elapsed_s, req_time_s),
        gpu_util=gpu_util,
        gpu_mem_used_mb=gpu_mem_used_mb,
        units=units,
        units_label=units_label,
        key=key,
        key_label=key_label,
        params=params,
        settings_recorded=recorded,
    )


def normalize_rows(rows: Iterable[Mapping[str, Any]]) -> tuple[RunUsage, ...]:
    return tuple(normalize_row(row) for row in rows)


def as_runs(items: Iterable[RunUsage | Mapping[str, Any]]) -> list[RunUsage]:
    return [item if isinstance(item, RunUsage) else normalize_row(item) for item in items]


def newest_first(runs: Iterable[RunUsage]) -> list[RunUsage]:
    """By ``submitted_at`` (ISO-8601 UTC: string order is time order)."""
    return sorted(runs, key=lambda r: r.submitted_at, reverse=True)


def latest_counted(runs: Iterable[RunUsage]) -> RunUsage | None:
    """The newest run that is evidence (its params seed the dashboard's
    "next run like the last one")."""
    return next((r for r in newest_first(runs) if r.counted and r.settings_recorded), None)
