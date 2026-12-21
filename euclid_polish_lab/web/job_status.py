"""The status of a job, folded from the events its script writes.

A :class:`~euclid_polish.observability.reporter.Reporter` in the job appends one JSON line per event to a
file. The whole file is read with one command on every poll, which is cheap (a few hundred KB after a long
job), and nothing is kept between polls.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from euclid_polish.config import Config
from euclid_polish_lab.web.remote import SSHRunner

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    """One structured log entry (warning or error)."""

    ts:   float
    msg:  str

    def to_dict(self) -> dict[str, Any]:
        return {"ts": float(self.ts), "msg": str(self.msg)}


@dataclass(frozen=True)
class StepProgress:
    """A ``(current, total, label)`` triple as emitted by ``set_step``."""

    current: int
    total:   int
    label:   str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "current": int(self.current),
            "total":   int(self.total),
            "label":   str(self.label),
        }

    @property
    def fraction(self) -> float:
        return self.current / self.total if self.total > 0 else 0.0


@dataclass(frozen=True)
class ParallelProgress:
    """Aggregate progress of a parallel phase (many worker processes).

    ``current``/``total`` is the cumulative count summed across all worker
    units; ``active_workers`` is how many distinct processes emitted a
    progress event within the recent window (i.e. are crunching right now);
    ``n_workers`` is how many were requested.
    """

    current:        int
    total:          int
    active_workers: int
    n_workers:      int

    def to_dict(self) -> dict[str, Any]:
        return {
            "current":        int(self.current),
            "total":          int(self.total),
            "active_workers": int(self.active_workers),
            "n_workers":      int(self.n_workers),
        }


#: A worker is counted "active" if its most recent event is within this many
#: seconds of the newest event in the stream (using event timestamps, not
#: the server clock — worker/server clocks may differ). Generous enough to
#: cover a slow single image (a 512² generate+forward can take several
#: seconds, during which a worker emits nothing).
_PARALLEL_ACTIVE_WINDOW_S = 60.0

#: How many of the most recent samples the "live" gauge averages over —
#: the smoothing the user sees so a single spiky reading doesn't make the
#: number jump. 6 samples ≈ the last minute at the sampler's 10 s cadence.
_RESOURCE_SMOOTH_WINDOW = 6
#: Cap on the per-metric series handed to the UI sparkline; the newest
#: points are kept. Bounds the status payload on a multi-hour job.
_RESOURCE_SERIES_CAP = 60

#: Cap on the training-metrics history handed to the UI. One sample per
#: evaluate (every ``evaluate_every`` steps), so 500 covers a very long
#: run; the newest are kept. The training log has all of them.
_METRICS_CAP = 500


@dataclass(frozen=True)
class ResourceUsage:
    """CPU + GPU utilisation folded from the ``resource`` sample stream.

    ``*_percent`` are the *smoothed live* values (mean of the last
    :data:`_RESOURCE_SMOOTH_WINDOW` samples) the card shows ticking; the
    ``*_mean`` / ``*_peak`` aggregates span the whole run and feed the
    post-mortem. ``cpu_series`` / ``gpu_series`` are the recent raw
    samples for a sparkline. Any metric absent from the stream (e.g. GPU
    on a CPU-only job) stays ``None`` / empty.
    """

    cpu_percent:     float | None   = None
    gpu_percent:     float | None   = None
    gpu_mem_percent: float | None   = None
    cpu_mean:        float | None   = None
    cpu_peak:        float | None   = None
    gpu_mean:        float | None   = None
    gpu_peak:        float | None   = None
    gpu_mem_peak:    float | None   = None
    n_samples:       int               = 0
    cpu_series:      tuple[float, ...] = ()
    gpu_series:      tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_percent":     self.cpu_percent,
            "gpu_percent":     self.gpu_percent,
            "gpu_mem_percent": self.gpu_mem_percent,
            "cpu_mean":        self.cpu_mean,
            "cpu_peak":        self.cpu_peak,
            "gpu_mean":        self.gpu_mean,
            "gpu_peak":        self.gpu_peak,
            "gpu_mem_peak":    self.gpu_mem_peak,
            "n_samples":       int(self.n_samples),
            "cpu_series":      list(self.cpu_series),
            "gpu_series":      list(self.gpu_series),
        }


@dataclass(frozen=True)
class StageEvent:
    """One stage entry: when the script entered it + what it called it."""

    ts:   float
    name: str

    def to_dict(self) -> dict[str, Any]:
        return {"ts": float(self.ts), "name": str(self.name)}


@dataclass(frozen=True)
class JobStatus:
    """Structured status of one job, derived from its events stream."""

    stage:        str | None            = None
    #: Full ordered history of stage transitions; the UI renders this
    #: as a checklist with timestamps so the user can see what stages
    #: ran before the current one. ``stage`` is the last entry's name
    #: (or None when no stage event has been seen yet).
    stages:       tuple[StageEvent, ...]   = ()
    step:         StepProgress | None   = None
    #: Steps per wall-clock second within the *current* stage, computed
    #: from the (current, ts) pairs the script has emitted since the
    #: latest ``set_stage``. ``None`` when fewer than two step events
    #: have arrived in this stage (rate is undefined).
    step_rate_per_s: float | None       = None
    #: Estimated seconds until the current stage's ``step.total`` is
    #: reached, at the current rate. ``None`` whenever
    #: ``step_rate_per_s`` is ``None`` or ``total`` is missing/zero.
    step_eta_s:    float | None         = None
    #: Present only during a parallel phase: cumulative count + how many
    #: worker processes are active right now. ``step`` mirrors the same
    #: cumulative (current/total) so the progress bar + rate/ETA work
    #: unchanged; ``parallel`` adds the live worker count.
    parallel:     ParallelProgress | None = None
    #: Smoothed live CPU/GPU utilisation + run aggregates, folded from the
    #: ``resource`` sample stream. ``None`` when the job emitted no samples
    #: (older scripts, or one that didn't start the ResourceSampler).
    resources:    ResourceUsage | None  = None
    #: The latest evaluation of a training (loss, PSNR, gradient norms, …);
    #: ``None`` until the first one.
    latest_metrics: dict[str, Any] | None = None
    #: Full (capped) history of metric samples in arrival order — one per
    #: evaluate. Drives the live loss/PSNR readout and the in-card
    #: validation list without reading the training-log file.
    metrics:        tuple[dict[str, Any], ...] = ()
    #: The latest metric sample that wrote a checkpoint (``saved`` truthy),
    #: as a short ``"step N"`` marker.
    last_checkpoint: str | None          = None
    warnings:     tuple[Event, ...]        = ()
    errors:       tuple[Event, ...]        = ()
    #: When the events file was last fetched (server clock). Lets the
    #: UI dim cards whose backing file hasn't been touched in a while.
    last_fetched: float                    = field(default_factory=time.time)
    #: True iff the events file exists and produced at least one valid
    #: event. False for jobs that haven't started writing yet, or for
    #: scripts that don't use :class:`Reporter`.
    has_events:   bool                     = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage":           self.stage,
            "stages":          [s.to_dict() for s in self.stages],
            "step":            self.step.to_dict() if self.step else None,
            "step_rate_per_s": self.step_rate_per_s,
            "step_eta_s":      self.step_eta_s,
            "parallel":        self.parallel.to_dict() if self.parallel else None,
            "resources":       self.resources.to_dict() if self.resources else None,
            "latest_metrics":  self.latest_metrics,
            "metrics":         list(self.metrics),
            "last_checkpoint": self.last_checkpoint,
            "warnings":        [w.to_dict() for w in self.warnings],
            "errors":          [e.to_dict() for e in self.errors],
            "last_fetched":    float(self.last_fetched),
            "has_events":      bool(self.has_events),
        }


# ---------------------------------------------------------------------------
# Folding logic — events → status
# ---------------------------------------------------------------------------

class _Point(NamedTuple):
    """How far a count was at one time."""

    ts: float
    current: int
    total: int


@dataclass(frozen=True)
class _Worker:
    """The last report of one unit of a parallel phase."""

    at: _Point
    pid: Any


class _Folding:
    """What the events read so far add up to. Each kind of event has a method (:data:`_KINDS`).

    A method raises ``TypeError`` or ``ValueError`` for a value it cannot read.
    """

    def __init__(self) -> None:
        self.stages: list[StageEvent] = []
        self.step: StepProgress | None = None
        #: Steps of the current stage only: a fast download must not speed up the estimate for the training.
        self.steps: list[_Point] = []
        self.parallel_total = 0
        self.parallel_workers = 0
        self.workers: dict[str, _Worker] = {}
        #: The sum over the workers after each of their reports.
        self.sums: list[_Point] = []
        self.samples: dict[str, list[float]] = {"cpu": [], "gpu": [], "gpu_mem": []}
        self.metrics: list[dict[str, Any]] = []
        self.last_checkpoint: str | None = None
        self.warnings: list[Event] = []
        self.errors: list[Event] = []

    def on_stage(self, value: str, ts: float) -> None:
        self.stages.append(StageEvent(ts=ts, name=value))
        self.steps = []

    def on_step(self, value: dict[str, Any], ts: float) -> None:
        current, total = int(value.get("current", 0)), int(value.get("total", 0))
        self.step = StepProgress(current=current, total=total, label=str(value.get("label", "")))
        self.steps.append(_Point(ts, current, total))

    def on_parallel(self, value: dict[str, Any], _ts: float) -> None:
        """A new parallel phase, whose bar starts from nothing."""
        self.workers = {}
        self.sums = []
        self.parallel_total = int(value.get("total", 0))
        self.parallel_workers = int(value.get("workers", 0))

    def on_worker(self, value: dict[str, Any], ts: float) -> None:
        at = _Point(ts, int(value.get("current", 0)), int(value.get("total", 0)))
        self.workers[str(value.get("worker_id", ""))] = _Worker(at, value.get("pid"))
        reports = [worker.at for worker in self.workers.values()]
        self.sums.append(_Point(ts, sum(report.current for report in reports),
                                self.parallel_total or sum(report.total for report in reports)))

    def on_resource(self, value: dict[str, Any], _ts: float) -> None:
        for name, samples in self.samples.items():
            if name in value:
                with contextlib.suppress(TypeError, ValueError):
                    samples.append(float(value[name]))

    def on_metric(self, value: dict[str, Any], ts: float) -> None:
        """One evaluation. It gets the time of the event where the script did not give one."""
        self.metrics.append({"wall_time": ts, **value})
        if value.get("saved"):
            step = value.get("step")
            self.last_checkpoint = f"step {int(step)}" if step is not None else "saved"

    def on_warn(self, value: str, ts: float) -> None:
        self.warnings.append(Event(ts=ts, msg=value))

    def on_error(self, value: str, ts: float) -> None:
        self.errors.append(Event(ts=ts, msg=value))

    def parallel(self) -> ParallelProgress | None:
        if not self.sums:
            return None
        newest = max(worker.at.ts for worker in self.workers.values())
        active = {worker.pid for worker in self.workers.values()
                  if worker.pid is not None and worker.at.current < worker.at.total
                  and newest - worker.at.ts <= _PARALLEL_ACTIVE_WINDOW_S}
        return ParallelProgress(current=self.sums[-1].current, total=self.sums[-1].total,
                                active_workers=len(active), n_workers=self.parallel_workers)

    def status(self) -> JobStatus:
        """The status so far. In a parallel phase the sum over the workers takes the place of the step."""
        parallel = self.parallel()
        step = StepProgress(parallel.current, parallel.total) if parallel else self.step
        rate, eta = _pace(self.sums if parallel else self.steps)
        return JobStatus(
            stage=self.stages[-1].name if self.stages else None,
            stages=tuple(self.stages),
            step=step,
            step_rate_per_s=rate,
            step_eta_s=eta,
            parallel=parallel,
            resources=_resources(self.samples["cpu"], self.samples["gpu"], self.samples["gpu_mem"]),
            latest_metrics=self.metrics[-1] if self.metrics else None,
            metrics=tuple(self.metrics[-_METRICS_CAP:]),
            last_checkpoint=self.last_checkpoint,
            warnings=tuple(self.warnings),
            errors=tuple(self.errors),
            last_fetched=time.time(),
            has_events=True,
        )


#: For each kind of event the type of its value and what to do with it.
_KINDS: dict[str, tuple[type, Callable[[_Folding, Any, float], None]]] = {
    "stage":    (str, _Folding.on_stage),
    "step":     (dict, _Folding.on_step),
    "parallel": (dict, _Folding.on_parallel),
    "worker":   (dict, _Folding.on_worker),
    "resource": (dict, _Folding.on_resource),
    "metric":   (dict, _Folding.on_metric),
    "warn":     (str, _Folding.on_warn),
    "error":    (str, _Folding.on_error),
}


def fold_events(text: str) -> JobStatus:
    """The status a stream of events adds up to.

    A job can die in the middle of a line, and its script can be newer than the console, so a line that is
    not JSON, a kind that is not known and a value that cannot be read are passed over.
    """
    folding = _Folding()
    any_event = False
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        any_event = True
        value = event.get("value")
        value_type, add = _KINDS.get(str(event.get("kind")), (None, None))
        if value_type is not None and add is not None and isinstance(value, value_type):
            with contextlib.suppress(TypeError, ValueError):
                add(folding, value, _time_of(event))
    return folding.status() if any_event else JobStatus(last_fetched=time.time())


def _time_of(event: dict[str, Any]) -> float:
    try:
        return float(event.get("ts") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _pace(history: list[_Point]) -> tuple[float | None, float | None]:
    """Steps per second and the seconds left; ``(None, None)`` until two reports moved forward.

    The seconds per step are averaged with the recent ones weighing most, or a slow start (compiling,
    a cold cache) would hold the estimate up for the whole run. A report that does not move forward, from a
    clock that jumps or a job that resumes, is passed over.
    """
    weight = Config.WebFetch.STEP_RATE_EMA_ALPHA
    per_step: float | None = None
    for before, after in itertools.pairwise(history):
        seconds, steps = after.ts - before.ts, after.current - before.current
        if seconds > 0 and steps > 0:
            recent = seconds / steps
            per_step = recent if per_step is None else (1.0 - weight) * per_step + weight * recent
    if per_step is None:
        return None, None
    last = history[-1]
    return 1.0 / per_step, max(0, last.total - last.current) * per_step if last.total > 0 else None


def _resources(cpu: list[float], gpu: list[float], gpu_mem: list[float]) -> ResourceUsage | None:
    """Recent and overall use; ``None`` without samples. A job without a GPU has only CPU samples."""
    if not cpu and not gpu:
        return None

    def mean(samples: list[float]) -> float | None:
        return sum(samples) / len(samples) if samples else None

    return ResourceUsage(
        cpu_percent=mean(cpu[-_RESOURCE_SMOOTH_WINDOW:]),
        gpu_percent=mean(gpu[-_RESOURCE_SMOOTH_WINDOW:]),
        gpu_mem_percent=mean(gpu_mem[-_RESOURCE_SMOOTH_WINDOW:]),
        cpu_mean=mean(cpu),
        cpu_peak=max(cpu, default=None),
        gpu_mean=mean(gpu),
        gpu_peak=max(gpu, default=None),
        gpu_mem_peak=max(gpu_mem, default=None),
        n_samples=max(len(cpu), len(gpu)),
        cpu_series=tuple(cpu[-_RESOURCE_SERIES_CAP:]),
        gpu_series=tuple(gpu[-_RESOURCE_SERIES_CAP:]),
    )


# ---------------------------------------------------------------------------
# SSH-backed fetcher
# ---------------------------------------------------------------------------

class JobStatusFetcher:
    """Reads the event files of jobs on the cluster, without keeping anything: the pages poll every few
    seconds and would show an old copy."""

    def __init__(self, ssh: SSHRunner | None) -> None:
        self.ssh = ssh

    def fetch(self, events_path: str | None) -> JobStatus:
        """Return the current status for the job at ``events_path``.

        Empty :class:`JobStatus` (``has_events=False``) is returned
        whenever:

        * ``events_path`` is ``None`` (job was submitted by an older
          script that doesn't write an events file),
        * the SSH session is missing or disconnected,
        * the file doesn't exist remotely or is empty.
        """
        if not events_path or self.ssh is None or not self.ssh.is_connected():
            return JobStatus()
        # ``cat`` exits non-zero if the file doesn't exist yet (the job
        # is still queued). Treat that as "no events" rather than an
        # error so the UI can show a "waiting for first event…" state.
        rc, out, _err = self.ssh.run(
            f"cat {events_path} 2>/dev/null || true", timeout=10,
        )
        if rc != 0 or not out:
            return JobStatus()
        return fold_events(out)

    def fetch_many(self, events_paths: list[str | None]) -> list[JobStatus]:
        """Fetch several array-task event streams in one SSH round-trip."""
        if self.ssh is None or not self.ssh.is_connected():
            return [JobStatus() for _ in events_paths]
        valid = [(i, path) for i, path in enumerate(events_paths) if path]
        if not valid:
            return [JobStatus() for _ in events_paths]
        pieces = [
            f"printf '\\036{i}\\037'; cat {shlex.quote(str(path))} "
            "2>/dev/null || true"
            for i, path in valid
        ]
        rc, out, _err = self.ssh.run("; ".join(pieces), timeout=15)
        if rc != 0:
            return [JobStatus() for _ in events_paths]
        texts: dict[int, str] = {}
        for chunk in out.split("\x1e"):
            if "\x1f" not in chunk:
                continue
            raw_index, text = chunk.split("\x1f", 1)
            with contextlib.suppress(ValueError):
                texts[int(raw_index)] = text
        return [fold_events(texts[i]) if texts.get(i) else JobStatus()
                for i in range(len(events_paths))]
