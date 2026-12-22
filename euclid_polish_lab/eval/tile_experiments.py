"""Model comparison on REAL tiles (Sky › Compare).

An experiment = a set of real tiles (``source/id``) × a set of model specs
(:mod:`~euclid_polish_lab.eval.stored_models.model_specs`). :func:`run_experiment`:

1. resolves the specs once (unavailable ones are *skipped* with the reason)
   and refuses (:class:`DiskSpaceError`) when the new outputs would leave
   less than ``MIN_FREE_BYTES`` free;
2. runs each network once per tile, through the bounded disk cache
   (:mod:`~euclid_polish_lab.eval.stored_models.sr_cache`);
3. stores every (tile, spec) output
   (``experiments/outputs/<source>/<id>/<slug>.fits``), reusing a current one:
   a store output whose spec fingerprint and LR hash still match, or a current
   SR of the NEXUS / pair pipelines, which is scored and copied into the store;
4. computes the real-data metrics (:mod:`~euclid_polish_lab.eval.real_metrics`) per
   (tile, spec) and pools them per spec;
5. writes the experiment record ``experiments/records/<id>.json``
   progressively (``running`` → ``done`` | ``failed`` | ``cancelled``).

Only one experiment computes at a time (a loaded network is memory heavy); a
second job waits, cancellable, for the first.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.eval import experiment_models, real_metrics
from euclid_polish_lab.eval.real_tiles import listing, tile_entry, tile_results
from euclid_polish_lab.eval.stored_models import (
    checkpoints,
    locations,
    model_list,
    model_specs,
    output_store,
    prediction,
    sr_cache,
)
from euclid_polish_lab.io import atomic as atomic_files
from euclid_polish_lab.io import disk
from euclid_polish_lab.io.disk import MIN_FREE_BYTES, DiskSpaceError
from euclid_polish_lab.observability.cancel import JobCancelled

RECORD_VERSION = 1
_EXPERIMENT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
_RUN_LOCK = threading.Lock()
#: Assumed LR side when a tile's shape is unknown (disk estimates only).
_DEFAULT_SIDE = 256

Progress = Callable[[int, int, str], None]


def records_root() -> Path:
    return locations.experiments_root() / "records"


def _gib(value: int) -> str:
    return f"{value / 1024 ** 3:.2f} GiB"


def new_experiment_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def check_experiment_id(identifier: str) -> str:
    if not _EXPERIMENT_ID.fullmatch(str(identifier or "")):
        raise KeyError(f"unknown experiment {identifier!r}")
    return str(identifier)


def _write_record(record: Mapping[str, Any]) -> None:
    path = records_root() / f"{record['id']}.json"
    atomic_files.write_json(path, record, indent=2, allow_nan=False)


def get_experiment(identifier: str) -> dict[str, Any]:
    """One experiment record (:class:`KeyError` when unknown), with ``resolved``
    (:func:`.experiment_models.resolved`)."""
    path = records_root() / f"{check_experiment_id(identifier)}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KeyError(f"unknown experiment {identifier!r}") from exc
    now = experiment_models.current_production()
    return {**payload, "resolved": experiment_models.resolved(payload, now)}


def list_experiments(limit: int = 200) -> list[dict[str, Any]]:
    """Experiment summaries, newest first (no per-tile results)."""
    root = records_root()
    if not root.is_dir():
        return []
    out = []
    now = experiment_models.current_production()
    for path in sorted(root.glob("*.json"), reverse=True)[:limit]:
        record = read_json(path)
        if record is None:
            continue
        summary = {key: record.get(key) for key in (
            "id", "label", "created", "finished", "status", "job_id", "tiles", "models",
            "skipped", "summary", "errors", "counts")}
        out.append({**summary, "resolved": experiment_models.resolved(record, now)})
    return out


def experiments_for_tile(source: str, identifier: str) -> list[str]:
    ref = f"{source}/{identifier}"
    return [item["id"] for item in list_experiments() if ref in (item.get("tiles") or [])]


def recorded_metrics() -> dict[tuple[str, str, str], dict[str, Any]]:
    """``{(tile ref, spec, fingerprint): metrics}`` of every output a comparison scored with the current
    metric definitions, the newest record first. It scores an output that has no metrics of its own
    (the whole-field NEXUS SR) as long as that exact checkpoint made it."""
    root = records_root()
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in sorted(root.glob("*.json"), reverse=True) if root.is_dir() else []:
        record = read_json(path) or {}
        if (record.get("definitions") or {}).get("version") != real_metrics.METRICS_VERSION:
            continue
        for ref, specs in (record.get("results") or {}).items():
            for spec, result in specs.items():
                if result.get("fingerprint") and result.get("metrics"):
                    out.setdefault((ref, spec, result["fingerprint"]), result["metrics"])
    return out


def delete_tile_outputs(source: str, identifier: str) -> dict[str, Any]:
    """Remove a tile's model outputs and its cached network outputs."""
    removed = output_store.delete_outputs(source, identifier)
    freed = 0
    cache = locations.member_cache_dir(source, identifier)
    if cache.is_dir():
        for path in cache.rglob("*"):
            if path.is_file():
                freed += path.stat().st_size
                removed.append(str(path))
        shutil.rmtree(cache)
    return {"removed": removed, "removed_count": len(removed), "cache_bytes_freed": freed}


@contextlib.contextmanager
def _one_at_a_time(check: Callable[[], None], log: Callable[[str], None]) -> Iterator[None]:
    """Wait for the running experiment, then hold its place."""
    waited = False
    while not _RUN_LOCK.acquire(timeout=1.0):
        if not waited:
            log("waiting for the running experiment to finish")
            waited = True
        check()
    try:
        yield
    finally:
        _RUN_LOCK.release()


def output_bytes(entry: tile_entry.TileEntry) -> int:
    """Bytes of one stored SR output of a tile (``(4, 2H, 2W)`` float32 +
    header and sidecar)."""
    height, width = entry.shape or (_DEFAULT_SIDE, _DEFAULT_SIDE)
    factor = output_store.SR_FACTOR
    return int(height * factor * width * factor * len(entry.bands) * 4 + 64 * 1024)


def check_disk(entries: Sequence[tile_entry.TileEntry],
               specs: Sequence[model_list.ModelSpec]) -> int:
    """The bytes the new (tile, spec) outputs need; :class:`DiskSpaceError`
    when writing them would leave less than ``MIN_FREE_BYTES`` free. Outputs
    already in the store are replaced in place and not counted."""
    needed = 0
    for entry in entries:
        stored = output_store.list_outputs(entry.source, entry.id)
        needed += sum(output_bytes(entry) for item in specs if item.spec not in stored)
    free = disk.free_bytes(locations.experiments_root())
    if free - needed < MIN_FREE_BYTES:
        raise DiskSpaceError(
            f"not enough disk space: the outputs need {_gib(needed)}, {_gib(free)} is "
            f"free and {_gib(MIN_FREE_BYTES)} must stay free — delete stored outputs "
            "(tile_experiments.delete_tile_outputs) or pick fewer tiles/models",
            needed=needed, free=free)
    return needed


def plan(tile_refs: Iterable[tuple[str, str]], specs: Iterable[str]
         ) -> tuple[list[tile_entry.TileEntry], list[model_list.ModelSpec],
                    dict[str, str]]:
    """Validate an experiment request: ``(entries, runnable specs, skipped)``.

    Raises :class:`~euclid_polish_lab.eval.real_tiles.tile_entry.RealTileError`
    (unknown / not four-band tile), :class:`DiskSpaceError` (the outputs would not fit) or
    :class:`ValueError` (bad or unknown spec, nothing runnable).
    """
    entries = []
    for source, identifier in tile_refs:
        entry = listing.get_entry(source, identifier)
        if not entry.model_ready:
            raise tile_entry.RealTileError(
                409, f"{entry.ref} has no four-band LR yet ({', '.join(entry.bands)})")
        entries.append(entry)
    if not entries:
        raise ValueError("select at least one real tile (tiles=source/id,…)")
    catalog = model_list.list_specs()
    runnable: list[model_list.ModelSpec] = []
    skipped: dict[str, str] = {}
    for spec in model_specs.parse_specs(list(specs)):
        try:
            item = model_list.resolve_spec(spec, catalog)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        if item.available:
            runnable.append(item)
        else:
            skipped[item.spec] = str(item.reason)
    if not runnable:
        detail = "; ".join(f"{k}: {v}" for k, v in skipped.items()) or "no models given"
        raise ValueError(f"no runnable model in the request ({detail})")
    check_disk(entries, runnable)
    return entries, runnable, skipped


@dataclass(frozen=True)
class _TileInput:
    """One tile as the networks see it: missing pixels are zero, and its
    content hash tells whether a stored output was made from it."""

    entry: tile_entry.TileEntry
    tile: tile_entry.RealTile
    lr: np.ndarray
    lr_sha: str
    missing_fraction: float

    @classmethod
    def load(cls, entry: tile_entry.TileEntry) -> _TileInput:
        tile = listing.get_tile(entry.source, entry.id, entry=entry)
        finite = np.isfinite(tile.lr_e)
        lr = np.where(finite, tile.lr_e, 0.0).astype(np.float32)
        return cls(entry, tile, lr, sr_cache.array_sha(lr), float(1.0 - finite.mean()))

    def save(self, item: model_list.ModelSpec, sr: np.ndarray, extra: Mapping[str, Any]) -> dict[str, Any]:
        """Store one output of this tile; returns its sidecar."""
        return output_store.save_output(
            self.entry.source, self.entry.id, item, sr, lr_header=self.tile.wcs_header, lr_sha=self.lr_sha,
            extra={**extra, "nonfinite_lr_fraction": self.missing_fraction})


def _is_current(stored: Mapping[str, Any] | None, item: model_list.ModelSpec, lr_sha: str) -> bool:
    """Whether a stored output is what ``item`` would make of this input. An SR
    outside the output store records no input hash: it was made from this
    tile's own LR file, so its fingerprint alone decides."""
    if stored is None or stored.get("fingerprint") != item.fingerprint:
        return False
    return stored.get("lr_sha") == lr_sha or (bool(stored.get("legacy")) and stored.get("lr_sha") is None)


def _reuse_output(experiment_id: str, tile_input: _TileInput, item: model_list.ModelSpec,
                  stored: Mapping[str, Any]) -> tuple[dict[str, Any], Mapping[str, Any]]:
    """``(metrics, sidecar)`` of a current output: its recorded metrics, else
    the output is scored without running a model; an SR from outside the output
    store is copied into it."""
    entry = tile_input.entry
    legacy = bool(stored.get("legacy"))
    recorded = stored.get("metrics") or {}
    if not legacy and recorded.get("version") == real_metrics.METRICS_VERSION:
        return recorded, stored
    sr, _header, _meta = tile_results.load_output(entry, item.spec, current=item.fingerprint)
    metrics = real_metrics.tile_metrics(tile_input.tile.lr_e, sr)
    if legacy:
        return metrics, tile_input.save(item, sr, {"experiment_id": experiment_id, "metrics": metrics,
                                                   "from_legacy": stored.get("path")})
    return metrics, output_store.update_output_meta(entry.source, entry.id, item.spec, {"metrics": metrics})


class _ExperimentRun:
    """The running state of one experiment: its record, and the progress of its job."""

    def __init__(self, entries: Sequence[tile_entry.TileEntry], runnable: Sequence[model_list.ModelSpec],
                 record: dict[str, Any], *, tick: Progress, check: Callable[[], None]) -> None:
        self.entries = entries
        self.runnable = runnable
        self.record = record
        self._tick = tick
        self._check = check
        self._fingerprints = {item.spec: item.fingerprint for item in runnable}
        self._metrics: dict[str, list[dict[str, Any]]] = {item.spec: [] for item in runnable}
        self.needed = model_list.needed_members(runnable)
        self._total = len(entries) * (len(self.needed) + len(runnable))
        self._step = 0

    def _advance(self, message: str) -> None:
        self._step += 1
        self._tick(min(self._step, self._total), self._total, message)

    def summarize(self) -> None:
        self.record["summary"] = {spec: real_metrics.aggregate(items)
                                  for spec, items in self._metrics.items() if items}

    def run_tiles(self, runner: Any) -> None:
        """Every tile in turn; the record is written after each."""
        fingerprints = checkpoints.member_fingerprints(self.needed)
        budget = sr_cache.CacheBudget()
        counts = self.record["counts"]
        for number, entry in enumerate(self.entries, start=1):
            self._check()
            where = f"tile {number}/{len(self.entries)}"
            tile_input = _TileInput.load(entry)
            members = sr_cache.CachedTileMembers(
                entry.source, entry.id, tile_input.lr, lr_sha=tile_input.lr_sha, runner=runner,
                fingerprints=fingerprints, budget=budget,
                on_compute=lambda member, where=where: self._advance(f"{where} · member {member}"))
            self.record["results"][entry.ref] = self._run_tile(tile_input, members, where)
            counts["members_computed"] += len(members.computed)
            counts["members_reused"] += len(members.reused)
            counts["members_not_cached"] = budget.not_cached
            counts["members_evicted"] = budget.evicted
            self.summarize()
            _write_record(self.record)
        self.record["status"] = ("failed" if self.record["errors"] and not any(self._metrics.values())
                                 else "done")

    def _run_tile(self, tile_input: _TileInput, members: sr_cache.CachedTileMembers,
                  where: str) -> dict[str, Any]:
        """``{spec: result}`` on one tile; a spec that fails leaves its error in
        the record and the other results stand."""
        stored = tile_results.tile_outputs(tile_input.entry, self._fingerprints)
        results: dict[str, Any] = {}
        for item in self.runnable:
            self._check()
            try:
                results[item.spec] = self._output(tile_input, item, stored.get(item.spec), members)
            except (JobCancelled, KeyboardInterrupt):
                raise
            except Exception as exc:  # noqa: BLE001 - keep the other (tile, spec) results
                self.record["errors"][f"{tile_input.entry.ref}|{item.spec}"] = f"{type(exc).__name__}: {exc}"
            self._advance(f"{where} · {item.spec}")
        return results

    def _output(self, tile_input: _TileInput, item: model_list.ModelSpec,
                stored: Mapping[str, Any] | None, members: sr_cache.CachedTileMembers) -> dict[str, Any]:
        """The result of one spec on one tile, its output stored."""
        if stored is not None and _is_current(stored, item, tile_input.lr_sha):
            state = "reused"
            metrics, sidecar = _reuse_output(self.record["id"], tile_input, item, stored)
        else:
            state = "computed"
            sr = prediction.predict(item, members)
            metrics = real_metrics.tile_metrics(tile_input.tile.lr_e, sr)
            sidecar = tile_input.save(item, sr, {"experiment_id": self.record["id"], "metrics": metrics})
        self.record["counts"][f"outputs_{state}"] += 1
        self._metrics[item.spec].append(metrics)
        return {"state": state, "fingerprint": item.fingerprint, "file": sidecar.get("file"),
                "metrics": real_metrics.compact_metrics(metrics)}


def _new_record(identifier: str, entries: Sequence[tile_entry.TileEntry],
                runnable: Sequence[model_list.ModelSpec], skipped: Mapping[str, str], *,
                label: str | None, job_id: str | None) -> dict[str, Any]:
    return {
        "version": RECORD_VERSION, "id": identifier, "label": label or "",
        "created": datetime.now(UTC).isoformat(), "finished": None,
        "status": "running", "job_id": job_id,
        "tiles": [entry.ref for entry in entries],
        "models": [item.spec for item in runnable] + list(skipped),
        "skipped": dict(skipped),
        "fingerprints": {item.spec: item.fingerprint for item in runnable},
        "model_labels": {item.spec: item.label for item in runnable},
        "resolved_models": experiment_models.run_models(runnable),
        "definitions": real_metrics.definitions(),
        "results": {}, "summary": {}, "errors": {},
        "counts": {"members_computed": 0, "members_reused": 0,
                   "members_not_cached": 0, "members_evicted": 0,
                   "outputs_computed": 0, "outputs_reused": 0},
    }


def run_experiment(
    tile_refs: Sequence[tuple[str, str]],
    specs: Sequence[str],
    *,
    experiment_id: str | None = None,
    label: str | None = None,
    job_id: str | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    runner: Any | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run an experiment (see the module docstring); returns the record.
    ``runner`` runs a checkpoint by label
    (default :class:`.prediction.CheckpointRunner`)."""
    entries, runnable, skipped = plan(tile_refs, specs)
    record = _new_record(experiment_id or new_experiment_id(), entries, runnable, skipped,
                         label=label, job_id=job_id)
    _write_record(record)
    check = check_cancelled or (lambda: None)
    run = _ExperimentRun(entries, runnable, record, tick=progress or (lambda *_a: None), check=check)
    runner = runner or prediction.CheckpointRunner()
    started = time.monotonic()
    try:
        with _one_at_a_time(check, log):
            run.run_tiles(runner)
    except (JobCancelled, KeyboardInterrupt):
        record["status"] = "cancelled"
        raise
    except Exception as exc:
        record["status"] = "failed"
        record["errors"]["experiment"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["finished"] = datetime.now(UTC).isoformat()
        record["duration_s"] = round(time.monotonic() - started, 3)
        run.summarize()
        with contextlib.suppress(OSError, ValueError, TypeError):
            _write_record(record)
    return record


def job_result(record: Mapping[str, Any]) -> dict[str, Any]:
    """Small JSON result for the jobs API (the record itself is fetched by id)."""
    return {"experiment_id": record.get("id"), "status": record.get("status"),
            "tiles": len(record.get("tiles") or []), "models": record.get("models"),
            "errors": len(record.get("errors") or {}), "counts": record.get("counts")}


__all__ = [
    "check_disk",
    "check_experiment_id",
    "delete_tile_outputs",
    "experiments_for_tile",
    "get_experiment",
    "job_result",
    "list_experiments",
    "new_experiment_id",
    "output_bytes",
    "plan",
    "recorded_metrics",
    "records_root",
    "run_experiment",
]
