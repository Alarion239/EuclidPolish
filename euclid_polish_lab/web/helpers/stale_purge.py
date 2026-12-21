"""Automatic purge of cached network outputs no reader can reuse.

Jobs that replace or remove a checkpoint request a purge
(:func:`euclid_polish_lab.web.helpers.purge_requests.request_stale_purge`); the
job registry's finish hook (:func:`on_job_finished`) starts one job of kind
:data:`JOB_KIND` once no job runs, so a running experiment never loses an
output it reads. The purge deletes exactly what the cache's next writer would
discard (:func:`~euclid_polish_lab.eval.stored_models.sr_cache.purge_stale`)."""

from __future__ import annotations

from typing import Any

from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations, sr_cache
from euclid_polish_lab.web.helpers.purge_requests import clear_pending, read_pending
from euclid_polish_lab.web.jobs import REGISTRY, Job, JobRegistry

JOB_KIND = "storage-purge-stale"
JOB_LABEL = "Storage: delete stale cubes"


def purge_stale_caches() -> dict[str, Any]:
    """Delete every cached output no reader can reuse; what went.

    Nothing is deleted while the folder of the models shows no checkpoint: an
    unreadable folder must not read as "every model departed"."""
    base = locations.ensemble_dir()
    models = [*ensemble_registry.active_member_dirs(base), *ensemble_registry.universal_member_dirs(base)]
    if any(ensemble_registry.member_fingerprint(folder) is not None for folder in models):
        removed = sr_cache.purge_stale(base)
    else:
        removed = {"bytes_freed": 0, "files_deleted": 0, "members": []}
    return {"member_sr_cache": removed, "bytes_freed": removed["bytes_freed"],
            "files_deleted": removed["files_deleted"]}


def _size(nbytes: int) -> str:
    return f"{nbytes / 1e9:.2f} GB" if nbytes >= 1e8 else f"{nbytes / 1e6:.1f} MB"


def job_stale_purge(cap) -> dict[str, Any]:
    """The purge as a job: log what went, then clear the request it served."""
    token = (read_pending() or {}).get("requested_at")
    cap.tick(0, 1, "experiments member-SR cache")
    report = purge_stale_caches()
    cap.tick(1, 1, "done")
    removed = report["member_sr_cache"]
    if removed["files_deleted"]:
        print(f"  experiments member-SR cache: {', '.join(removed['members'])} — "
              f"{removed['files_deleted']} files, {_size(removed['bytes_freed'])}")
        print(f"freed {_size(report['bytes_freed'])} in {report['files_deleted']} files")
    else:
        print("nothing stale")
    clear_pending(token)
    return report


def maybe_start_stale_purge(registry: JobRegistry | None = None) -> str | None:
    """Start the purge job when one is requested and no job runs; its id."""
    registry = registry or REGISTRY
    if read_pending() is None:
        return None
    if any(job.get("status") == "running" for job in registry.list(summary=True)):
        return None
    job, started = registry.spawn_exclusive(JOB_LABEL, job_stale_purge, kind=JOB_KIND)
    return job.job_id if started else None


def on_job_finished(job: Job, registry: JobRegistry | None = None) -> None:
    """Registry finish hook. Never reacts to the purge's own job, so a failing
    purge retries after the next other job instead of in a loop."""
    if job.kind != JOB_KIND:
        maybe_start_stale_purge(registry)
