"""The synthetic training records on this computer: their state, copying them from the cluster, and
super-resolving them with the production model."""

from __future__ import annotations

import os
import posixpath
from collections.abc import Sequence
from typing import Any

import numpy as np

from euclid_polish.image import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.io.tolerant import comma_list
from euclid_polish_lab.eval.model_identity import current_eval_identity
from euclid_polish_lab.eval.production_model import load_production_model
from euclid_polish_lab.io.fasrc_cache import records_local_dir, records_remote_dir
from euclid_polish_lab.web import fasrc_fetcher
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.helpers import sky_records
from euclid_polish_lab.web.helpers.purge_requests import request_stale_purge
from euclid_polish_lab.web.jobs import REGISTRY, Job

SYNC_KINDS = ("dirty", "hr", "clean", "sources")
_SYNC_JOB_KIND = "sky-sync"
_GENERATE_JOB_KIND = "sky-generate-sr"
#: Above the limit of the cache for one file: a split is several GB, and it was asked for.
_SYNC_MAX_BYTES = 5 * 1024 * 1024 * 1024


def status() -> dict[str, Any]:
    """What is here, from the headers of the files, and whether the SR cubes are those of the model that
    would run now."""
    records_dir = records_local_dir()
    subsets = sky_records.present_subsets(records_dir)
    has_model = sky_records.checkpoint_present()
    identity = current_eval_identity()
    splits = {}
    for subset, entry in sky_records.records_inventory(records_dir).items():
        records = tfrecord_path(records_dir, f"dirty_{subset}")
        splits[subset] = {**entry, "sr": sky_records.sr_state(
            subset, identity, records if os.path.exists(records) else None)}
    return {
        "records": bool(subsets),
        "checkpoint": has_model,
        "can_generate": bool(subsets) and has_model,
        "subsets": subsets,
        "sr": {subset: sky_records.sr_count(subset) for subset in sky_records.SUBSETS},
        "records_dir": records_dir,
        "splits": splits,
        "model": identity,
        "sync_job": _running_job_id(_SYNC_JOB_KIND),
        "generate_job": _running_job_id(_GENERATE_JOB_KIND),
    }


def _running_job_id(kind: str) -> str | None:
    return next((str(job["job_id"]) for job in REGISTRY.list(summary=True)
                 if job.get("kind") == kind and job.get("status") == "running"), None)


def _names(text: str, default: Sequence[str]) -> list[str]:
    """The names of a comma list, each once; ``default`` for an empty text."""
    if not text:
        return list(default)
    return list(dict.fromkeys(comma_list(text)))


# ---------------------------------------------------------------------------
# From the cluster
# ---------------------------------------------------------------------------

def _already_running(job: Job) -> dict[str, Any]:
    return {"job_id": job.job_id, "already_running": True}


def start_sync(subsets_text: str, kinds_text: str, *, include_train: bool) -> dict[str, Any]:
    """Copy record files (a job, one at a time); returns its id with the splits and the names of the files.

    The test split scores the models and the validate split checks them during training, so those two are
    the default; the train split is large and has to be asked for.
    """
    subsets = _names(subsets_text, ["test", "validate", *(["train"] if include_train else [])])
    kinds = _names(kinds_text, SYNC_KINDS)
    _refuse_unknown("subsets", subsets, sky_records.SUBSETS)
    _refuse_unknown("kinds", kinds, SYNC_KINDS)
    targets = sync_targets(records_remote_dir(), subsets, kinds)
    job, started = REGISTRY.spawn_exclusive(
        f"records: sync {'+'.join(subsets)} from FASRC", lambda cap: copy_records(cap, targets, subsets),
        kind=_SYNC_JOB_KIND)
    if not started:
        return _already_running(job)
    return {"job_id": job.job_id, "subsets": subsets, "files": list(targets)}


def _refuse_unknown(what: str, names: Sequence[str], known: Sequence[str]) -> None:
    if not names or any(name not in known for name in names):
        raise Refused(f"{what} must be a comma list of {'|'.join(known)}")


def sync_targets(remote_dir: str, subsets: list[str], kinds: list[str]) -> dict[str, str]:
    """``<kind>_<subset>`` → the file on the cluster. The sources are a table, the others are records."""
    return {f"{kind}_{subset}": f"{remote_dir}/{kind}_{subset}.{'csv' if kind == 'sources' else 'tfrecord'}"
            for kind in kinds for subset in subsets}


def copy_records(cap, targets: dict[str, str], subsets: list[str]) -> dict[str, Any]:
    """Copy the files that are there. A data set from before a split existed has no file for it; that is
    reported, and only a copy without any file is an error.

    The folder of the records is pinned in the cache (``fasrc_fetcher.pinned_mirrors``), so neither these
    files nor a later pull can push one of them out.
    """
    results: dict[str, dict[str, Any]] = {}
    for position, (name, remote) in enumerate(targets.items()):
        cap.tick(position, len(targets), f"pulling {name}")
        fetched = fasrc_fetcher.fetch_one_file(remote, force=True, max_bytes=_SYNC_MAX_BYTES)
        results[name] = {"ok": fetched.ok, "size_bytes": fetched.size_bytes}
        if fetched.ok:
            cap.write(f"{name}: {(fetched.size_bytes or 0) / 1e6:.1f} MB\n")
        else:
            results[name]["error"] = fetched.error
            cap.write(f"{name}: not pulled — {fetched.error}\n")
    pulled = [name for name, result in results.items() if result["ok"]]
    copy_provenance(cap, {name: targets[name] for name in pulled}, results)
    cap.tick(len(targets), len(targets), "done")
    if not pulled:
        reasons = "; ".join(f"{name}: {result['error']}" for name, result in results.items())
        raise RuntimeError(f"nothing pulled — generate the records on FASRC first? {reasons[:600]}")
    request_stale_purge(f"synced records {', '.join(pulled)}")
    return {"ok": True, "files": results, "subsets": subsets, "include_train": "train" in subsets}


def copy_provenance(cap, pulled: dict[str, str], results: dict[str, dict[str, Any]]) -> None:
    """Copy the note beside every pulled record file: what the generation used, such as the PSFs.

    Old records have none, which ``results`` and the log of the job say.
    """
    for name, remote in pulled.items():
        artifact_id = (None if name.startswith("sources_")
                       else sky_records.records_artifact_id(fasrc_fetcher.local_path_for(remote)))
        if artifact_id is None:
            continue
        note = posixpath.join(posixpath.dirname(remote), sky_records.artifact_sidecar_name(artifact_id))
        fetched = fasrc_fetcher.fetch_one_file(note, force=True)
        results[name]["provenance"] = bool(fetched.ok)
        if not fetched.ok:
            cap.write(f"{name}: no provenance sidecar ({fetched.error})\n")


# ---------------------------------------------------------------------------
# Super-resolution
# ---------------------------------------------------------------------------

def start_generating(subsets_text: str, *, overwrite: bool) -> dict[str, Any]:
    """Super-resolve the dirty records of the named splits, or of all that are here (a job, one at a time);
    returns its id with the splits."""
    records_dir = records_local_dir()
    present = sky_records.present_subsets(records_dir)
    if not present:
        raise Refused("no sky records — sync them first")
    if not sky_records.checkpoint_present():
        raise Refused("no production model on disk — pull one and choose it in Models › Universal")
    subsets = _names(subsets_text, present)
    if unknown := [subset for subset in subsets if subset not in sky_records.SUBSETS]:
        raise Refused(f"unknown split(s): {', '.join(unknown)}")
    if missing := [subset for subset in subsets if subset not in present]:
        raise Refused(f"no dirty records for: {', '.join(missing)}")
    job, started = REGISTRY.spawn_exclusive(
        f"records: generate SR ({'+'.join(subsets)}{', overwrite' if overwrite else ''})",
        lambda cap: _generate(cap, records_dir, subsets, overwrite), kind=_GENERATE_JOB_KIND)
    if not started:
        return _already_running(job)
    return {"job_id": job.job_id, "subsets": subsets, "overwrite": overwrite}


def _generate(cap, records_dir: str, subsets: list[str], overwrite: bool) -> dict[str, Any]:
    """Super-resolve each split. The model and the records it read are written beside the cubes, which is
    how :func:`status` knows that they are old."""
    def log(message: str) -> None:
        cap.write(message if message.endswith("\n") else message + "\n")

    model = load_production_model(log=log)
    os.makedirs(sky_records.sky_sr_dir(), exist_ok=True)
    generated: dict[str, int] = {}
    skipped: list[str] = []
    for subset in subsets:
        records = tfrecord_path(records_dir, f"dirty_{subset}")
        if not os.path.exists(records):
            skipped.append(subset)
            continue
        if sky_records.sr_count(subset) > 0:
            if not overwrite:
                log(f"{subset}: SR exists — skipped (overwrite to regenerate)")
                skipped.append(subset)
                continue
            log(f"{subset}: removed {sky_records.clear_sr(subset)} old SR cubes")
        images = model.upsample_batch(
            ImageSet.read(records), log=log,
            on_progress=lambda i, total, label, name=subset: cap.tick(i, total, f"{name}: {label}"))
        for index, image in enumerate(images):
            np.save(sky_records.sr_path(subset, index), image.data)
        sky_records.write_sr_manifest(subset, model.identity, records, count=len(images),
                                      model_label=model.label)
        generated[subset] = len(images)
    return {"generated": generated, "skipped": skipped, "model": model.label, "identity": model.identity}
