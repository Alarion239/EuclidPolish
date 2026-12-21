"""Training curves of models that are still on FASRC, for Runs › History.

The curve of a model on this machine comes from its ``training_log.csv``. A
model that trains, or that finished and was not pulled yet, has no local log:
its curve is read from the event file of its job, where the trainer writes one
``metric`` event per validation with the columns of a training-log row. Every
model of an ``ensemble_train`` job submitted within :data:`MAX_AGE_S` that is
neither registered here nor archived gets an entry. One SSH call reads the
``metric`` lines of all the files, and the result is reused for :data:`TTL_S`
seconds, because the page asks again while a model trains.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
from collections.abc import Iterable, Sequence
from typing import Any

from euclid_polish.io.tolerant import as_int, finite, truthy
from euclid_polish.training.kinds import LOSSES, POLISH
from euclid_polish.training.settings import setting_default
from euclid_polish_lab.eval.stored_models.training_curves import series_from_records
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster import squeue
from euclid_polish_lab.web.helpers import training_jobs
from euclid_polish_lab.web.remote import STATE, SSHError

#: Members of ``ensemble_train`` jobs submitted this recently (seconds) are
#: shown until they are pulled.
MAX_AGE_S = 3 * 24 * 3600.0
#: Seconds one fetch of the remote curves is reused.
TTL_S = 20.0

_RECORD_SEP = "\x1e"
_cache: dict[str, Any] = {"at": 0.0, "key": None, "members": []}
_lock = threading.Lock()


def _facets(params: dict[str, Any], index: int) -> dict[str, Any]:
    """What array task ``index`` of a job trains with, under the keys of a local curve."""
    values = training_jobs.task_values(params, index)
    settings = training_jobs.task_settings(values)
    learned = settings["learn_output_knee"]
    return {
        "loss_norm": values.get("loss") or LOSSES[POLISH][0],
        "blocks": settings["num_res_blocks"] or setting_default("num_res_blocks"),
        "asinh_knee": finite(values.get("asinh_knee")),
        "asinh_knees": settings["asinh_knees"],
        "output_knee": None if learned else settings["output_knee"],
        "learned_output_knee": learned,
        "knee_loss": values.get("knee_loss") if settings["asinh_knees"] else None,
        "target_steps": as_int(params.get("steps")),
        "starless": truthy(values.get("starless")),
    }


def remote_tasks(rows: Sequence[dict], skip: set[str], *,
                 now: float, max_age_s: float = MAX_AGE_S) -> list[dict]:
    """One entry per member of the ``rows`` (``ensemble_train`` job-DB rows,
    newest first) submitted within ``max_age_s`` whose name is not in
    ``skip``: ``{name, jobid, events_path, facets}``. A member trained by
    several of these jobs is taken from the newest."""
    out: list[dict] = []
    seen = set(skip)
    for row in rows:
        submitted = finite(row.get("submitted_at"))
        if submitted is None or now - submitted > max_age_s:
            continue
        params = training_jobs.job_params(row)
        in_array = (as_int(params.get("array_count")) or 1) > 1
        jobid = str(row.get("jobid") or "")
        for i, name in enumerate(training_jobs.trained_names(params)):
            if name in seen:
                continue
            path = (squeue.expand_array_path(row.get("events_path"), jobid, i)
                    if in_array else row.get("events_path"))
            if not path or "%" in str(path):
                continue
            seen.add(name)
            out.append({"name": name, "jobid": jobid, "events_path": str(path),
                        "facets": _facets(params, i)})
    return out


def parse_metric_streams(text: str, n: int) -> list[list[dict]]:
    """Split the output of :func:`_fetch_command` into ``n`` lists of
    ``metric`` event values (malformed lines are skipped)."""
    out: list[list[dict]] = [[] for _ in range(n)]
    for chunk in text.split(_RECORD_SEP)[1:]:
        head, _, body = chunk.partition("\n")
        try:
            i = int(head.strip())
        except ValueError:
            continue
        if not 0 <= i < n:
            continue
        for line in body.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            value = event.get("value") if isinstance(event, dict) else None
            if event.get("kind") == "metric" and isinstance(value, dict):
                out[i].append(value)
    return out


def _fetch_command(paths: Sequence[str]) -> str:
    parts = [f"printf '{_RECORD_SEP}{i}\\n'; grep -E '\"kind\" *: *\"metric\"' "
             f"{shlex.quote(p)} 2>/dev/null;" for i, p in enumerate(paths)]
    return " ".join(parts) + " exit 0"


def remote_entries(tasks: Sequence[dict], streams: Sequence[list[dict]]) -> list[dict]:
    """Curve entries (the shape of the local ones, plus ``remote``, ``jobid``,
    ``last_step`` and ``finished``) for the tasks whose stream has a curve."""
    out = []
    for task, values in zip(tasks, streams, strict=True):
        series = series_from_records(values)
        if series is None:
            continue
        facets = task["facets"]
        last = max((int(v["step"]) for v in values if as_int(v.get("step")) is not None),
                   default=None)
        target = facets.get("target_steps") or as_int(next(
            (v.get("total") for v in reversed(values) if v.get("total")), None))
        out.append({
            "name": task["name"],
            "label": f"{task['name'].removeprefix('member_')}·psnr",
            **series,
            **facets,
            "target_steps": target,
            "remote": True,
            "jobid": task["jobid"],
            "last_step": last,
            "finished": bool(target and last is not None and last >= target),
        })
    return out


def _tagged(members: Iterable[dict], universal: set[str]) -> list[dict]:
    """Copies of ``members`` with ``universal`` = the job log created that
    member as a universal model."""
    return [{**m, "universal": m.get("name") in universal} for m in members]


def remote_training_curves(local_names: Iterable[str], archived_names: Iterable[str], *,
                           universal_names: Iterable[str] = ()) -> tuple[list[dict], str | None]:
    """The curves of the models of recent ``ensemble_train`` jobs that are on FASRC only, and why they are
    missing if they could not be read.

    A model in ``local_names`` (registered here) or ``archived_names`` gets no entry. Each entry carries
    ``universal``: whether its name is in ``universal_names``. The curves are reused for :data:`TTL_S`
    seconds."""
    now = time.time()
    tasks = remote_tasks(fasrc_jobs.DB.list_by_step("ensemble_train"),
                         set(local_names) | set(archived_names), now=now)
    if not tasks:
        return [], None
    universal = set(universal_names)
    key = tuple((t["name"], t["events_path"]) for t in tasks)
    with _lock:
        if _cache["key"] == key and now - _cache["at"] < TTL_S:
            return _tagged(_cache["members"], universal), None
    ssh = STATE.ssh
    if ssh is None or not ssh.is_connected():
        return [], "not connected to FASRC"
    try:
        rc, text, err = ssh.run(_fetch_command([t["events_path"] for t in tasks]), timeout=20)
    except (SSHError, OSError, subprocess.TimeoutExpired) as exc:
        return [], str(exc)
    if rc != 0:
        return [], f"reading the curves ended with code {rc}: {err.strip()}"
    members = remote_entries(tasks, parse_metric_streams(text, len(tasks)))
    with _lock:
        _cache.update(at=now, key=key, members=members)
    return _tagged(members, universal), None
