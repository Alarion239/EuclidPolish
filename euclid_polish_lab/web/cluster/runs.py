"""The runs that left a log on the cluster, whether they were submitted here or by hand.

A run is known by the name its ``.out`` and ``.err`` share. A job submitted here also has its record; a job
submitted by hand has only its files.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from typing import Any

from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster.array_jobs import submitted_params, task_count, task_names
from euclid_polish_lab.web.cluster.reconcile import refresh_from_squeue
from euclid_polish_lab.web.cluster.squeue import SqueueError, expand_array_path
from euclid_polish_lab.web.cluster.states import (
    TERMINAL_STATES,
    display_state,
    ledger_is_final,
    normalize_state,
)
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.remote import SSHRunner


@dataclass
class _Logs:
    """The two files of one run; a path is ``None`` when the file is not there."""

    out_path: str | None = None
    err_path: str | None = None
    out_size: int = 0
    err_size: int = 0
    mtime: float = 0.0

    @property
    def missing(self) -> bool:
        return not (self.out_path or self.err_path)


def page(ssh: SSHRunner, cfg: FasrcConfig, *, number: int, size: int) -> dict[str, Any]:
    """One page of the runs; page 0 has the newest. The recorded states are settled first, or a job that
    ended while nobody looked would be shown as running."""
    try:
        listed = refresh_from_squeue(ssh)
    except SqueueError:
        listed = []
    log_dir = f"{cfg.repo_path}/{cfg.logs_subdir}"
    logs = _log_files(ssh, log_dir)
    live = {str(row.get("jobid")): row.get("state") for row in listed}
    logged = {str(row.get("jobid")): row.get("state") for row in fasrc_jobs.JOBLOG.list_all()}
    runs = [_submitted_run(job, logged.get(str(job["jobid"])), live, logs)
            for job in fasrc_jobs.DB.list_recent(5000) if _run_name(job.get("log_path"))]
    submitted = {entry["name"] for run in runs for entry in (run, *run.get("tasks", ()))}
    runs += [_manual_run(name, files) for name, files in logs.items() if name not in submitted]
    runs.sort(key=lambda run: run["mtime"], reverse=True)
    start = number * size
    shown = runs[start:start + size]
    return {"ok": True, "log_dir": log_dir, "runs": shown, "total_runs": len(runs),
            "page": number, "page_size": size,
            "start_index": start + 1 if shown else 0,
            "end_index": start + len(shown) if shown else 0,
            "has_older": start + size < len(runs), "has_newer": number > 0}


def _log_files(ssh: SSHRunner, log_dir: str) -> dict[str, _Logs]:
    """Every log under ``log_dir`` by the name of its run, from one command; the directory may not exist."""
    rc, out, _err = ssh.run(
        f"{{ [ -d {shlex.quote(log_dir)} ] && "
        f"find {shlex.quote(log_dir)} -maxdepth 3 -type f "
        f"\\( -name '*.out' -o -name '*.err' \\) "
        f"-printf '%T@\\t%s\\t%p\\n' 2>/dev/null "
        f"| sort -rn -k1,1 | head -20000 ; }}; exit 0", timeout=15)
    logs: dict[str, _Logs] = {}
    for line in out.splitlines() if rc == 0 else ():
        try:
            mtime_text, size_text, path = line.split("\t")
            mtime, size = float(mtime_text), int(size_text)
        except ValueError:
            continue
        name, kind = os.path.splitext(os.path.basename(path))
        if kind not in (".out", ".err"):
            continue
        files = logs.setdefault(name, _Logs())
        if kind == ".out":
            files.out_path, files.out_size = path, size
        else:
            files.err_path, files.err_size = path, size
        files.mtime = max(files.mtime, mtime)
    return logs


def _run_name(log_path: Any) -> str:
    return os.path.basename(str(log_path or "")).removesuffix(".out")


def _submitted_run(job: dict[str, Any], logged_state: str | None, live: dict[str, str | None],
                   logs: dict[str, _Logs]) -> dict[str, Any]:
    """A job submitted here. The log path of an array is a pattern, so its files belong to its tasks."""
    params = submitted_params(job)
    db_state = normalize_state(job.get("state"))
    submitted_at = job.get("submitted_at") or 0.0
    run = {"name": _run_name(job.get("log_path")), "jobid": job.get("jobid"), "label": job.get("label"),
           "state": display_state(logged_state, db_state), "db_state": db_state or None,
           "submitted_at": submitted_at, "started_at": job.get("started_at"), "ended_at": job.get("ended_at"),
           "params": params}
    if task_count(params) == 1:
        files = logs.get(run["name"], _Logs())
        return {**run, **_files(files, job.get("log_path"), job.get("err_path")),
                "mtime": files.mtime or submitted_at}
    tasks = [_task(job, i, name, run["state"], live, logs) for i, name in enumerate(task_names(params))]
    return {**run, "array_count": len(tasks), "tasks": tasks, "out_path": None, "err_path": None,
            "out_size": sum(task["out_size"] for task in tasks),
            "err_size": sum(task["err_size"] for task in tasks),
            "mtime": max(submitted_at, *(task["mtime"] for task in tasks)),
            "missing": all(task["missing"] for task in tasks)}


def _task(job: dict[str, Any], index: int, member: str, array_state: str, live: dict[str, str | None],
          logs: dict[str, _Logs]) -> dict[str, Any]:
    """One task of an array. Once it has left ``squeue`` it has the state of the array, if that is final."""
    jobid = str(job["jobid"])
    out_path, err_path = (expand_array_path(job.get(key), jobid, index) for key in ("log_path", "err_path"))
    name = _run_name(out_path)
    files = logs.get(name, _Logs())
    final = array_state if array_state in TERMINAL_STATES or ledger_is_final(array_state) else None
    return {"index": index, "member": member, "jobid": f"{jobid}_{index}", "name": name,
            "state": live.get(f"{jobid}_{index}", final),
            **_files(files, out_path, err_path), "mtime": files.mtime}


def _files(files: _Logs, out_path: str | None, err_path: str | None) -> dict[str, Any]:
    """The files of a run, with the recorded paths where a file is not there."""
    return {"out_path": files.out_path or out_path, "err_path": files.err_path or err_path,
            "out_size": files.out_size, "err_size": files.err_size, "missing": files.missing}


def _manual_run(name: str, files: _Logs) -> dict[str, Any]:
    return {"name": name, "jobid": None, "label": None, "state": None, "submitted_at": files.mtime,
            "started_at": None, "ended_at": None, "out_path": files.out_path, "err_path": files.err_path,
            "out_size": files.out_size, "err_size": files.err_size, "mtime": files.mtime, "params": {}}
