"""The jobs that wait or run now, with the progress they write into their event streams."""

from __future__ import annotations

import subprocess
from typing import Any

from euclid_polish_lab.web import fasrc_jobs, fasrc_queue
from euclid_polish_lab.web.cluster.accounting import fetch_live_jobstats
from euclid_polish_lab.web.cluster.array_jobs import submitted_params, task_count, task_names
from euclid_polish_lab.web.cluster.reconcile import refresh_from_squeue
from euclid_polish_lab.web.cluster.squeue import SqueueError, array_squeue_rows, expand_array_path
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.job_status import JobStatus, JobStatusFetcher
from euclid_polish_lab.web.remote import SSHError, SSHRunner


def current_submission(ssh: SSHRunner) -> dict[str, Any]:
    """The newest job that waits or runs with its full status (``current``), and all such jobs (``live``).

    ``stale`` says that ``squeue`` did not answer in time: the jobs are then shown as last recorded, without
    asking for their events, which would hang as well. The next poll asks again. The queue is not advanced
    here, because a GET must never submit a job.
    """
    stale = False
    try:
        listed = refresh_from_squeue(ssh)
    except SqueueError:
        listed = []
    except (subprocess.TimeoutExpired, SSHError):
        listed, stale = [], True
    jobs = [{**job, **_squeue_fields(job, listed), "progress_step": None, "progress_total": None}
            for job in fasrc_jobs.DB.list_live()]
    answer = {"ok": True, "stale": stale, "queue": fasrc_queue.QUEUE.public(), "live": jobs, "current": None}
    if not jobs:
        return answer
    newest = jobs[0]
    if stale:
        return {**answer, "current": {"job": newest, "status": None}}

    statuses = _statuses(ssh, jobs)
    for job, of_job in zip(jobs, statuses, strict=True):
        job["progress_step"], job["progress_total"] = _progress(of_job)
    return {**answer, "current": {"job": newest, **_detail(ssh, newest, statuses[0], listed)}}


def _squeue_fields(job: dict[str, Any], listed: list[dict[str, Any]]) -> dict[str, Any]:
    """The columns only ``squeue`` knows: start, nodes, times and why a job waits. An array takes them from a
    running task, else from its first."""
    rows = array_squeue_rows(str(job["jobid"]), listed)
    row = next((row for row in rows if row.get("state") == "RUNNING"), rows[0] if rows else {})
    return {key: row[key] for key in ("start_time", "reason", "nodes", "time", "time_limit") if row.get(key)}


def _statuses(ssh: SSHRunner, jobs: list[dict[str, Any]]) -> list[list[JobStatus]]:
    """The status of every task of each job, read in one command. Besides the first job only running ones are
    read: a waiting job has not written anything."""
    paths = [_events_paths(job) if job is jobs[0] or job.get("state") == "RUNNING" else [] for job in jobs]
    fetched = iter(JobStatusFetcher(ssh=ssh).fetch_many([path for of_job in paths for path in of_job]))
    return [[next(fetched) for _ in of_job] for of_job in paths]


def _events_paths(job: dict[str, Any]) -> list[str | None]:
    count = task_count(submitted_params(job))
    if count == 1:
        return [job.get("events_path")]
    return [expand_array_path(job.get("events_path"), job["jobid"], i) for i in range(count)]


def _progress(statuses: list[JobStatus]) -> tuple[int | None, int | None]:
    """The step a job is at and its total; ``(None, None)`` until a task reports one.

    The tasks of an array can differ in length. The array is at the share of all their steps that is done,
    told in steps of the longest task, and a task without a report counts as that long.
    """
    known = [status.step for status in statuses if status.step is not None and status.step.total > 0]
    if not known:
        return None, None
    if len(statuses) == 1:
        return known[0].current, known[0].total
    longest = max(step.total for step in known)
    planned = sum(step.total for step in known) + longest * (len(statuses) - len(known))
    done = sum(min(step.current, step.total) for step in known)
    return round(longest * done / planned), longest


def _detail(ssh: SSHRunner, job: dict[str, Any], statuses: list[JobStatus],
            listed: list[dict[str, Any]]) -> dict[str, Any]:
    """Status and use of the allocation of a plain job, or the tasks of an array."""
    params = submitted_params(job)
    if len(statuses) == 1:
        running = job.get("state") == "RUNNING"
        return {"status": statuses[0].to_dict(), "array": None,
                "accounting": fetch_live_jobstats(ssh, str(job["jobid"])) if running else None}
    rows = {row.get("jobid"): row for row in listed}
    tasks = []
    for task, status in zip(_tasks(job, statuses), statuses, strict=True):
        row = rows.get(task["jobid"], {})
        done = status.step is not None and 0 < status.step.total <= status.step.current
        tasks.append({**task, "state": row.get("state") or ("COMPLETED" if done else "NOT_IN_QUEUE"),
                      "reason": row.get("reason"), "nodes": row.get("nodes"), "time": row.get("time")})
    return {"status": None, "accounting": None,
            "array": {"count": len(tasks), "max_parallel": params.get("array_max_parallel"), "tasks": tasks}}


def _tasks(job: dict[str, Any], statuses: list[JobStatus]) -> list[dict[str, Any]]:
    names = task_names(submitted_params(job))
    return [{"index": i, "member": name, "jobid": f"{job['jobid']}_{i}", "status": status.to_dict()}
            for i, (name, status) in enumerate(zip(names, statuses, strict=True))]


def job_status(ssh: SSHRunner | None, jobid: str) -> dict[str, Any]:
    """The status of one recorded job; empty while it waits, or without a session."""
    job = fasrc_jobs.DB.get(jobid)
    if not job:
        raise Refused("unknown jobid", 404)
    fetcher = JobStatusFetcher(ssh=ssh)
    paths = _events_paths(job)
    status = array = None
    if len(paths) == 1:
        status = fetcher.fetch(paths[0]).to_dict()
    else:
        array = {"count": len(paths), "tasks": _tasks(job, fetcher.fetch_many(paths))}
    return {"ok": True, "jobid": jobid, "state": job.get("state"), "events_path": job.get("events_path"),
            "status": status, "array": array}
