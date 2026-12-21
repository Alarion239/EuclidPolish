"""Sending a rendered sbatch script to the cluster and recording the job."""

from __future__ import annotations

import os
import re
import shlex
import traceback
from dataclasses import dataclass
from typing import Any

from euclid_polish_lab.observability.job_log import JobRecord
from euclid_polish_lab.tracking import default_store
from euclid_polish_lab.web import fasrc_config, fasrc_jobs
from euclid_polish_lab.web.remote import SSHWriter

_SBATCH_JOBID_RE = re.compile(r"Submitted batch job (\d+)")


class _NotSubmitted(Exception):
    """Why the script did not become a job."""


@dataclass(frozen=True)
class _Job:
    """A job the cluster accepted."""

    jobid: str
    step_id: str
    label: str
    params: dict[str, Any]
    script_path: str
    log_path: str
    err_path: str
    events_path: str


def submit_sbatch_script(
    ssh: SSHWriter,
    *,
    cfg:      fasrc_config.FasrcConfig,
    built:    dict[str, Any],
    label:    str,
    params:   dict[str, Any],
    step_id:  str | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Write the script ``built``, submit it and record the job.

    ``built`` is what :func:`euclid_polish_lab.web.steps.script.render_sbatch_body` returns, with the files to
    write next to the script in ``payload_files``.

    Returns the SLURM id and the answer for the page. When nothing was submitted the id is ``None`` and
    the answer is ``{"ok": False, "error": reason}``.
    """
    repo = cfg.repo_path
    script_path = f"{repo}/{built['script']}"
    try:
        _check_entry(ssh, repo, built.get("entry"))
        files = _payloads(repo, built.get("payload_files") or {})
        _make_directories(ssh, {os.path.dirname(path) for path in (script_path, *files)})
        for path, content in files.items():
            _write(ssh, path, content, what=f"job payload {os.path.basename(path)}", timeout=60)
        _write(ssh, script_path, built["body"], what="script", timeout=20, executable=True)
        jobid = _sbatch(ssh, repo, built["script"])
    except _NotSubmitted as exc:
        return None, {"ok": False, "error": str(exc)}

    job = _Job(jobid, step_id or "", label, params, script_path,
               f"{repo}/{built['out']}", f"{repo}/{built['err']}", f"{repo}/{built['events']}")
    _record(job)
    answer: dict[str, Any] = {
        "ok": True, "jobid": jobid, "label": label, "log_path": job.log_path,
        "events_path": job.events_path, "params": params,
    }
    if step_id:
        answer["step_id"] = step_id
    return jobid, answer


def _check_entry(ssh: SSHWriter, repo: str, entry: str | None) -> None:
    """Refuse a job whose entry script the cluster's checkout does not have: it would wait in the queue and
    then die at its first line. ``stat`` also makes NFS look again, which a cached shell lookup does not."""
    if not entry:
        return
    rc, _out, _err = ssh.run(f"stat {shlex.quote(repo + '/' + entry)} >/dev/null 2>&1", timeout=15)
    if rc != 0:
        raise _NotSubmitted(
            f"{entry} is not in the FASRC repo at {repo} — "
            "the checkout there is behind. Run `git pull` in that "
            "directory (or push your branch first), wait a few seconds "
            "for NFS to catch up, then resubmit.")


def _payloads(repo: str, payload_files: Any) -> dict[str, str]:
    """The files that go with the script, by their absolute remote path, which must be in the repository."""
    if not isinstance(payload_files, dict):
        raise _NotSubmitted("job payload files are malformed")
    root = os.path.normpath(repo)
    files: dict[str, str] = {}
    for relative_path, content in payload_files.items():
        if not isinstance(relative_path, str) or not isinstance(content, str):
            raise _NotSubmitted("job payload files are malformed")
        path = os.path.normpath(os.path.join(root, relative_path))
        if not relative_path or os.path.isabs(relative_path) or not path.startswith(root + os.sep):
            raise _NotSubmitted(f"invalid job payload path: {relative_path!r}")
        files[path] = content
    return files


def _make_directories(ssh: SSHWriter, directories: set[str]) -> None:
    rc, _out, err = ssh.run("mkdir -p " + " ".join(map(shlex.quote, sorted(directories))), timeout=20)
    if rc != 0:
        raise _NotSubmitted(f"failed to create script directory: {err.strip()}")


def _write(ssh: SSHWriter, path: str, content: str, *, what: str, timeout: int,
           executable: bool = False) -> None:
    rc, _out, err = ssh.write_text(path, content, executable=executable, timeout=timeout)
    if rc != 0:
        raise _NotSubmitted(f"failed to write {what}: {err.strip()}")


def _sbatch(ssh: SSHWriter, repo: str, script: str) -> str:
    rc, out, err = ssh.run(f"cd {repo} && sbatch {script}", timeout=20)
    if rc != 0:
        raise _NotSubmitted(f"sbatch failed: {err.strip()}")
    match = _SBATCH_JOBID_RE.search(out)
    if not match:
        raise _NotSubmitted(f"unparseable sbatch output: {out}")
    return match.group(1)


def _record(job: _Job) -> None:
    """Enter the job in the database, the CSV log and the tracking notebook.

    The job is already in the cluster's queue, so a failing log or notebook is printed and does not
    make the submission look failed."""
    fasrc_jobs.DB.insert(
        job.jobid, label=job.label, params=job.params, script_path=job.script_path,
        log_path=job.log_path, err_path=job.err_path, events_path=job.events_path)
    if job.step_id:
        fasrc_jobs.DB.set_step_id(job.jobid, job.step_id)
    for log in (_log_submission, _log_in_notebook):
        try:
            log(job)
        except Exception:  # noqa: BLE001 - the job runs whatever the logs do
            traceback.print_exc()


def _log_submission(job: _Job) -> None:
    params = job.params
    fasrc_jobs.JOBLOG.record_submission(JobRecord(
        jobid=job.jobid,
        step_id=job.step_id,
        label=job.label,
        partition=str(params.get("partition", "")),
        req_cpus=int(params.get("n_cpus") or 0),
        req_gpus=int(params.get("n_gpus") or 0),
        req_memory=str(params.get("memory", "")),
        req_time_limit=str(params.get("time_limit", "")),
        params_json=fasrc_jobs.task_params_json(params),
        script_path=job.script_path,
        log_path=job.log_path,
        err_path=job.err_path,
        events_path=job.events_path,
    ))


def _log_in_notebook(job: _Job) -> None:
    default_store().log_fasrc_job({
        "jobid":       job.jobid,
        "step_id":     job.step_id,
        "label":       job.label,
        "params":      job.params,
        "script_path": job.script_path,
        "log_path":    job.log_path,
        "err_path":    job.err_path,
        "events_path": job.events_path,
    })
