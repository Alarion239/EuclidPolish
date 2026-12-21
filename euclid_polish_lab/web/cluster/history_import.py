"""Runs submitted outside this console: read the cluster's accounting and model folders, and add to the job
log what it lacks.

Nothing is written on the cluster: one ``sacct`` of the user's jobs, the ``origin.json`` of each model folder
and a listing of the log files. A job is added when its name is that of a step of the console and the log
does not have its id. A job that is still queued or running is left out: nothing would settle its row, and
Live lists it. A row the console wrote is never changed; an imported one is brought up to date.

A model is credited to a training job only when its ``origin.json`` was written while exactly one training
job ran; otherwise the job's models stay unknown rather than guessed.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish.training.kinds import RetiredError
from euclid_polish.training.recipe import recorded_settings
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.observability.job_log import SETTINGS_UNKNOWN, JobRecord
from euclid_polish_lab.web import fasrc_jobs, sacct
from euclid_polish_lab.web.cluster.runs import log_files
from euclid_polish_lab.web.cluster.states import LIVE_STATES, normalize_state
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.fasrc_mirror import remote_ensemble_dir
from euclid_polish_lab.web.jobs import REGISTRY as JOB_REGISTRY
from euclid_polish_lab.web.jobs import Job
from euclid_polish_lab.web.remote import SSHRunner
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS

#: How far back ``sacct`` is asked.
HISTORY_DAYS = 400
#: The source mark of an imported row, a private key of its params.
SOURCE = "cluster"
#: A model folder's ``origin.json`` is written at the start of its job, give or take the clocks.
_CLOCK_SLACK = timedelta(minutes=5)
#: What ``sacct`` is asked for: the fields of the accounting, then what only a new row needs. The job name
#: is last because it may hold the separator.
_EXTRA = ("Submit", "Partition", "JobName")
_FIELDS = (*sacct._SACCT_FIELDS, *_EXTRA)
_STEP_NAMES = re.compile(r"-\d{8}-\d{6}$")


@dataclass
class _Run:
    """One job of the accounting with its step rows."""

    jobid: str
    step_id: str
    name: str
    lines: list[dict[str, str]]

    def head(self, key: str) -> str:
        job = next((row for row in self.lines if "." not in row["JobID"]), self.lines[0])
        return job.get(key, "")

    @property
    def live(self) -> bool:
        """Whether the job, or a task of it, is still queued or running."""
        return any(normalize_state(row["State"]) in LIVE_STATES
                   for row in self.lines if "." not in row["JobID"])

    @property
    def tasks(self) -> int:
        return len({row["JobID"] for row in self.lines if re.fullmatch(r"\d+_\d+", row["JobID"])})


def sacct_command(since: str) -> str:
    return f'sacct -u "$USER" -S {shlex.quote(since)} -P --noheader -o {",".join(_FIELDS)}'


def _step_of(name: str) -> str | None:
    """The step that submits jobs of this name (``<job name>`` or ``<job name>-<date>-<time>``)."""
    stem = _STEP_NAMES.sub("", name)
    return next((step_id for step_id, step in STEPS.by_id.items() if step.job_name == stem), None)


def parse_runs(text: str) -> tuple[list[_Run], int]:
    """``(runs of the console's steps, how many other jobs there were)`` from the output of
    :func:`sacct_command`; a line that is not one is skipped."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for line in text.splitlines():
        values = line.split("|", len(_FIELDS) - 1)
        if len(values) != len(_FIELDS) or not (found := re.match(r"(\d+)(?=$|[_.])", values[0])):
            continue
        grouped.setdefault(found.group(1), []).append(dict(zip(_FIELDS, values, strict=True)))
    runs, others = [], 0
    for jobid, lines in grouped.items():
        name = next((row["JobName"] for row in lines if "." not in row["JobID"]), "")
        step_id = _step_of(name)
        if step_id is None:
            others += 1
        else:
            runs.append(_Run(jobid, step_id, name, lines))
    return runs, others


def _zone(offset: str) -> timezone:
    """The cluster's offset from UTC, from ``date +%z``; UTC when it cannot be read."""
    found = re.fullmatch(r"([+-])(\d\d)(\d\d)", offset.strip())
    if not found:
        return UTC
    sign = -1 if found.group(1) == "-" else 1
    return timezone(sign * timedelta(hours=int(found.group(2)), minutes=int(found.group(3))))


def _moment(text: Any, zone: timezone) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=zone)


def members_command(folder: str) -> str:
    """Each model folder, with its ``origin.json`` after a marker line."""
    quoted = shlex.quote(folder)
    return (f"for d in {quoted}/member_*; do [ -d \"$d\" ] || continue; "
            f"printf '@@ %s\\n' \"$d\"; cat \"$d/origin.json\" 2>/dev/null; echo; done; exit 0")


def parse_members(text: str) -> dict[str, dict[str, Any]]:
    """``{name: origin}``; a folder without a readable ``origin.json`` has ``{}``."""
    found: dict[str, dict[str, Any]] = {}
    for block in re.split(r"^@@ ", text, flags=re.MULTILINE)[1:]:
        path, _, body = block.partition("\n")
        try:
            name = ensemble_registry.member_name(path.strip().rsplit("/", 1)[-1])
        except ValueError:
            continue
        try:
            origin = json.loads(body)
        except ValueError:
            origin = {}
        found[name] = origin if isinstance(origin, dict) else {}
    return found


def assign_members(runs: list[_Run], members: Mapping[str, Mapping[str, Any]],
                   zone: timezone) -> dict[str, list[str]]:
    """``{jobid: model names}``: the models whose ``origin.json`` was written while only that training job
    ran. A forked or continued job writes no new folder, so its models keep the job that created them."""
    windows = []
    for run in runs:
        start = _moment(run.head("Start"), zone)
        if run.step_id == "ensemble_train" and start is not None:
            ends = [end for row in run.lines if (end := _moment(row.get("End"), zone)) is not None]
            windows.append((run.jobid, start - _CLOCK_SLACK, max(ends, default=datetime.now(UTC))))
    assigned: dict[str, list[str]] = {}
    for name, origin in sorted(members.items()):
        created = _moment(origin.get("created_at"), UTC)
        if created is None:
            continue
        inside = [jobid for jobid, start, end in windows if start <= created <= end]
        if len(inside) == 1:
            assigned.setdefault(inside[0], []).append(name)
    return assigned


def _training_params(names: list[str], members: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The params of an imported training job, from the ``origin.json`` of the models it created."""
    origins = [members[name] for name in names]
    entries = []
    for origin in origins:
        try:
            entries.append(recorded_settings(origin))
        except (RetiredError, ValueError, TypeError, AttributeError):
            entries.append({})
    batches = {tolerant.as_int(entry.get("batch_size")) for entry in entries}
    params: dict[str, Any] = {"mode": "fork" if origins[0].get("op") == "fork" else "add",
                              "member_names": ",".join(names), "count": len(names),
                              "member_spec": json.dumps(entries)}
    steps = {tolerant.as_int(origin.get("target_steps")) for origin in origins}
    if len(steps) == 1 and None not in steps:
        params["steps"] = steps.pop()
    if len(batches) == 1 and None not in batches:
        params["batch_size"] = batches.pop()
    if params["mode"] == "fork" and origins[0].get("forked_from"):
        params["fork_from"] = str(origins[0]["forked_from"])
    return params


def _log_paths(run: _Run, listed: Mapping[str, Any], log_dir: str) -> tuple[str, str]:
    """The ``.out`` and ``.err`` of a run whose files are still there, as the console records them."""
    if run.tasks > 1:
        stem = f"{run.name}-%A_%a"
        present = any(name.startswith(f"{run.name}-{run.jobid}_") for name in listed)
    else:
        stem, present = run.name, run.name in listed
    return (f"{log_dir}/{stem}.out", f"{log_dir}/{stem}.err") if present else ("", "")


def _memory(text: str) -> str:
    """``32000Mn`` → ``32000M``: without the per node or per CPU letter."""
    return text.rstrip("nc")


def _record(run: _Run, params: dict[str, Any], paths: tuple[str, str], zone: timezone) -> JobRecord:
    submitted = _moment(run.head("Submit"), zone)
    step = STEPS.get(run.step_id)
    return JobRecord(
        jobid=run.jobid,
        submitted_at=submitted.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if submitted else "",
        step_id=run.step_id, label=step.label, partition=run.head("Partition"),
        req_cpus=tolerant.as_int(run.head("ReqCPUS")) or 0,
        req_gpus=sacct._gres_count_from_tres(run.head("ReqTRES"), "gres/gpu"),
        req_memory=_memory(run.head("ReqMem")), req_time_limit=run.head("Timelimit"),
        params_json=json.dumps(params, sort_keys=True, separators=(",", ":")),
        log_path=paths[0], err_path=paths[1])


def _stats(run: _Run) -> dict[str, Any]:
    text = "\n".join("|".join(row[field] for field in sacct._SACCT_FIELDS) for row in run.lines)
    stats = sacct.parse_sacct_output(text)
    stats["accounting_source"] = "sacct"
    stats["accounting_collected_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return stats


def _ask(ssh: SSHRunner, command: str, what: str, timeout: int) -> str:
    try:
        rc, out, err = ssh.run(command, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{what} timed out") from exc
    if rc != 0:
        raise RuntimeError(f"{what} failed: {err.strip()}")
    return out


def import_history(ssh: SSHRunner, cfg: FasrcConfig, *,
                   write: Callable[[str], Any] = lambda _text: None) -> dict[str, Any]:
    """Add the missing runs and bring the imported ones up to date; returns what was done."""
    log = fasrc_jobs.JOBLOG
    since = datetime.fromtimestamp(time.time() - HISTORY_DAYS * 86400, UTC).strftime("%Y-%m-%d")
    write(f"reading the accounting since {since}\n")
    runs, others = parse_runs(_ask(ssh, sacct_command(since), "sacct", 180))
    zone = _zone(_ask(ssh, "date +%z", "date", 15))
    write("reading the model folders\n")
    members = parse_members(_ask(ssh, members_command(remote_ensemble_dir(cfg)),
                                 "reading the model folders", 120))
    log_dir = f"{cfg.repo_path}/{cfg.logs_subdir}"
    listed = log_files(ssh, log_dir)
    assigned = assign_members(runs, members, zone)

    known = {str(row.get("jobid")): row for row in log.list_all()}
    added = updated = 0
    for run in sorted((run for run in runs if not run.live), key=lambda run: int(run.jobid)):
        params: dict[str, Any] = {"_source": SOURCE}
        if run.tasks > 1:
            params["array_count"] = run.tasks
        if run.jobid in assigned:
            params |= _training_params(assigned[run.jobid], members)
        else:
            params |= SETTINGS_UNKNOWN
        row = known.get(run.jobid)
        stats = _stats(run)
        if row is None:
            log.record_submission(_record(run, params, _log_paths(run, listed, log_dir), zone))
            log.record_post_mortem(run.jobid, stats)
            added += 1
        elif fasrc_jobs.compact_row(row)["params"].get("_source") == SOURCE:
            if run.jobid in assigned:
                stats["params_json"] = json.dumps(params, sort_keys=True, separators=(",", ":"))
            log.record_post_mortem(run.jobid, stats)
            updated += 1

    jobs = {name: jobid for jobid, names in assigned.items() for name in names}
    fasrc_jobs.save_cluster_members({name: {"jobid": jobs.get(name), "origin": bool(origin)}
                                     for name, origin in members.items()})
    fasrc_jobs.mark_imported()
    return {"ok": True, "added": added, "updated": updated, "other_jobs": others,
            "live": sum(run.live for run in runs),
            "members": len(members), "members_without_a_job": sorted(set(members) - set(jobs))}


def start(ssh: SSHRunner, cfg: FasrcConfig) -> tuple[Job, bool]:
    """Import in a local job: ``(job, whether it is new)``."""
    def run(cap: Any) -> dict[str, Any]:
        result = import_history(ssh, cfg, write=cap.write)
        cap.write(f"{result['added']} run(s) added, {result['updated']} brought up to date, "
                  f"{result['live']} still queued or running and left to Live, "
                  f"{result['other_jobs']} job(s) of other names left out\n")
        cap.write(f"{result['members']} model folder(s) seen\n")
        return result

    return JOB_REGISTRY.spawn_exclusive("FASRC: import job history", run, kind="fasrc-history-import")
