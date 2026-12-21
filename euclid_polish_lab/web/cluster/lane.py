"""The one lane of cluster jobs: a submission goes out when the lane is free, else it waits here.

When the running job succeeds the next one is sent; when it fails the queue stops
(:mod:`euclid_polish_lab.web.fasrc_queue`).
"""

from __future__ import annotations

import subprocess
import threading
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from euclid_polish.io.tolerant import as_flag
from euclid_polish_lab.web import fasrc_config, fasrc_jobs, fasrc_queue, job_config
from euclid_polish_lab.web.cluster import submission
from euclid_polish_lab.web.cluster.reconcile import refresh_from_squeue
from euclid_polish_lab.web.cluster.squeue import SqueueError
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.fasrc_gate import confirmed
from euclid_polish_lab.web.remote import STATE, SSHError, SSHWriter
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS
from euclid_polish_lab.web.steps.resources import StepResources

#: Held from the look at the running jobs until the next one is recorded. Two submissions at the same time
#: would otherwise both find the lane free and give their new models the same names.
_SENDING = threading.Lock()


def complete_form(step: FASRCPipelineStep, form: Mapping[str, str]) -> dict[str, Any]:
    """The form as it is submitted: confirmed, with the step's fixed fields, defaults and settings filled in.

    A form that cannot be submitted is refused here, before anything reaches the cluster.
    """
    if not confirmed(form.get("confirm")):
        raise Refused("missing explicit confirmation token. Refresh the page "
                      "and click Submit again — the flow shows a dialog with "
                      "the full payload before any FASRC submit.")
    if (step.step_id == "archive_field_sample" and as_flag(form.get("force_redownload"))
            and not confirmed(form.get("confirm_force_redownload"))):
        raise Refused("forcing a multipoint archive re-download requires its "
                      "separate confirmation dialog")
    # The second confirmation says that a dialog was shown. It is not a setting of the job.
    fields = _with_fixed_fields(step, {
        key: value for key, value in form.items() if key != "confirm_force_redownload"})
    try:
        step.fit_resources(StepResources.from_form_strict(fields))
        fields = step.fill_task_params(fields)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    return job_config.with_fasrc_params(step.step_id, fields)


def _with_fixed_fields(step: FASRCPipelineStep, form: Mapping[str, Any]) -> dict[str, Any]:
    """The form with the partition of the step, and its processor counts where the step fixes them."""
    fixed = {"partition": step.partition_for(form.get("partition"))}
    if step.fixed_cpus is not None:
        fixed["n_cpus"] = str(step.fixed_cpus)
    if step.fixed_gpus is not None:
        fixed["n_gpus"] = str(step.fixed_gpus)
    return {**form, **fixed}


def submit_or_queue(ssh: SSHWriter, step: FASRCPipelineStep, form: dict[str, Any], *,
                    start_ticker: bool) -> dict[str, Any]:
    """Send the job now if the lane is free, else put it in the queue. Returns the answer for the page.

    A queued job is built only when its turn comes, and a failure there stops the queue, so the script is
    built once here as a check.
    """
    spec = {"kind": "step", "step": step.step_id, "form": form}
    queue = fasrc_queue.QUEUE
    try:
        label = _render(spec).label
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    with _SENDING:
        if not queue.active_is_running(fasrc_jobs.DB):
            return _send_now(ssh, spec)
        queue.enqueue(spec, label)
    wake(start_ticker=start_ticker)
    return {"ok": True, "queued": True, "label": label, "queue": queue.public()}


def _send_now(ssh: SSHWriter, spec: dict[str, Any]) -> dict[str, Any]:
    """Send a job into the free lane. A submission after a failure also lets the queue go on."""
    queue = fasrc_queue.QUEUE
    if queue.halted:
        queue.resume()
    try:
        jobid, answer = _submit(ssh, spec)
    except subprocess.TimeoutExpired as exc:
        raise Refused("FASRC connection timed out while submitting — the login node "
                      "may be briefly slow. Try again in a moment (reconnect if it "
                      "persists).", 503) from exc
    except SSHError as exc:
        raise Refused(f"FASRC SSH error: {exc}", 503) from exc
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if jobid is None:
        raise Refused(answer["error"], 500)
    queue.on_direct_submit(jobid)
    return {**answer, "queue": queue.public()}


def queue_step() -> None:
    """One pass over the queue: settle the recorded jobs, then send the next one or stop.

    The cluster is not asked while the queue is stopped or the session is down, nor once the queue is empty
    and its last job has been settled.
    """
    queue = fasrc_queue.QUEUE
    if queue.halted or (not queue.items and queue.active_jobid is None):
        return
    ssh = STATE.ssh
    if ssh is None or not ssh.is_connected():
        return
    try:
        refresh_from_squeue(ssh)
    except (SqueueError, subprocess.TimeoutExpired, SSHError):
        return
    try:
        with _SENDING:
            queue.tick(fasrc_jobs.DB, fasrc_jobs.JOBLOG, ssh, partial(_submit, ssh))
    except Exception:  # noqa: BLE001 - the thread of the queue goes on
        traceback.print_exc()


def wake(*, start_ticker: bool) -> None:
    """Pass over the queue now; ``start_ticker`` also starts the thread that does so every few seconds."""
    if start_ticker:
        fasrc_queue.TICKER.start(queue_step)
    fasrc_queue.TICKER.poke()


@dataclass(frozen=True)
class _Rendered:
    """A submission ready to be sent."""

    step: FASRCPipelineStep
    label: str
    cfg: FasrcConfig
    built: dict[str, Any]
    #: What the job was given: the form with its prepared values (member names in the order of the array's
    #: tasks, population files by digest) and the allocation.
    params: dict[str, Any]


def _render(spec: dict[str, Any]) -> _Rendered:
    """Build the script of a submission, without touching the cluster; ``ValueError`` if it cannot be built.

    The active population files are looked up here, so a queued job uses those active when it is sent.

    A queue file can still hold a ``synthetic`` submission, written before every job was a step. It is the
    generation step, with blank fields of the allocation taken from the defaults.
    """
    old_format = spec["kind"] == "synthetic"
    step = STEPS.get("synthetic_generate" if old_format else spec["step"])
    form = _with_fixed_fields(step, spec["form"])
    resources = step.fit_resources(StepResources.from_form(form, step.defaults) if old_format
                                   else StepResources.from_form_strict(form))
    label = (form.get("label") or "").strip() or step.label
    cfg = fasrc_config.load()
    built = step.build_sbatch_body(params=form, resources=resources, cfg=cfg, label=label)
    return _Rendered(step, label, cfg, built,
                     {**built["params"], **resources.to_dict(), "step_id": step.step_id})


def _submit(ssh: SSHWriter, spec: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    job = _render(spec)
    return submission.submit_sbatch_script(
        ssh, cfg=job.cfg, built=job.built, label=job.label, params=job.params, step_id=job.step.step_id)
