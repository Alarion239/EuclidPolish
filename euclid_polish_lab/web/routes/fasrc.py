"""Addresses of the cluster: the connection, submitting jobs, following them, and their logs."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from flask import Flask, abort, current_app, jsonify, request

from euclid_polish.io.tolerant import comma_list
from euclid_polish_lab.web import errors, fasrc_config, fasrc_jobs, fasrc_mirror, fasrc_queue
from euclid_polish_lab.web.cluster import (
    accounting,
    checkout,
    env_update,
    error_tails,
    history,
    history_import,
    lane,
    live,
    logs,
    outputs,
    remote_files,
    runs,
    training_curve,
)
from euclid_polish_lab.web.cluster.reconcile import cancel_job, refresh_from_squeue, sync_pending_on_connect
from euclid_polish_lab.web.cluster.squeue import SqueueError
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_gate import (
    FASRC_OFFLINE_PAYLOAD,
    confirmed,
    connected_session,
    fasrc_connected,
    requires_fasrc,
)
from euclid_polish_lab.web.jobs import Job
from euclid_polish_lab.web.remote import STATE, SSHError, connect_from_config
from euclid_polish_lab.web.route_table import RouteTable
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS

#: Where the application keeps one pass over the queue; ``app.main`` starts the thread that repeats it.
QUEUE_STEP_KEY = "euclid_polish.fasrc_queue_step"

ROUTES = RouteTable()


def register(app: Flask) -> None:
    ROUTES.register(app)
    app.extensions[QUEUE_STEP_KEY] = lane.queue_step


def _started(job: Job, is_new: bool) -> dict[str, Any]:
    answer: dict[str, Any] = {"ok": True, "job_id": job.job_id}
    return answer if is_new else {**answer, "already_running": True}


def _number(name: str, default: int, *, lo: int, hi: int) -> int:
    """A whole number of the address, within its limits. Text that is not a number counts as absent."""
    try:
        value = int(request.args.get(name, default))
    except ValueError:
        value = default
    return max(lo, min(value, hi))


def _word_set(name: str) -> set[str]:
    return set(comma_list(request.args.get(name)))


# ---- settings and connection -------------------------------------------------


@ROUTES.route("/api/fasrc/config", methods=("GET", "POST"))
def api_fasrc_config():
    cfg = fasrc_config.update(request.form.to_dict()) if request.method == "POST" else fasrc_config.load()
    return jsonify(cfg.to_dict())


@ROUTES.get("/api/fasrc/status")
def api_fasrc_status():
    """Whether the session is open, and why not."""
    return jsonify(STATE.public_status())


@ROUTES.post("/api/fasrc/connect")
def api_fasrc_connect():
    """Open the session and settle the jobs that ended without it."""
    try:
        session = connect_from_config()
    except SSHError as exc:
        return jsonify({"ok": False, "error": str(exc), "status": STATE.public_status()}), 400
    # The session is open whatever the job records do.
    with contextlib.suppress(Exception):
        sync_pending_on_connect(session)
    return jsonify({"ok": True, "status": STATE.public_status()})


@ROUTES.post("/api/fasrc/disconnect")
def api_fasrc_disconnect():
    STATE.disconnect()
    return jsonify({"ok": True, "status": STATE.public_status()})


# ---- the repository and the files on the cluster -------------------------------


@ROUTES.get("/api/fasrc/git-status")
@requires_fasrc
def api_fasrc_git_status():
    return jsonify(checkout.git_status(connected_session(), fasrc_config.load()))


@ROUTES.post("/api/fasrc/git-pull")
@requires_fasrc
def api_fasrc_git_pull():
    """``git pull`` there; the page offers to update the environment when ``environment.yml`` changed."""
    return jsonify(checkout.git_pull(connected_session(), fasrc_config.load()))


@ROUTES.post("/api/fasrc/bootstrap-data")
@requires_fasrc
def api_fasrc_bootstrap_data():
    return jsonify(checkout.link_durable_data(connected_session(), fasrc_config.load()))


@ROUTES.post("/api/fasrc/env-update")
@requires_fasrc
def api_fasrc_env_update():
    """Update the conda environment in a local job."""
    return jsonify({"ok": True, "job_id": env_update.start(connected_session(), fasrc_config.load())})


@ROUTES.get("/api/fasrc/data-listing")
@requires_fasrc
def api_fasrc_data_listing():
    return jsonify(remote_files.storage(connected_session(), fasrc_config.load()))


@ROUTES.get("/api/fasrc/files")
@requires_fasrc
def api_fasrc_files():
    """The entries of ``dir``, or the directories to start from."""
    path = request.args.get("dir", "").strip().rstrip("/")
    return jsonify(remote_files.directory(connected_session(), path) if path else remote_files.roots())


# ---- submitting ----------------------------------------------------------------


@ROUTES.get("/api/fasrc/steps/status")
def api_fasrc_steps_status():
    return jsonify(outputs.steps_status())


@ROUTES.post("/api/fasrc/steps/<step_id>/submit")
@requires_fasrc
def api_fasrc_step_submit(step_id: str):
    """Submit a step, or queue it while another job runs. A refused form never reaches the cluster."""
    ssh = connected_session()
    if step_id not in STEPS.by_id:
        raise Refused(f"unknown step: {step_id}", 404)
    # The ticked models of a continued training come as one field each.
    form = {name: ",".join(values) if name == "members" else values[0]
            for name, values in request.form.lists()}
    step = STEPS.get(step_id)
    return jsonify(lane.submit_or_queue(
        ssh, step, lane.complete_form(step, form), start_ticker=not current_app.testing))


@ROUTES.route("/api/fasrc/steps/<step_id>/history", methods=("GET", "POST"))
def api_fasrc_step_history(step_id: str):
    """The earlier runs of a step, and the newest one with the settings sent along."""
    sent = request.form if request.method == "POST" else request.args
    return jsonify(history.of_step(step_id, sent.to_dict()))


@ROUTES.get("/api/fasrc/queue")
@requires_fasrc
def api_fasrc_queue():
    """The user's jobs in ``squeue``; the recorded ones are settled on the way."""
    try:
        return jsonify({"ok": True, "rows": refresh_from_squeue(connected_session())})
    except SqueueError as exc:
        raise Refused(str(exc), 500) from exc


@ROUTES.get("/api/fasrc/queue/state")
def api_fasrc_queue_state():
    """The local queue of submissions, which needs no session."""
    return jsonify({"ok": True, "queue": fasrc_queue.QUEUE.public()})


@ROUTES.post("/api/fasrc/queue/clear")
def api_fasrc_queue_clear():
    return jsonify({"ok": True, "queue": fasrc_queue.QUEUE.clear()})


@ROUTES.post("/api/fasrc/queue/remove")
def api_fasrc_queue_remove():
    return jsonify({"ok": True, "queue": fasrc_queue.QUEUE.remove(request.form.get("id", "").strip())})


@ROUTES.post("/api/fasrc/queue/resume")
def api_fasrc_queue_resume():
    """Go on after a failed job stopped the queue."""
    queue = fasrc_queue.QUEUE.resume_after_halt(fasrc_jobs.DB, fasrc_jobs.JOBLOG)
    lane.wake(start_ticker=not current_app.testing)
    return jsonify({"ok": True, "queue": queue})


# ---- following jobs --------------------------------------------------------------


@ROUTES.post("/api/fasrc/cancel")
@requires_fasrc
def api_fasrc_cancel():
    """Cancel a job (``jobid=123``) or one task of an array (``123_4``)."""
    cancel_job(connected_session(), request.form.get("jobid", "").strip())
    return jsonify({"ok": True})


@ROUTES.get("/api/fasrc/current-submission")
@requires_fasrc
def api_fasrc_current_submission():
    """The newest waiting or running job with its status, and every such job in ``live``."""
    return jsonify(live.current_submission(connected_session()))


@ROUTES.get("/api/fasrc/jobs/<jobid>/status")
def api_fasrc_job_status(jobid: str):
    """What a job has reported; ``has_events`` is false while it waits or the session is closed."""
    return jsonify(live.job_status(STATE.ssh, jobid))


@ROUTES.get("/api/fasrc/history")
def api_fasrc_history():
    """The runs of every step, newest first. ``step`` and ``state`` are lists divided by commas, and ``state``
    can be ``unresolved``; ``q`` is searched in the job id, the label and the step."""
    return jsonify(history.runs(
        steps=_word_set("step"), states={state.upper() for state in _word_set("state")},
        search=request.args.get("q", "").strip(),
        offset=errors.int_arg("offset", 0, lo=0, hi=10**9, clamp=True),
        limit=errors.int_arg("limit", 500, lo=1, hi=2000, clamp=True)))


@ROUTES.post("/api/fasrc/history/import")
@requires_fasrc
def api_fasrc_history_import():
    """Add the runs of the cluster's accounting that the job log lacks, in a local job. It only reads there.
    The request has to say ``confirm=1``."""
    if not confirmed(request.form.get("confirm")):
        raise Refused("importing adds the cluster's runs to the job log; confirm with confirm=1",
                      code="confirm_required")
    return jsonify(_started(*history_import.start(connected_session(), fasrc_config.load())))


@ROUTES.post("/api/fasrc/refresh-accounting")
@requires_fasrc
def api_fasrc_refresh_accounting():
    """Ask again what finished jobs used, in a local job. ``scope`` is ``unresolved`` (default) or ``all``."""
    scope = (request.form.get("scope") or "unresolved").strip()
    if scope not in accounting.REFRESH_SCOPES:
        abort(400, f"scope must be one of {list(accounting.REFRESH_SCOPES)}")
    return jsonify(_started(*accounting.start_refresh(connected_session(), scope)))


# ---- runs and their logs -----------------------------------------------------------


@ROUTES.get("/api/fasrc/runs")
@requires_fasrc
def api_fasrc_runs():
    """The runs that left a log, newest first, a page at a time."""
    return jsonify(runs.page(
        connected_session(), fasrc_config.load(),
        number=_number("page", 0, lo=0, hi=10**9), size=_number("page_size", 100, lo=10, hi=500)))


@ROUTES.get("/api/fasrc/runs/training-curve.json")
@requires_fasrc
def api_fasrc_runs_training_curve():
    """The evaluations of a training between ``started_at`` and ``ended_at`` (now while it runs)."""
    try:
        started_at, ended_at = (float(request.args.get(name, "0")) for name in ("started_at", "ended_at"))
    except ValueError:
        started_at = ended_at = 0.0
    if started_at <= 0:
        raise Refused("bad/missing started_at")
    return jsonify(training_curve.curve(
        connected_session(), fasrc_config.load(),
        started_at=started_at, ended_at=ended_at if ended_at > 0 else time.time() + 1.0))


@ROUTES.get("/api/fasrc/runs/log")
def api_fasrc_runs_log():
    """Lines of one log: those that hold ``grep``, a ``page`` counted from the end, or the last ``lines``.

    Without the cluster, the kept end of a failed run's error log is served (``saved: true``); any other log
    answers as offline."""
    if not fasrc_connected():
        kept = error_tails.load(request.args.get("path", "").strip())
        if kept is None:
            return jsonify(FASRC_OFFLINE_PAYLOAD), 503
        search = request.args["grep"].strip() if "grep" in request.args else None
        return jsonify(error_tails.answer(kept, search=search, paged="page" in request.args))
    ssh = connected_session()
    path = logs.checked_path(fasrc_config.load(), request.args.get("path", "").strip())
    if "grep" in request.args:
        return jsonify(logs.search(ssh, path, request.args["grep"].strip()))
    lines = _number("lines", 1000, lo=50, hi=10_000)
    if "page" in request.args:
        return jsonify(logs.page(ssh, path, number=_number("page", 0, lo=0, hi=10**9),
                                 size=_number("page_size", lines, lo=50, hi=10_000)))
    return jsonify(logs.tail(ssh, path, lines))


# ---- copying the models here ---------------------------------------------------------


@ROUTES.get("/api/fasrc/mirror/status")
def api_fasrc_mirror_status():
    return jsonify(fasrc_mirror.status())


@ROUTES.post("/api/fasrc/mirror/trigger")
@requires_fasrc
def api_fasrc_mirror_trigger():
    """Copy the models here in a local job. Local files the cluster does not have are deleted, so the request
    has to say ``confirm=1``."""
    if not confirmed(request.form.get("confirm")):
        raise Refused("pulling checkpoints deletes local files the FASRC copy no longer has; "
                      "confirm with confirm=1", code="confirm_required")
    return jsonify(_started(*fasrc_mirror.start_pull()))
