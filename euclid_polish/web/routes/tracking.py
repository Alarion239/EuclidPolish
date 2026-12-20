"""Addresses of the Notebook workspace (:mod:`euclid_polish.web.notebook`)."""

from __future__ import annotations

from flask import jsonify, request

from euclid_polish.tracking import TrackingError, default_store, dirty_warning, timetravel
from euclid_polish.web import notebook
from euclid_polish.web.errors import Refused, int_arg, refusing
from euclid_polish.web.fasrc_gate import requires_fasrc
from euclid_polish.web.job_config import parse_flag
from euclid_polish.web.route_table import RouteTable

ROUTES = RouteTable()

_JOBS_DEFAULT_LIMIT = 50
_JOBS_MAX_LIMIT = 500


def _text(name: str) -> str:
    return (request.form.get(name) or "").strip()


@ROUTES.get("/api/tracking/state")
def api_tracking_state():
    return jsonify(notebook.state())


@ROUTES.get("/api/tracking/jobs")
def api_tracking_jobs():
    """One page of a campaign's cluster jobs, newest first, without the embedded payload blobs.

    ``campaign`` is ``current`` (the default), the folder of an archived campaign, or ``unassigned``;
    ``q`` filters on id, label, step and time; ``offset``/``limit`` (≤ 500) page. ``ids=1`` answers every
    job id of the campaign instead (for the campaign filter of Runs › History).
    """
    campaign = (request.args.get("campaign") or "current").strip()
    with refusing(TrackingError, status=404):
        if request.args.get("ids") in ("1", "true", "yes"):
            jobids = notebook.job_ids(campaign)
            return jsonify({"ok": True, "campaign": campaign, "total": len(jobids), "jobids": jobids})
        offset = int_arg("offset", 0, lo=0, hi=10**9, clamp=True)
        limit = int_arg("limit", _JOBS_DEFAULT_LIMIT, lo=1, hi=_JOBS_MAX_LIMIT, clamp=True)
        total, page = notebook.jobs_page(campaign, request.args.get("q") or "", offset, limit)
    return jsonify({"ok": True, "campaign": campaign, "total": total,
                    "offset": offset, "limit": limit, "jobs": page})


@ROUTES.get("/api/tracking/campaign/<name>")
def api_tracking_campaign(name: str):
    """An archived campaign or the active one (``current``): metadata, backups, log and number of jobs."""
    with refusing(TrackingError, status=404):
        return jsonify({"ok": True, **notebook.campaign(name)})


@ROUTES.post("/api/tracking/new")
def api_tracking_new():
    title = _text("title")
    if not title:
        raise Refused("title is required")
    with refusing(TrackingError):
        meta = default_store().create_campaign(title, _text("description"))
    return jsonify({"ok": True, "metadata": meta})


@ROUTES.post("/api/tracking/save")
def api_tracking_save():
    with refusing(TrackingError):
        saved = default_store().save_campaign()
    return jsonify({"ok": True, "archive_path": saved["archive_path"], "metadata": saved["metadata"],
                    "sync": notebook.push(),
                    "warning": dirty_warning(saved["metadata"].get("saved_commit"))})


@ROUTES.post("/api/tracking/log")
def api_tracking_log():
    with refusing(TrackingError):
        log = notebook.write_log(request.form.get("text", ""), replace=request.form.get("mode") == "replace")
    return jsonify({"ok": True, "log_md": log})


@ROUTES.post("/api/tracking/backup")
def api_tracking_backup():
    """Back up a model (``ckpt_dir``), a FITS file or an image (``path``) with a ``comment``."""
    kind, comment, name = _text("kind"), _text("comment"), _text("name") or None
    with refusing(TrackingError):
        record = (notebook.back_up_model(_text("ckpt_dir"), comment, name) if kind == "model"
                  else notebook.back_up_file(kind, request.form.get("path", ""), comment, name))
    return jsonify({"ok": True, "record": record, "warning": dirty_warning(record.get("commit")),
                    "sync": notebook.push()})


@ROUTES.post("/api/tracking/sync")
@requires_fasrc
def api_tracking_sync():
    result = notebook.push()
    return jsonify(result), (200 if result.get("ok") else 400)


@ROUTES.post("/api/tracking/timetravel/restore")
def api_timetravel_restore():
    """Restore the code of a model backup, of a FITS or image backup, or of a campaign in a sandbox."""
    origin = notebook.Origin(campaign=_text("campaign") or "current", model=_text("model"),
                             backup=_text("backup"), kind=_text("kind"))
    on_cluster = parse_flag(_text("remote")) is True
    with refusing(TrackingError, timetravel.TimeTravelError):
        restored = notebook.restore(origin, on_cluster=on_cluster)
    return jsonify({**restored, "warning": dirty_warning(restored["commit"])})


@ROUTES.post("/api/tracking/timetravel/open")
def api_timetravel_open():
    with refusing(timetravel.TimeTravelError):
        return jsonify(timetravel.spawn_server(notebook.known_sandbox(_text("short"))))


@ROUTES.post("/api/tracking/timetravel/stop")
def api_timetravel_stop():
    with refusing(timetravel.TimeTravelError):
        return jsonify(timetravel.stop_server(notebook.known_sandbox(_text("short"))))


@ROUTES.post("/api/tracking/timetravel/remove")
def api_timetravel_remove():
    with refusing(timetravel.TimeTravelError):
        return jsonify(timetravel.remove_sandbox(notebook.known_sandbox(_text("short"))))


def register(app) -> None:
    ROUTES.register(app)
