"""Knee attribution and its pixel types (``/api/knee-attribution``).

Lists and serves the runs, their field images and the pixel-type reports, and starts
each of them as a local job. Nothing starts on a GET.
"""

from __future__ import annotations

from flask import Flask, Response, jsonify, request, send_file

from euclid_polish_lab.web import errors
from euclid_polish_lab.web.errors import flag_arg
from euclid_polish_lab.web.helpers import knee_attribution_runs as runs
from euclid_polish_lab.web.helpers.knee_pixel_types import jobs, reports
from euclid_polish_lab.web.jobs import REGISTRY
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()


def _not_found(error: KeyError) -> errors.Refused:
    return errors.Refused(str(error.args[0]), 404)


@ROUTES.get("/api/knee-attribution")
def api_knee_attribution_list() -> Response:
    return jsonify({"runs": runs.list_runs()})


@ROUTES.get("/api/knee-attribution/models")
def api_knee_attribution_models() -> Response:
    return jsonify({"models": runs.candidate_models()})


@ROUTES.get("/api/knee-attribution/<run_id>")
def api_knee_attribution_get(run_id: str) -> Response:
    """The aggregates of a run; ``fields=1`` answers with every sample too (tens of MB)."""
    try:
        return jsonify(runs.get_run(run_id) if flag_arg("fields") else runs.run_view(run_id))
    except KeyError as error:
        raise _not_found(error) from error


@ROUTES.get("/api/knee-attribution/<run_id>/samples")
def api_knee_attribution_samples(run_id: str) -> Response:
    model, ref = request.args.get("model", ""), request.args.get("field", "")
    try:
        return jsonify(runs.field_samples(run_id, model, ref))
    except KeyError as error:
        raise _not_found(error) from error


@ROUTES.get("/api/knee-attribution/<run_id>/field/<model_slug>/<ref_slug>.png")
def api_knee_attribution_field(run_id: str, model_slug: str, ref_slug: str) -> Response:
    try:
        with errors.refusing(ValueError):
            png = runs.field_png(run_id, model_slug, ref_slug, band=request.args.get("band", "VIS"),
                                 layer=request.args.get("layer", "sr"))
    except KeyError as error:
        raise _not_found(error) from error
    return Response(png, mimetype="image/png", headers={"Cache-Control": "private, max-age=3600"})


@ROUTES.post("/api/knee-attribution")
def api_knee_attribution_start() -> Response:
    with errors.refusing(ValueError):
        params = runs.parse_request(request.form)
    run_id = runs.new_run_id()
    n_fields = len(runs.synthetic_indices(params["synthetic"])) + len(params["tiles"])
    job_id = REGISTRY.spawn(
        f"knee attribution · {len(params['models'])} model(s) × {n_fields} field(s)",
        lambda cap: runs.job_knee_attribution(cap, run_id=run_id, **params), kind="knee-attribution")
    return jsonify({"ok": True, "job_id": job_id, "run_id": run_id})


@ROUTES.get("/api/knee-attribution/pixel-types")
def api_knee_pixel_types_list() -> Response:
    return jsonify(reports.list_reports())


@ROUTES.get("/api/knee-attribution/pixel-types/file/<path:rel>")
def api_knee_pixel_types_file(rel: str) -> Response:
    """A file of a report. The console adds ``?v=<time of the analysis>``, so that a new
    analysis is a new address."""
    folder, _, name = rel.rpartition("/")
    try:
        path = reports.report_file(folder, name)
    except KeyError as error:
        raise _not_found(error) from error
    return send_file(path, mimetype="image/png" if name.endswith(".png") else "application/json",
                     conditional=True, max_age=3600)


@ROUTES.post("/api/knee-attribution/pixel-types/analyse")
def api_knee_pixel_types_analyse() -> Response:
    with errors.refusing(ValueError):
        params = jobs.parse_analyze_request(request.form)
    job_id = REGISTRY.spawn(
        f"knee pixel types · {len(params['models'])} model(s) of run {params['run_id']}",
        lambda cap: jobs.job_analyze(cap, **params), kind="knee-pixel-types")
    return jsonify({"ok": True, "job_id": job_id, "run_id": params["run_id"]})


@ROUTES.post("/api/knee-attribution/pixel-types/compare")
def api_knee_pixel_types_compare() -> Response:
    with errors.refusing(ValueError):
        params = jobs.parse_compare_request(request.form)
    a, b = (reports.model_name(params[key][1]) for key in ("a", "b"))
    job_id = REGISTRY.spawn(f"knee pixel types · compare {a} vs {b}",
                            lambda cap: jobs.job_compare(cap, **params), kind="knee-pixel-types")
    return jsonify({"ok": True, "job_id": job_id})


def register(app: Flask) -> None:
    errors.json_errors_for(app, "/api/knee-attribution")
    ROUTES.register(app)
