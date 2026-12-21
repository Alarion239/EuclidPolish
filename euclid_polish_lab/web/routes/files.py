"""The addresses of the Files page (the FITS inspector), of single files, of local jobs and of the status."""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from urllib.parse import urlencode

from flask import Flask, Response, abort, jsonify, redirect, request, send_file
from flask.typing import ResponseReturnValue

from euclid_polish.config import Config
from euclid_polish_lab.web import errors, fasrc_fetcher
from euclid_polish_lab.web.errors import flag_arg
from euclid_polish_lab.web.fasrc_gate import requires_fasrc
from euclid_polish_lab.web.helpers import fits_inspect
from euclid_polish_lab.web.helpers.fits_render import fits_file_info, render_fits_to_png_adaptive
from euclid_polish_lab.web.helpers.paths import (
    browse_inspectable,
    inspect_roots,
    inspectable_roots,
    resolve_inspectable_fits,
    root_of,
    safe_relpath,
)
from euclid_polish_lab.web.helpers.psf_inventory import psf_status
from euclid_polish_lab.web.helpers.star_mirror import cached_catalog_status, pulled_catalog_status
from euclid_polish_lab.web.helpers.status import checkpoints_status, tfrecords_status
from euclid_polish_lab.web.jobs import REGISTRY
from euclid_polish_lab.web.route_table import RouteTable
from euclid_polish_lab.web.security import refuse_cross_site_get
from euclid_polish_lab.web.version import process_tracker

ROUTES = RouteTable()

MIN_PREVIEW_SIDE, DEFAULT_PREVIEW_SIDE, MAX_PREVIEW_SIDE = 16, 512, 2048


# ------------------------------------------------------------------ files of two folders

def _file_below(folder: str, relative: str) -> str:
    """The file at ``relative``: 403 when it resolves outside ``folder``, 404 when there is none."""
    root = os.path.realpath(folder)
    path = os.path.realpath(os.path.join(root, relative))
    if not path.startswith(root + os.sep):
        abort(403)
    if not os.path.isfile(path):
        abort(404)
    return path


@ROUTES.get("/vis/<path:relpath>")
def serve_vis(relpath: str) -> Response:
    """A PNG of ``data/vis``."""
    return send_file(_file_below(Config.VIS_DIR, relpath), mimetype="image/png")


@ROUTES.get("/inference-files/<path:relpath>")
def serve_inference_files(relpath: str) -> Response:
    """Any file of ``data/euclid_inference`` as a download. No page links here; people use the address."""
    path = _file_below(Config.EUCLID_INFERENCE_DIR, relpath)
    mimetype = "application/fits" if path.lower().endswith(".fits") else "application/octet-stream"
    return send_file(path, mimetype=mimetype, as_attachment=True, download_name=os.path.basename(path))


# ------------------------------------------------------------------ local jobs

@ROUTES.get("/api/jobs")
def api_jobs() -> Response:
    """The local jobs, the newest first; ``?summary=1`` leaves out their logs."""
    return jsonify(REGISTRY.list(summary=flag_arg("summary")))


@ROUTES.get("/api/jobs/<job_id>")
def api_job(job_id: str) -> Response:
    job = REGISTRY.get(job_id)
    if not job:
        raise errors.Refused(f"unknown job {job_id}", 404)
    return jsonify(job.to_dict())


@ROUTES.post("/api/jobs/<job_id>/cancel")
def api_job_cancel(job_id: str) -> Response:
    """Ask a job to stop; it does at its next progress step."""
    stopping = REGISTRY.cancel(job_id)
    if stopping is None:
        raise errors.Refused(f"unknown job {job_id}", 404)
    if not stopping:
        job = REGISTRY.get(job_id)
        raise errors.Refused(f"job {job_id} is already {job.status if job is not None else 'finished'}", 409)
    return jsonify({"ok": True})


# ------------------------------------------------------------------ version and status

@ROUTES.get("/api/version")
def api_version() -> Response:
    """The commit that the server started from, the current one, and the build of the pages."""
    return jsonify(process_tracker().payload())


@ROUTES.get("/api/status")
def api_status() -> Response:
    """What the local folders hold. It reads local files only, because every page asks for it."""
    return jsonify({
        "catalog": cached_catalog_status(),
        "psfs": psf_status(),
        "tfrecords": tfrecords_status(),
        "checkpoints": checkpoints_status(),
    })


@ROUTES.post("/api/status/refresh-catalog")
@requires_fasrc
def api_status_refresh_catalog() -> Response:
    """Copy ``stars.csv`` from the cluster again."""
    return jsonify({"ok": True, "catalog": pulled_catalog_status()})


# ------------------------------------------------------------------ the FITS inspector

def _requested_fits() -> str:
    """The file of ``?fits=``, which must be below one of the folders that the inspector shows."""
    return resolve_inspectable_fits(request.args.get("fits", ""))


def _inspect[**ArgsT, ResultT](read: Callable[ArgsT, ResultT],
                               *args: ArgsT.args, **kwargs: ArgsT.kwargs) -> ResultT:
    """Call a reader of :mod:`fits_inspect`; the HTTP status of a failure is that of its error."""
    try:
        return read(*args, **kwargs)
    except fits_inspect.InspectError as error:
        raise errors.Refused(str(error), error.code) from error


@ROUTES.get("/api/inspect")
def api_inspect_fits() -> Response:
    """The file and the header cards of every HDU, without pixels."""
    path = _requested_fits()
    summary = _inspect(fits_inspect.file_summary, path, cards=True)
    return jsonify({
        "file": fits_file_info(path),
        "hdus": summary["hdus"],
        "band_groups": summary["band_groups"],
        "scan_truncated": summary["scan_truncated"],
        "stamp": summary["stamp"],
        "rel": safe_relpath(path),
        "root": root_of(path),
        "allowed_roots": inspectable_roots(),
        "roots": inspect_roots(),
    })


@ROUTES.get("/api/inspect/browse")
def api_inspect_browse() -> Response:
    """The folders, what is in one of them, or the files that match a search."""
    return jsonify(browse_inspectable(request.args.get("dir", "").strip(), request.args.get("q", "")))


@ROUTES.get("/api/inspect/image/stats")
def api_inspect_image_stats() -> Response:
    """Statistics and the histogram of one plane, or the values of an HDU with one axis."""
    path = _requested_fits()
    hdu = errors.int_arg("hdu", 0, lo=0)
    plane = errors.int_arg("plane", 0, lo=0)
    hdus = _inspect(fits_inspect.file_summary, path)["hdus"]
    if any(row["index"] == hdu and row.get("type") == "vector" for row in hdus):
        return jsonify(_inspect(fits_inspect.vector_series, path, hdu))
    return jsonify(_inspect(fits_inspect.plane_stats, path, hdu, plane))


@ROUTES.get("/api/inspect/table")
def api_inspect_table() -> Response:
    """One page of the rows of a table, sorted by a column if one is named."""
    return jsonify(_inspect(
        fits_inspect.table_page,
        _requested_fits(),
        errors.int_arg("hdu", 1, lo=0),
        offset=errors.int_arg("offset", 0, lo=0),
        limit=errors.int_arg("limit", 200, lo=1, hi=fits_inspect.TABLE_PAGE_MAX),
        sort=request.args.get("sort", "").strip() or None,
        desc=flag_arg("desc"),
    ))


@ROUTES.get("/api/inspect/table/stats")
def api_inspect_table_stats() -> Response:
    """Statistics of every column of a table."""
    return jsonify(_inspect(fits_inspect.table_stats, _requested_fits(), errors.int_arg("hdu", 1, lo=0)))


@ROUTES.get("/api/inspect/provenance")
def api_inspect_provenance() -> Response:
    """The provenance stamp of the file, its sidecars and related records."""
    return jsonify(fits_inspect.provenance(_requested_fits()))


@ROUTES.get("/inspect/download")
def inspect_fits_download() -> Response:
    path = _requested_fits()
    return send_file(path, mimetype="application/fits", as_attachment=True,
                     download_name=os.path.basename(path))


def _preview_side() -> int:
    try:
        side = int(request.args.get("size", DEFAULT_PREVIEW_SIDE))
    except ValueError:
        return DEFAULT_PREVIEW_SIDE
    if not MIN_PREVIEW_SIDE <= side <= MAX_PREVIEW_SIDE:
        raise errors.Refused(f"size must be within {MIN_PREVIEW_SIDE}…{MAX_PREVIEW_SIDE}")
    return side


@ROUTES.get("/inspect/preview.png")
def inspect_fits_preview() -> Response:
    """A small image of one plane, by default the first plane of the first HDU with an image.

    The stretch comes from the data, because the file may hold anything: a cutout in electrons, a PSF, a
    difference. Nothing is cached, because files are written again while a person looks at them.
    """
    path = _requested_fits()
    side = _preview_side()
    hdu = errors.int_arg("hdu", 0, lo=0) if request.args.get("hdu", "") != "" else None
    png = render_fits_to_png_adaptive(path, size=side, hdu=hdu, plane=errors.int_arg("plane", 0, lo=0))
    response = send_file(io.BytesIO(png), mimetype="image/png", max_age=0)
    response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


# ------------------------------------------------------------------ single files of the cluster

def _not_fetched(result: fasrc_fetcher.FetchResult) -> ResponseReturnValue:
    """JSON also for the two links below, whose other errors are pages."""
    return jsonify({"ok": False, "error": result.error}), 502


def _linked_remote_path() -> str:
    """``?remote_path=`` of a link. A link copies a file, so one on a page of another site is refused."""
    refuse_cross_site_get()
    remote = request.args.get("remote_path", "").strip()
    if not remote:
        abort(400)
    return remote


@ROUTES.post("/api/fasrc/file/fetch")
@requires_fasrc
def api_fasrc_file_fetch() -> ResponseReturnValue:
    """Copy one file of the cluster here and say where the pages show and download it."""
    remote = (request.form.get("remote_path") or "").strip()
    if not remote:
        raise errors.Refused("pass remote_path=<absolute path on FASRC>")
    result = fasrc_fetcher.fetch_one_file(remote)
    if not result.ok or result.local_path is None:
        return _not_fetched(result)
    relative = safe_relpath(result.local_path)
    return jsonify({
        "ok": True,
        "path": relative,
        "inspect_url": "/files?" + urlencode({"fits": relative}),
        "download_url": "/fasrc/file/download?" + urlencode({"remote_path": remote}),
    })


@ROUTES.get("/fasrc/file/inspect")
@requires_fasrc
def fasrc_file_inspect() -> ResponseReturnValue:
    """Copy one file of the cluster here and open it on the Files page."""
    result = fasrc_fetcher.fetch_one_file(_linked_remote_path())
    if not result.ok or result.local_path is None:
        return _not_fetched(result)
    return redirect("/files?" + urlencode({"fits": safe_relpath(result.local_path)}))


@ROUTES.get("/fasrc/file/download")
@requires_fasrc
def fasrc_file_download() -> ResponseReturnValue:
    """Copy one file of the cluster here and send it."""
    remote = _linked_remote_path()
    result = fasrc_fetcher.fetch_one_file(remote)
    if not result.ok or result.local_path is None:
        return _not_fetched(result)
    return send_file(result.local_path, as_attachment=True, download_name=os.path.basename(remote))


def register(app: Flask) -> None:
    errors.json_errors_for(app, "/api/inspect", "/inspect/")
    ROUTES.register(app)
