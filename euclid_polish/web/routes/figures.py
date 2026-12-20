"""Figures workspace endpoints (W-Figures): NEXUS × Euclid comparison plates.

* ``GET /api/figures/nexus-plates``                  — every plate run (PNGs + provenance).
* ``POST /api/figures/nexus-plates``                 — render plates (local job
  ``figure-nexus-plates``): ``tiles`` (comma list), ``band``, ``model``, ``tag``.
* ``GET /api/figures/nexus-plates/<tag>/<name>``     — one plate PNG (``?thumb=<px>``: JPEG preview).
* ``POST /api/figures/nexus-plates/<tag>/delete``    — delete one run.
* ``GET /api/figures/real-sr``                        — the newest cached
  production SRs of real tiles (Home's thumbnail strip).
* ``GET /api/figures/real-sr/<source>/<identifier>.jpg`` — a colour JPEG
  preview of one cached production SR (``?size=<px>``).

Local only (the plates read the cached NEXUS tiles and model outputs); JSON
``{ok:false, error}`` errors under ``/api/figures/``.
"""

from __future__ import annotations

import threading
from io import BytesIO
from typing import Any

from flask import Flask, Response, jsonify, request, send_file

from euclid_polish.web import errors
from euclid_polish.web.errors import Refused, refusing
from euclid_polish.web.helpers import nexus_plates, real_sr_previews
from euclid_polish.web.helpers.figure_download import requested_flag
from euclid_polish.web.jobs import REGISTRY
from euclid_polish.web.route_table import RouteTable

ROUTES = RouteTable()
#: One plate render at a time (runs may share a tag directory).
_RENDER_LOCK = threading.Lock()


def register(app: Flask) -> None:
    errors.json_errors_for(app, "/api/figures/")
    app.register_error_handler(nexus_plates.PlateError, _plate_error)
    ROUTES.register(app)


def _plate_error(exc: nexus_plates.PlateError):
    return jsonify({"ok": False, "error": str(exc), **exc.extra}), exc.code


def _integer(text: str, reason: str) -> int:
    try:
        return int(text)
    except ValueError as exc:
        raise Refused(reason) from exc


@ROUTES.get("/api/figures/nexus-plates")
def api_figures_nexus_plates():
    return _uncached(nexus_plates.list_runs())


def _uncached(payload: dict[str, Any]) -> Response:
    """A listing that the browser must ask for again every time."""
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-cache"
    return response


@ROUTES.post("/api/figures/nexus-plates")
def api_figures_nexus_plates_render():
    form = request.get_json(silent=True) if request.is_json else request.form.to_dict(flat=True)
    if not isinstance(form, dict):
        raise Refused("request body must be an object")
    band = nexus_plates.check_band(form.get("band") or nexus_plates.DEFAULT_BAND)
    spec, resolved, _meta = nexus_plates.resolve_request(
        form.get("tiles") or "", form.get("model") or "production")
    tag = (nexus_plates.check_tag(form["tag"]) if str(form.get("tag") or "").strip()
           else nexus_plates.default_tag(spec))
    tiles = [tile.id for tile in resolved]

    def render(cap: Any) -> dict[str, Any]:
        with _RENDER_LOCK:
            record = nexus_plates.render_plates(tiles, band=band, model=spec, tag=tag, progress=cap.tick)
        print(f"wrote {len(record['tiles'])} tile plate(s) + {record['sheet']} to {tag}/")
        return {"tag": tag, "band": band, "model": spec, "sheet": record["sheet"],
                "tiles": [tile["file"] for tile in record["tiles"]]}

    job_id = REGISTRY.spawn(
        f"NEXUS plates · {nexus_plates.model_short(spec)} · {band} · {len(tiles)} tile(s)",
        render, kind="figure-nexus-plates")
    return jsonify({"ok": True, "job_id": job_id, "tag": tag, "band": band,
                    "model": spec, "tiles": tiles})


@ROUTES.get("/api/figures/nexus-plates/<tag>/<name>")
def api_figures_nexus_plate_file(tag: str, name: str):
    path = nexus_plates.run_file(tag, name)
    thumb = request.args.get("thumb")
    if thumb:
        preview = nexus_plates.thumbnail(path, _integer(thumb, "thumb must be an integer"))
        return send_file(BytesIO(preview), mimetype="image/jpeg", max_age=0, etag=False,
                         last_modified=path.stat().st_mtime)
    return send_file(path, mimetype="image/png", as_attachment=requested_flag("download"),
                     download_name=f"{tag}_{name}", max_age=0)


@ROUTES.get("/api/figures/nexus-plates/<tag>/export")
def api_figures_nexus_plate_export(tag: str):
    """Redraw one rendered run's contact sheet (``?tile=N``: that tile's
    plate) at ``?dpi=150|300|600`` as ``?format=png|pdf|svg`` from the
    cached tile outputs (read-only; the run's ``band`` and ``model`` pick
    the render). A long sheet's dpi drops to stay under 40 Mpx: the
    ``X-Plate-Dpi`` header and the file name carry the dpi used."""
    reason = "dpi and tile must be integers"
    dpi = _integer(request.args.get("dpi") or "300", reason)
    tile = _integer(request.args["tile"], reason) if request.args.get("tile") else None
    image_format = (request.args.get("format") or "png").strip().lower()
    with _RENDER_LOCK:
        body, name, used = nexus_plates.export_render(
            tag, request.args.get("band") or nexus_plates.DEFAULT_BAND,
            (request.args.get("model") or "").strip(), fmt=image_format, dpi=dpi, tile=tile)
    response = send_file(BytesIO(body), mimetype=nexus_plates.EXPORT_FORMATS[image_format],
                         as_attachment=True, download_name=name, max_age=0)
    response.headers["X-Plate-Dpi"] = str(used)
    return response


@ROUTES.get("/api/figures/real-sr")
def api_figures_real_sr():
    limit = _integer(
        request.args.get("limit") or str(real_sr_previews.DEFAULT_LIMIT), "limit must be an integer")
    return _uncached(real_sr_previews.real_sr_items(max(0, min(limit, real_sr_previews.MAX_LIMIT))))


@ROUTES.get("/api/figures/real-sr/<source>/<identifier>.jpg")
def api_figures_real_sr_thumb(source: str, identifier: str):
    side = _integer(
        request.args.get("size") or str(real_sr_previews.DEFAULT_SIDE), "size must be an integer")
    with refusing(ValueError), refusing(FileNotFoundError, status=404):
        body = real_sr_previews.real_sr_thumbnail(source, identifier, side)
    return send_file(BytesIO(body), mimetype="image/jpeg", max_age=0, etag=False)


@ROUTES.post("/api/figures/nexus-plates/<tag>/delete")
def api_figures_nexus_plates_delete(tag: str):
    return jsonify({"ok": True, "tag": nexus_plates.delete_run(tag)})
