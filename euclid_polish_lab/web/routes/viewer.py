"""The addresses of the image viewer and of its saved results.

``GET /viewer/meta/<collection>``         what a collection holds (``?id=`` adds the ``index`` of that object)
``GET /viewer/cube/<collection>/<index>`` one tier of one object as raw numbers
``GET /viewer/cube/<collection>?id=``     the same, by the ``id`` of the object
``GET|POST /viewer/results``              list the saved results, or save matched crops
``GET /viewer/results/<id>``              one saved result
``GET /viewer/results/<id>/panel.png``    one tier as an image, by default the main one
``GET /viewer/results/<id>/<tier>.fits``  one saved crop
``POST /viewer/results/<id>/rename``      set or clear its label
``POST /viewer/results/<id>/delete``      delete it
``GET /viewer/results/grid.<png|pdf>``    a sheet of results
``GET|POST /viewer/grid-layouts``         list or save named sheets
``POST /viewer/grid-layouts/<id>/delete`` delete one

A cube is little-endian float32 in C order; its shape and display facts are in ``X-Cube-*`` headers, so that
the browser needs no envelope around the numbers. Every failure is JSON with an ``error``. The addresses that
change a saved result or a sheet also say ``"ok": false``.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from typing import Any

from flask import Flask, Response, jsonify, request, send_file
from flask.typing import ResponseReturnValue

from euclid_polish.image import Image
from euclid_polish_lab.web import errors
from euclid_polish_lab.web.helpers import viewer_data
from euclid_polish_lab.web.route_table import RouteTable
from euclid_polish_lab.web.saved_results import grid, grid_geometry, layouts, manage, panels, save, summary
from euclid_polish_lab.web.saved_results.bundles import ViewerResultError

ROUTES = RouteTable()

#: The parameters of collections; each collection reads its own and ignores the others.
COLLECTION_PARAMS = (
    "subset",  # sky
    "field",  # real-field, nexus-field
    "jwst_band",  # jwst-euclid, real
    "source", "models",  # real
    "path", "hdu", "stack", "bin", "render",  # fits
    "study",  # study
    viewer_data.BHR_FWHM_PARAM,  # sky, evaluation
    "psf_warp", "psf_warp_seed",  # psfs
)

View = Callable[..., ResponseReturnValue]


def _refusals_as_json(*, with_ok: bool) -> Callable[[View], View]:
    """Decorator: answer a refused request with ``{"error"}``, or with ``{"ok": false, "error"}``."""
    def decorate(view: View) -> View:
        @functools.wraps(view)
        def answer(**address: Any) -> ResponseReturnValue:
            try:
                return view(**address)
            except (ViewerResultError, viewer_data.ViewerError) as refusal:
                body: dict[str, Any] = {"error": str(refusal)}
                return jsonify({"ok": False, **body} if with_ok else body), refusal.code
        return answer
    return decorate


def _revalidated(response: Response) -> Response:
    """The browser may keep the answer but must ask whether it still holds."""
    response.headers["Cache-Control"] = "no-cache"
    return response


def _payload() -> dict[str, Any]:
    """The body of the request: a JSON object or a form."""
    if not request.is_json:
        return request.form.to_dict(flat=True)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ViewerResultError(400, "request body must be a JSON object")
    return payload


# ------------------------------------------------------------------ saved results

@ROUTES.get("/viewer/results")
def viewer_result_list() -> ResponseReturnValue:
    return jsonify(summary.list_results())


@ROUTES.post("/viewer/results")
@_refusals_as_json(with_ok=False)
def viewer_result_save() -> ResponseReturnValue:
    result = save.save_result(_payload())
    response = jsonify({"id": result["id"], "result_id": result["id"], "result": result})
    response.status_code = 201
    response.headers["Location"] = f"/viewer/results/{result['id']}"
    return _revalidated(response)


@ROUTES.get("/viewer/results/<result_id>")
@_refusals_as_json(with_ok=False)
def viewer_result_get(result_id: str) -> ResponseReturnValue:
    return _revalidated(jsonify({"result": summary.get_result_summary(result_id)}))


@ROUTES.get("/viewer/results/<result_id>/panel.png")
@_refusals_as_json(with_ok=False)
def viewer_result_panel(result_id: str) -> ResponseReturnValue:
    panel = panels.panel_request(
        result_id, request.args.get("tier", ""), request.args.get("mode", ""), request.args.get("size"))
    if panel.etag in request.if_none_match:
        response = Response(status=304)
    else:
        response = Response(panels.render_panel_png(panel), mimetype="image/png")
        response.headers["Content-Disposition"] = (
            f'inline; filename="{result_id}_{panel.logical}_{panel.mode}.png"')
    response.set_etag(panel.etag)
    return _revalidated(response)


@ROUTES.get("/viewer/results/<result_id>/<logical>.fits")
@_refusals_as_json(with_ok=False)
def viewer_result_fits(result_id: str, logical: str) -> ResponseReturnValue:
    path, name = panels.result_fits(result_id, logical)
    return send_file(path, mimetype="application/fits", as_attachment=True, download_name=name, max_age=0)


@ROUTES.post("/viewer/results/<result_id>/rename")
@_refusals_as_json(with_ok=True)
def viewer_result_rename(result_id: str) -> ResponseReturnValue:
    return jsonify({"ok": True, "result": manage.rename_result(result_id, _payload().get("label"))})


@ROUTES.post("/viewer/results/<result_id>/delete")
@_refusals_as_json(with_ok=True)
def viewer_result_delete(result_id: str) -> ResponseReturnValue:
    return jsonify({"ok": True, "id": manage.delete_result(result_id)})


# ------------------------------------------------------------------ sheets

@ROUTES.get("/viewer/results/grid.<output_format>")
@_refusals_as_json(with_ok=False)
def viewer_result_grid(output_format: str) -> ResponseReturnValue:
    body = grid.render_grid(
        request.args.getlist("result"),
        request.args.getlist("row"),
        output_format,
        request.args.get("dpi", str(grid_geometry.DEFAULT_GRID_DPI)),
        missing=request.args.get("missing", "refuse"),
    )
    response = Response(body, mimetype="image/png" if output_format == "png" else "application/pdf")
    response.headers["Content-Disposition"] = f'inline; filename="viewer_results_grid.{output_format}"'
    return _revalidated(response)


@ROUTES.get("/viewer/grid-layouts")
@_refusals_as_json(with_ok=True)
def viewer_grid_layouts() -> ResponseReturnValue:
    return _revalidated(jsonify(layouts.list_layouts()))


@ROUTES.post("/viewer/grid-layouts")
@_refusals_as_json(with_ok=True)
def viewer_grid_layout_save() -> ResponseReturnValue:
    layout, created = layouts.save_layout(_payload())
    return jsonify({"ok": True, "layout": layout, "created": created}), (201 if created else 200)


@ROUTES.post("/viewer/grid-layouts/<layout_id>/delete")
@_refusals_as_json(with_ok=True)
def viewer_grid_layout_delete(layout_id: str) -> ResponseReturnValue:
    return jsonify({"ok": True, "id": layouts.delete_layout(layout_id)})


# ------------------------------------------------------------------ collections

def _params() -> dict[str, str]:
    return {key: request.args[key] for key in COLLECTION_PARAMS if key in request.args}


@ROUTES.get("/viewer/meta/<collection>")
@_refusals_as_json(with_ok=False)
def viewer_meta(collection: str) -> ResponseReturnValue:
    meta = viewer_data.get_meta(collection, _params())
    object_id = request.args.get("id")
    if object_id is not None:
        meta["index"] = viewer_data.index_of(meta.get("objects") or [], object_id)
    # Revalidated because an evaluation replaces its objects while it runs.
    return _revalidated(jsonify(meta))


@ROUTES.get("/viewer/cube/<collection>")
@_refusals_as_json(with_ok=False)
def viewer_cube_by_id(collection: str) -> ResponseReturnValue:
    object_id = request.args.get("id")
    if not object_id:
        raise viewer_data.ViewerError(400, "pass ?id=<object id> or use /viewer/cube/<collection>/<index>")
    return _cube_response(collection, viewer_data.resolve_index(collection, object_id, _params()))


@ROUTES.get("/viewer/cube/<collection>/<int:index>")
@_refusals_as_json(with_ok=False)
def viewer_cube(collection: str, index: int) -> ResponseReturnValue:
    return _cube_response(collection, index)


def _band_names(info: dict[str, Any], channels: int) -> tuple[str, ...]:
    """The names of the channels: those of the collection, the Euclid bands, or ``ch0``, ``ch1``, …"""
    bands = tuple(info.get("bands") or ())
    if len(bands) == channels:
        return bands
    if channels <= len(viewer_data.BAND_NAMES):
        return tuple(viewer_data.BAND_NAMES[:channels])
    return tuple(f"ch{i}" for i in range(channels))


def _cube_headers(index: int, shape: tuple[int, ...], bands: tuple[str, ...],
                  info: dict[str, Any]) -> dict[str, str]:
    headers = {
        "X-Cube-Shape": ",".join(str(side) for side in shape),
        "X-Cube-Bands": ",".join(bands),
        "X-Cube-Label": str(info.get("label", "")),
        "X-Cube-Asinh": repr(float(info.get("asinh", 100.0))),
        "X-Cube-Pixscale": repr(float(info["pixscale"])),
        "X-Cube-Index": str(index),
    }
    if info.get("direct_rgb"):
        headers["X-Cube-Direct-RGB"] = "1"
    if "transfer_group" in info:
        headers["X-Cube-Transfer-Group"] = str(info["transfer_group"])
    if "display_scale" in info:
        # A factor for the contrast in the viewer only: the numbers of the cube are not multiplied by it.
        headers["X-Cube-Display-Scale"] = repr(float(info["display_scale"]))
    if info.get("wcs"):
        headers["X-Cube-WCS"] = json.dumps(info["wcs"], separators=(",", ":"), sort_keys=True)
    if info.get("unit"):
        headers["X-Cube-Unit"] = str(info["unit"])
    return headers


def _cube_response(collection: str, index: int) -> Response:
    cube, info = viewer_data.get_cube(collection, index, (request.args.get("tier") or "").strip(), _params())
    bands = _band_names(info, cube.shape[-1])
    image = Image(data=cube, pixel_scale_arcsec=float(info["pixscale"]), band_names=bands, is_clean=True)
    response = Response(image.to_raw_bytes(), mimetype="application/octet-stream")
    headers = _cube_headers(index, image.wire_meta()["shape"], bands, info)
    response.headers.update(headers)
    # A page of another origin can read only the headers that are named here.
    response.headers["Access-Control-Expose-Headers"] = ",".join(headers)
    return _revalidated(response)


def register(app: Flask) -> None:
    errors.json_errors_for(app, "/viewer/")
    ROUTES.register(app)
