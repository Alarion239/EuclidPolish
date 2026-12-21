"""The addresses of the JWST × Euclid fields: jobs that download or infer them, and their files.

Nothing is downloaded by a GET. Most addresses here answer a refusal with ``{"error"}``; the two that work on
a saved NEXUS field also say ``"ok": false``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NoReturn

from flask import Flask, Response, abort, jsonify, make_response, request, send_file
from flask.typing import ResponseReturnValue

from euclid_polish.io.tolerant import comma_list
from euclid_polish_lab.eval.jwst_fields import (
    inference,
    locations,
    nexus_bands,
    nexus_field,
    nexus_mosaics,
    nexus_pair,
    pair_download,
    pair_folder,
)
from euclid_polish_lab.eval.real_tiles import nexus, pairs
from euclid_polish_lab.eval.stored_models import model_list, model_specs
from euclid_polish_lab.web import errors
from euclid_polish_lab.web.helpers import nexus_jobs
from euclid_polish_lab.web.jobs import REGISTRY
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,220}$")
_DEFAULT_SIZE_ARCSEC = "30"
_MIN_SIZE_ARCSEC, _MAX_SIZE_ARCSEC = 1.0, 120.0


def _refuse(reason: str, status: int = 400) -> NoReturn:
    """Answer ``{"error"}``, without the ``ok`` that the console's own error handler adds."""
    abort(make_response(jsonify({"error": reason}), status))


# ------------------------------------------------------------------ what a request names

def _field_id() -> str:
    return request.form.get("field_id", "").strip()


def _size_arcsec() -> float:
    try:
        return float(request.form.get("size_arcsec", _DEFAULT_SIZE_ARCSEC))
    except ValueError:
        _refuse("size_arcsec must be a number")


def _check_size(size_arcsec: float) -> None:
    if not _MIN_SIZE_ARCSEC <= size_arcsec <= _MAX_SIZE_ARCSEC:
        _refuse("size_arcsec must be between 1 and 120 arcsec")


def _nexus_filter() -> str:
    name = request.form.get("filter", "F200W").strip().upper()
    if name not in {str(product["filter"]) for product in nexus_mosaics.nexus_product_options()}:
        _refuse("NEXUS filter must be F200W or F444W")
    return name


def _saved_nexus_field(otherwise: str) -> str:
    """The id of a saved NEXUS field; 404 with the text ``otherwise`` when it is not saved or not complete."""
    identifier = _field_id()
    if not _SAFE_ID.fullmatch(identifier) or not any(
        field.get("field_id") == identifier for field in nexus_field.nexus_fields()
    ):
        raise errors.Refused(otherwise, 404)
    return identifier


def _saved_pair(identifier: str) -> dict[str, Any] | None:
    """The manifest of a complete saved pair."""
    if not _SAFE_ID.fullmatch(identifier):
        return None
    return pair_folder.usable_manifest(pairs.pair_root() / identifier)


# ------------------------------------------------------------------ pairs at the locations of the list

@ROUTES.post("/api/jwst-euclid/download")
def api_jwst_euclid_download() -> Response:
    identifier = _field_id()
    size_arcsec = _size_arcsec()
    if not _SAFE_ID.fullmatch(identifier):
        _refuse("select a sky location from the field list")
    _check_size(size_arcsec)
    location = locations.find_location_group(identifier)
    if location is None:
        _refuse("select a sky location from the cached field list before downloading")
    job_id = REGISTRY.spawn(
        f"download JWST bands + Euclid ({location.get('jwst_target_name') or identifier})",
        lambda cap: pair_download.download_and_align_pair(
            location, size_arcsec=size_arcsec, progress=cap.tick),
    )
    return jsonify({"job_id": job_id, "field_id": identifier})


@ROUTES.post("/api/jwst-euclid/download-all")
def api_jwst_euclid_download_all() -> Response:
    size_arcsec = _size_arcsec()
    _check_size(size_arcsec)
    groups, _status = locations.location_groups()
    remaining = sum(not group.get("available") and group.get("euclid_coverage_status") != "not_covered"
                    for group in groups)
    job_id = REGISTRY.spawn(
        f"download remaining JWST bands + Euclid ({remaining} locations)",
        lambda cap: pair_download.download_remaining_locations(
            size_arcsec=size_arcsec, progress=cap.tick),
    )
    return jsonify({"job_id": job_id, "remaining_count": remaining})


@ROUTES.post("/api/jwst-euclid/infer")
def api_jwst_euclid_infer() -> Response:
    identifier = _field_id()
    if _saved_pair(identifier) is None:
        _refuse("save a valid JWST × Euclid field before inference", 404)
    job_id = REGISTRY.spawn(
        f"run the production model ({identifier})",
        lambda cap: inference.run_starfull_pair_inference(identifier, progress=cap.tick),
    )
    return jsonify({"job_id": job_id, "field_id": identifier})


def _pair_file(identifier: str, kind: str) -> Path | None:
    """The file ``kind`` of a saved pair, if the pair has it. The manifest cannot point out of its folder."""
    manifest = _saved_pair(identifier) or {}
    name = manifest.get("files", {}).get(kind)
    if name is None and kind in {"lr", "starfull"}:
        name = (manifest.get("inference", {}).get("files") or {}).get(kind)
    if not isinstance(name, str):
        return None
    root = pairs.pair_root().resolve()
    folder = (root / identifier).resolve()
    path = (folder / name).resolve()
    return path if folder.parent == root and path.is_relative_to(folder) and path.is_file() else None


@ROUTES.get("/api/jwst-euclid/field/<identifier>/download/<kind>")
def api_jwst_euclid_download_asset(identifier: str, kind: str) -> Response:
    path = _pair_file(identifier, kind)
    if path is None:
        _refuse("paired field asset not found", 404)
    return send_file(path, as_attachment=True, download_name=path.name, max_age=0)


# ------------------------------------------------------------------ NEXUS

@ROUTES.get("/api/jwst-euclid/nexus/fields")
def api_nexus_fields() -> Response:
    """The saved fields. ``matched_band_counts`` counts the tiles with each filter matched to VIS, Y and J."""
    return jsonify({"fields": [{
        "field_id": field.get("field_id"),
        "filter": field.get("filter"),
        "target_name": field.get("target_name"),
        "count": field.get("count"),
        "tile_size_euclid_pixels": field.get("tile_size_euclid_pixels"),
        "tile_size_jwst_pixels": field.get("tile_size_jwst_pixels"),
        "four_band_count": field.get("four_band_count", 0),
        "sr_count": field.get("sr_count", 0),
        "current_sr_count": field.get("current_sr_count", 0),
        "stale_sr_count": field.get("stale_sr_count", 0),
        "matched_band_counts": field.get("matched_band_counts", {}),
    } for field in nexus_field.nexus_fields()]})


@ROUTES.post("/api/jwst-euclid/nexus/download")
def api_nexus_download() -> ResponseReturnValue:
    """One cutout of a NEXUS mosaic at a position, with the Euclid VIS of the same place."""
    try:
        ra = float(request.form.get("ra", ""))
        dec = float(request.form.get("dec", ""))
        size_arcsec = float(request.form.get("size_arcsec", _DEFAULT_SIZE_ARCSEC))
    except ValueError:
        _refuse("NEXUS RA, Dec, and cutout size must be numbers")
    filter_name = _nexus_filter()
    if not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0
            and _MIN_SIZE_ARCSEC <= size_arcsec <= _MAX_SIZE_ARCSEC):
        _refuse("NEXUS coordinates or cutout size are outside the supported range")
    identifier = nexus_mosaics.nexus_pair_id(ra, dec, filter_name, size_arcsec)
    payload, status = nexus_jobs.start(
        f"download NEXUS {filter_name} + matching Euclid VIS ({identifier})",
        lambda cap: nexus_pair.download_nexus_pair(
            ra=ra, dec=dec, filter_name=filter_name, size_arcsec=size_arcsec, progress=cap.tick),
        key=f"pair:{identifier}",
    )
    return jsonify({**payload, "field_id": identifier}), status


@ROUTES.post("/api/jwst-euclid/nexus/download-field")
def api_nexus_download_field() -> ResponseReturnValue:
    """A whole NEXUS mosaic cut into tiles, with the four Euclid bands where they exist."""
    filter_name = _nexus_filter()
    payload, status = nexus_jobs.start(
        f"cache NEXUS {filter_name} mosaic + four-band Euclid coverage",
        lambda cap: nexus_field.download_nexus_field(filter_name=filter_name, progress=cap.tick),
        key=f"field:{filter_name}",
    )
    return jsonify(payload), status


@ROUTES.post("/api/jwst-euclid/nexus/matched-bands")
def api_nexus_matched_bands() -> ResponseReturnValue:
    """The NIRCam filters matched to VIS, Y and J on every tile of a saved field, from the local mosaics."""
    identifier = _saved_nexus_field("save a valid NEXUS Euclid field first")
    payload, status = nexus_jobs.start(
        f"cache NEXUS matched bands (F090W, F115W, F150W) · {identifier}",
        lambda cap: nexus_bands.cache_nexus_matched_bands(identifier, progress=cap.tick),
        key=f"matched:{identifier}",
    )
    return jsonify({**payload, "field_id": identifier}), status


def _requested_tiles(identifier: str) -> list[str] | None:
    """The tiles of a comma list of ids (``f200w-0040``) or source indices; None means all of them."""
    tiles = comma_list(request.form.get("tiles"))
    if not tiles:
        return None
    inference.selected_positions(nexus.read_field_manifest(identifier) or {}, tiles)
    return tiles


def _requested_model() -> str:
    """The model to run, by default the production one; :class:`ValueError` when it cannot run now."""
    specs = model_specs.parse_specs(request.form.get("spec") or model_specs.SPEC_PRODUCTION)
    if len(specs) != 1:
        raise ValueError("pass exactly one model spec (spec=production, member:<N>, "
                         "universal:<N> or milestone:<member>@<step>)")
    try:
        model = model_list.resolve_spec(specs[0])
    except KeyError as error:
        raise ValueError(str(error.args[0] if error.args else error)) from None
    if not model.available:
        raise ValueError(f"{model.spec} cannot run now: {model.reason}")
    return model.spec


@ROUTES.post("/api/jwst-euclid/nexus/infer")
def api_nexus_infer() -> Response:
    """Run one model on tiles of a saved field."""
    identifier = _saved_nexus_field("save a valid NEXUS Euclid field before inference")
    with errors.refusing(ValueError):
        tiles = _requested_tiles(identifier)
        spec = _requested_model()
    scope = f"{len(tiles)} tile(s)" if tiles else "every tile"
    job_id = REGISTRY.spawn(
        f"NEXUS inference · {spec} · {scope} ({identifier})",
        lambda cap: inference.run_starfull_nexus_field_inference(
            identifier, tiles=tiles, spec=spec, progress=cap.tick),
        kind="nexus-inference",
    )
    return jsonify({"ok": True, "job_id": job_id, "field_id": identifier, "tiles": tiles, "spec": spec})


def register(app: Flask) -> None:
    ROUTES.register(app)
