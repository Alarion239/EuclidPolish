"""Addresses of the sky atlas: the layers of the map, what is at a point, and JWST images of it.

Layers and lookups read local files only; finding and downloading JWST images are local jobs
(:mod:`euclid_polish.web.sky_pairing`). Nothing here needs the cluster.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from flask import jsonify, request

from euclid_polish.catalog import jwst_discovery
from euclid_polish.eval.stored_models import model_specs
from euclid_polish.web import errors, sky_pairing
from euclid_polish.web.errors import Refused, refusing
from euclid_polish.web.helpers import sky_atlas
from euclid_polish.web.job_config import parse_flag
from euclid_polish.web.route_table import RouteTable

ROUTES = RouteTable()

MAX_FOOTPRINT_RADIUS_DEG = 5.0


@ROUTES.get("/api/sky/layers")
def api_sky_layers():
    return jsonify(sky_atlas.layers_payload())


@ROUTES.get("/api/sky/layer/<layer_id>")
def api_sky_layer(layer_id: str):
    try:
        return jsonify(sky_atlas.layer_features(layer_id))
    except KeyError:
        raise Refused(f"unknown sky layer {layer_id!r}", 404) from None


@ROUTES.get("/api/sky/at")
def api_sky_at():
    """What is known at a point (``ra``, ``dec``)."""
    return jsonify(sky_atlas.at(*_position(request.args)))


@ROUTES.post("/api/sky/jwst/discover")
def api_sky_jwst_discover():
    """Search the JWST archive (a job) over Q1 fields (comma list ``fields``) or a cone
    (``region=ra,dec,radius_deg``); ``refresh=1`` asks the archive again for places it answered before."""
    fields = [name.strip() for name in (request.form.get("fields") or "").split(",") if name.strip()]
    region = _region(request.form.get("region") or "")
    started = sky_pairing.start_discovery(
        fields, region, refresh=parse_flag(request.form.get("refresh")) is True)
    return jsonify({"ok": True, **started, "fields": fields, "region": list(region) if region else None})


@ROUTES.get("/api/sky/jwst/footprints")
def api_sky_jwst_footprints():
    """The discovered JWST footprints within ``r`` degrees of a point."""
    ra, dec = _position(request.args)
    radius = _number(request.args, "r", 0.5)
    if not 0 < radius <= MAX_FOOTPRINT_RADIUS_DEG:
        raise Refused(f"r must be in (0, {MAX_FOOTPRINT_RADIUS_DEG:g}] degrees")
    return jsonify({"ra": ra, "dec": dec, "r": radius, **jwst_discovery.footprints_in_cone(ra, dec, radius)})


@ROUTES.post("/api/sky/jwst/pair")
def api_sky_jwst_pair():
    """Download a JWST image with the Euclid images of the same place (a job).

    ``obs_id`` names a discovered observation; without it the pair is the one at ``ra``, ``dec`` (``filter``
    chooses the NEXUS filter). ``run`` names models to run on it afterwards.
    """
    form = request.form
    size = _number(form, "size_arcsec", 30.0)
    if not 1.0 <= size <= 120.0:
        raise Refused("size_arcsec must be between 1 and 120")
    with refusing(ValueError):
        specs = model_specs.parse_specs(form.get("run", ""))
    filter_name = (form.get("filter") or "F200W").strip().upper()
    if filter_name not in sky_pairing.NEXUS_FILTERS:
        raise Refused(f"filter must be one of {', '.join(sky_pairing.NEXUS_FILTERS)}")
    obs_id = (form.get("obs_id") or "").strip()
    pair = (sky_pairing.pair_of_observation(obs_id, size) if obs_id
            else sky_pairing.pair_at(*_position(form), filter_name, size))
    answer, status = sky_pairing.start_pairing(pair, specs)
    return jsonify(answer), status


def _number(source: Mapping[str, str], name: str, default: float | None = None) -> float:
    text = source.get(name)
    if not text:
        if default is None:
            raise Refused(f"{name} is required (degrees)")
        return default
    try:
        number = float(text)
    except ValueError:
        raise Refused(f"{name} must be a number (degrees)") from None
    if not math.isfinite(number):
        raise Refused(f"{name} must be finite")
    return number


def _position(source: Mapping[str, str]) -> tuple[float, float]:
    ra, dec = _number(source, "ra"), _number(source, "dec")
    _check_position(ra, dec)
    return ra, dec


def _check_position(ra: float, dec: float) -> None:
    if not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0):
        raise Refused("ra must be in [0, 360) and dec in [-90, 90]")


def _region(text: str) -> tuple[float, float, float] | None:
    """A cone ``ra,dec,radius_deg``; ``None`` for an empty text."""
    if not text.strip():
        return None
    with refusing(ValueError):
        numbers = [float(part) for part in text.split(",")]
    if len(numbers) != 3 or not all(map(math.isfinite, numbers)):
        raise Refused("region must be 'ra,dec,radius_deg'")
    ra, dec, radius = numbers
    _check_position(ra, dec)
    if not 0 < radius <= 10:
        raise Refused("region radius must be in (0, 10] degrees")
    return ra, dec, radius


def register(app) -> None:
    errors.json_errors_for(app, "/api/sky/")
    ROUTES.register(app)
