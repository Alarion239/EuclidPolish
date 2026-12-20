"""Addresses of the gallery of ``data/vis`` and of the synthetic training records (Synthetic › Records).

Everything but the copy from the cluster is local and works offline.
"""

from __future__ import annotations

from flask import jsonify, request

from euclid_polish.web import record_jobs
from euclid_polish.web.errors import Refused
from euclid_polish.web.fasrc_gate import requires_fasrc
from euclid_polish.web.helpers import sky_records
from euclid_polish.web.helpers.paths import _sky_records_local_dir
from euclid_polish.web.helpers.status import _list_vis_pngs
from euclid_polish.web.job_config import parse_flag
from euclid_polish.web.route_table import RouteTable

ROUTES = RouteTable()


@ROUTES.get("/api/vis/list.json")
def api_vis_list():
    """The pictures under ``data/vis/``, newest first: ``rel`` is served at ``/vis/<rel>``, and
    ``inspect_fits`` names the FITS file of the same picture if there is one."""
    return jsonify({"pngs": _list_vis_pngs()})


@ROUTES.post("/api/sky/sync")
@requires_fasrc
def api_sky_sync():
    """Copy the records from the cluster (a job; ``already_running`` with the id of one that runs).

    ``subsets`` is a comma list (default ``test,validate``; ``include_train=1`` adds ``train``) and
    ``kinds`` one of ``dirty,hr,clean,sources`` (default all). Job result: ``{ok, files:
    {<kind>_<subset>: {ok, size_bytes, error?}}, subsets, include_train}``.
    """
    return jsonify({"ok": True, **record_jobs.start_sync(
        _value("subsets"), _value("kinds"), include_train=_flag("include_train"))})


@ROUTES.get("/api/sky/sr-status")
def api_sky_sr_status():
    """The records that are here, the state of their SR cubes against the production model (``model``),
    and the running jobs."""
    return jsonify(record_jobs.status())


@ROUTES.post("/api/sky/generate-sr")
def api_sky_generate_sr():
    """Run the production model over the dirty records (a job; ``already_running`` with the id of one that
    runs). ``subsets`` is a comma list. A split that has SR cubes is skipped without ``overwrite=1``."""
    started = record_jobs.start_generating(_value("subsets"), overwrite=_flag("overwrite"))
    return jsonify({"ok": True, **started})


@ROUTES.get("/api/sky/records/sources")
def api_sky_record_sources():
    """The objects that were put into the records (``sources_<subset>.csv``).

    ``?subset=&index=`` gives one record: ``{subset, field_index, present, sources: [{row, type, render,
    x_pix, y_pix, off_field, flux_*_e, mag_vis, z, re_arcsec, theta_E_arcsec, …}], counts, geometry}``;
    without ``index`` the counts of every record of the split: ``{present, fields: [...], geometry}``.
    Positions are HR pixels (0-based, pixel centres at integers); ``geometry`` gives the HR and LR grids.
    """
    records_dir, subset = _sky_records_local_dir(), _subset()
    found = (sky_records.record_sources(records_dir, subset, _position("index"))
             if request.args.get("index") else sky_records.sources_summary(records_dir, subset))
    return jsonify({**found, "geometry": sky_records.split_geometry(records_dir, subset)})


@ROUTES.get("/api/sky/records/source")
def api_sky_record_source():
    """Every column of one object (``?subset=&index=&row=``; ``row`` is its place in the record)."""
    subset, index, row = _subset(), _position("index"), _position("row")
    try:
        return jsonify(sky_records.record_source_detail(_sky_records_local_dir(), subset, index, row))
    except KeyError as error:
        raise Refused(str(error.args[0]), 404) from error


def _value(name: str) -> str:
    return request.values.get(name, "").strip()


def _flag(name: str) -> bool:
    return parse_flag(_value(name)) is True


def _subset() -> str:
    subset = (request.args.get("subset") or "test").strip()
    if subset not in sky_records.SUBSETS:
        raise Refused(f"subset must be {'|'.join(sky_records.SUBSETS)}")
    return subset


def _position(name: str) -> int:
    """The place of a record or of an object, counted from zero."""
    try:
        position = int(request.args.get(name, ""))
    except ValueError:
        raise Refused(f"{name} must be an integer") from None
    if position < 0:
        raise Refused(f"{name} must be ≥ 0")
    return position


def register(app) -> None:
    ROUTES.register(app)
