"""Addresses of the collection of Euclid archive fields."""

from __future__ import annotations

from flask import jsonify

from euclid_polish_lab.eval.real_tiles import archive_fields
from euclid_polish_lab.web import archive_field_sync
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()


@ROUTES.get("/api/archive-fields")
def api_archive_fields():
    """Whether the collection is here and complete."""
    return jsonify(archive_fields.availability())


@ROUTES.post("/api/archive-fields/sync")
def api_archive_fields_sync():
    """Copy the collection from the cluster (a job)."""
    return jsonify({"ok": True, "job_id": archive_field_sync.start()})


def register(app) -> None:
    ROUTES.register(app)
