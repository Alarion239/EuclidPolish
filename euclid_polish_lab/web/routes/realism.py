"""Route for the realism overview (Synthetic › Status): readiness of every prior."""

from __future__ import annotations

from flask import Flask, jsonify

from euclid_polish_lab.web.helpers.realism_overview import overview_payload
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()


def register(app: Flask) -> None:
    ROUTES.register(app)


@ROUTES.get("/api/realism/overview")
def api_realism_overview():
    """Read-only readiness checklist (``helpers/realism_overview.py``)."""
    return jsonify(overview_payload())
