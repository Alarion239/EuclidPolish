"""Addresses of the system facts (System › Code and Storage) and the health checks (Home).

Everything is local: nothing here needs FASRC, and a GET never measures or starts a job.
"""

from __future__ import annotations

from flask import Flask, jsonify

from euclid_polish_lab.web import errors
from euclid_polish_lab.web.errors import flag_arg
from euclid_polish_lab.web.helpers import health, system_alerts, system_facts
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()


@ROUTES.get("/api/system")
def api_system():
    """Runtime, free space, last disk usage per root (never measures)."""
    return jsonify(system_facts.system_payload())


@ROUTES.post("/api/system/disk-usage/refresh")
def api_system_disk_usage_refresh():
    """Measure every data root in a local job (one at a time)."""
    return jsonify({"ok": True, "job_id": system_facts.spawn_disk_usage_refresh()})


@ROUTES.get("/api/system/alerts")
def api_system_alerts():
    """The Home health checks (memoised; ``?fresh=1`` recomputes)."""
    return jsonify(health.alerts_payload(fresh=flag_arg("fresh")))


@ROUTES.get("/api/system/loop")
def api_system_loop():
    """One verdict per Loop stage (Home's Loop strip and System › Lineage). Memoised; ``?fresh=1``
    recomputes it and the alerts it reads."""
    return jsonify(system_alerts.loop_payload(fresh=flag_arg("fresh")))


def register(app: Flask) -> None:
    errors.json_errors_for(app, "/api/system")
    ROUTES.register(app)
