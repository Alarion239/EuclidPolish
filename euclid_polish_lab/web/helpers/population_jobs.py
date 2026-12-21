"""Jobs of the population pages: starting one, with the archive login when it needs it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flask import Response, jsonify

from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.population.archive import Progress
from euclid_polish_lab.web import euclid_session
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.jobs import REGISTRY


def start_job(label: str, target: Callable[[Any], Any]) -> Response:
    """Run ``target`` in a job and answer with its id; it is given the log and the progress of the job."""
    return jsonify({"ok": True, "job_id": REGISTRY.spawn(label=label, target=target)})


def archive_catalog() -> EuclidCatalog:
    """The logged-in archive client; without a login the request is refused."""
    catalog = euclid_session.catalog()
    if catalog is None:
        raise Refused("Log in to the Euclid archive (System › Connections) first.")
    return catalog


def stage_progress(cap: Any, *, start: int, steps: int, total: int) -> Progress:
    """Progress of one stage of a job: its own 0-100% moves the job ``steps`` further from ``start``."""
    def report(done: int, stage_total: int, label: str) -> None:
        fraction = 0.0 if stage_total <= 0 else min(max(done / stage_total, 0.0), 1.0)
        cap.tick(start + round(steps * fraction), total, label)
    return report
