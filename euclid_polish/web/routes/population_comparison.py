"""Routes for the field-statistics and population-comparison workspace."""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, request

from euclid_polish.io.tolerant import truthy
from euclid_polish.web import euclid_session, fasrc_fetcher
from euclid_polish.web.helpers.figure_download import requested_flag
from euclid_polish.web.helpers.galaxy_distributions import build_galaxy_distributions
from euclid_polish.web.helpers.paths import _sky_records_remote_dir
from euclid_polish.web.helpers.population_comparison import (
    availability,
    build_comparison,
    read_comparison,
    read_previous_comparison,
    refresh_population_comparison,
)
from euclid_polish.web.helpers.population_jobs import start_job
from euclid_polish.web.remote import ensure_ssh_connected
from euclid_polish.web.route_table import RouteTable

ROUTES = RouteTable()


def register(app: Flask) -> None:
    ROUTES.register(app)


@ROUTES.get("/api/population-comparison")
def api_population_comparison():
    """The field statistics. ``comparison`` is the cache at the current
    schema, else null; ``previous`` is then the last cache built at an
    older schema (Synthetic › Fields shows it with a stale badge and a
    Measure button, never rebuilding it on a visit), else null."""
    include_training = requested_flag("include_training")
    comparison = _with_one_population(read_comparison(), include_training)
    previous = None
    if comparison is None:
        previous = _with_one_population(read_previous_comparison(), include_training)
    return jsonify({
        "comparison": comparison,
        "previous": previous,
        "availability": availability(),
        "authenticated": euclid_session.is_authenticated(),
    })


def _with_one_population(
    comparison: dict[str, Any] | None, include_training: bool,
) -> dict[str, Any] | None:
    """The comparison with the histograms of the chosen fields only; the cache holds both."""
    if comparison is None:
        return None
    chosen = {key: value for key, value in comparison.items() if key != "population_with_training"}
    if include_training:
        chosen["population"] = comparison.get("population_with_training", comparison.get("population"))
    return chosen


@ROUTES.post("/api/population-comparison/build")
def api_population_comparison_build():
    return start_job(
        "population comparison: local fields", lambda cap: build_comparison(progress=cap.tick))


@ROUTES.post("/api/population-comparison/sync-training-catalog")
def api_population_comparison_sync_training_catalog():
    """Pull ``sources_train.csv``, refresh the census and (``rebuild=1``,
    the Synthetic header's one sync action) rebuild the galaxy plots so
    their training variant exists — one job instead of a client-side
    chain that breaks when the page is left."""
    remote = f"{_sky_records_remote_dir()}/sources_train.csv"
    rebuild = truthy(request.form.get("rebuild", ""))
    return start_job(
        "population comparison: training source catalog",
        lambda cap: _sync_training_catalog(cap, remote, rebuild))


def _sync_training_catalog(cap: Any, remote: str, rebuild: bool) -> dict[str, Any]:
    total = 4 if rebuild else 3
    cap.tick(0, total, "connecting to FASRC")
    ensure_ssh_connected()
    cap.tick(1, total, "training source catalog")
    result = fasrc_fetcher.fetch_one_file(remote, force=True, max_bytes=1024 * 1024 * 1024)
    if not result.ok:
        raise RuntimeError(result.error or "training source catalog sync failed")
    cap.tick(2, total, "population histograms")
    refresh_population_comparison()
    cap.tick(3, total, "population histograms")
    cap.write(f"synced sources_train.csv ({result.size_bytes or 0:,} bytes)\n")
    plots_version = None
    if rebuild:
        cap.tick(3, total, "rebuild galaxy plots")
        plots_version = build_galaxy_distributions()["version"]
        cap.tick(4, total, "galaxy plots rebuilt")
    return {
        "path": result.local_path,
        "size_bytes": result.size_bytes,
        "galaxy_plots_version": plots_version,
    }
