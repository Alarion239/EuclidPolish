"""Routes for the Q1 PHZ × Euclid stellar workspace (Gaia: a count comparison)."""

from __future__ import annotations

from typing import Any

from flask import Flask, abort, jsonify

from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.population.calibration.star_fit import fit_star_population
from euclid_polish_lab.population.survey.star_colors import (
    q1_stellar_color_query_count,
    q1_stellar_color_sample_state,
    query_q1_stellar_color_sample,
)
from euclid_polish_lab.population.survey.star_counts import (
    query_q1_phz_star_counts,
    read_q1_phz_star_counts,
)
from euclid_polish_lab.visualization.population_plates import render_star_population_calibration
from euclid_polish_lab.web import errors, euclid_session
from euclid_polish_lab.web.errors import Refused, flag_arg
from euclid_polish_lab.web.helpers.american import american
from euclid_polish_lab.web.helpers.figure_download import requested_format, send_figure
from euclid_polish_lab.web.helpers.population_calibration import activate_star_candidate, star_state
from euclid_polish_lab.web.helpers.population_comparison import availability
from euclid_polish_lab.web.helpers.population_jobs import archive_catalog, stage_progress, start_job
from euclid_polish_lab.web.helpers.star_population import star_distribution_payload
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()
_COUNT_QUERIES = 260


def register(app: Flask) -> None:
    errors.json_errors_for(app, "/api/star-distribution")
    ROUTES.register(app)


def _q1_counts_state() -> dict[str, Any] | None:
    try:
        return read_q1_phz_star_counts()
    except ValueError:
        return None


@ROUTES.get("/view/star-population-calibration")
def view_star_population_calibration():
    """Render the reviewed stellar-prior plate (no Gaia counts: the console plate)."""
    image_format = requested_format()
    state = star_state()
    calibration = state.get("active") or state.get("candidate")
    if not calibration:
        abort(404, description="no stellar prior is active or pending — fit one on Synthetic › Stars")
    return send_figure(
        lambda dpi: render_star_population_calibration(calibration, output_format=image_format, dpi=dpi),
        image_format, name="euclidpolish_star_population_calibration", what="the stellar plate")


@ROUTES.get("/api/star-distribution")
def api_star_distribution():
    return jsonify(american({
        "authenticated": euclid_session.is_authenticated(),
        "color_sample": q1_stellar_color_sample_state(),
        "calibration": star_state(),
        "distribution": star_distribution_payload(include_training=flag_arg("include_training")),
        "availability": availability(),
        "q1_counts": _q1_counts_state(),
    }))


@ROUTES.post("/api/star-distribution/query")
def api_star_distribution_query():
    """Query the star counts of the survey and the fixed sample the colors are fitted to."""
    catalog = archive_catalog()
    return start_job(
        "star distribution: MER + PHZ and Gaia queries", lambda cap: _query_stars(cap, catalog))


def _query_stars(cap: Any, catalog: EuclidCatalog) -> dict[str, Any]:
    color_queries = q1_stellar_color_query_count()
    total = _COUNT_QUERIES + color_queries
    counts = query_q1_phz_star_counts(
        relogin=catalog.relogin, progress=stage_progress(cap, start=0, steps=_COUNT_QUERIES, total=total))
    colors = query_q1_stellar_color_sample(
        relogin=catalog.relogin,
        progress=stage_progress(cap, start=_COUNT_QUERIES, steps=color_queries, total=total))
    cap.tick(total, total, "stellar query caches ready")
    cap.write(
        f"Q1 stellar counts: {counts['expected_stars']:.1f} expected "
        f"PHZ stars over {counts['footprint_area_deg2']:.1f} deg²\n")
    cap.write(
        "Fixed-Q1 Euclid color sample: "
        f"{colors['euclid']['rows']} point sources; "
        f"{colors['gaia']['rows']} Gaia rows for the count comparison; "
        "density still comes only from Q1 magnitude brackets\n")
    return {"q1_counts": counts, "color_sample": colors}


@ROUTES.post("/api/star-distribution/fit")
def api_star_distribution_fit():
    """Fit the star counts and colors to the cached queries."""
    if not q1_stellar_color_sample_state().get("cached"):
        raise Refused(
            "No current fixed-Q1 Euclid color sample is cached. "
            "Query the stellar MER + PHZ data on this page first.")
    try:
        counts = read_q1_phz_star_counts()
    except ValueError as exc:
        raise Refused("Query the direct Q1 PHZ stellar counts first.") from exc
    return start_job(
        "star distribution: fit cached stellar prior", lambda cap: _fit_stars(cap, counts))


def _fit_stars(cap: Any, counts: dict[str, Any]) -> dict[str, Any]:
    cap.tick(0, 2, "fit stellar counts and colors from cached data")
    fit = fit_star_population()
    cap.tick(1, 2, "cache the stellar distribution plots")
    # The page never writes its cache; this job does, so that a restarted server reads both variants back.
    for include_training in (False, True):
        try:
            star_distribution_payload(include_training=include_training, persist=True)
        except (OSError, ValueError) as exc:
            cap.write(f"plot cache not written ({exc})\n")
    cap.tick(2, 2, "stellar distribution ready")
    cap.write(
        f"Q1 PHZ expected stars {counts['expected_stars']:.1f} over "
        f"{counts['footprint_area_deg2']:.1f} deg²; "
        f"colors from {fit['coverage']['color_rows']} cached Q1 "
        "point sources\n")
    return {"q1_phz_counts": counts, "fit": fit}


@ROUTES.post("/api/star-distribution/activate")
def api_star_distribution_activate():
    def run(cap: Any) -> dict[str, Any]:
        cap.tick(0, 1, "activate stellar population")
        result = activate_star_candidate()
        cap.tick(1, 1, "stellar population active")
        return result

    return start_job("star distribution: activate stellar population", run)
