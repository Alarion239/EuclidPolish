"""Routes for the galaxy distributions and prior (Synthetic › Galaxies)."""

from __future__ import annotations

from functools import partial
from typing import Any

from flask import Flask, abort, jsonify, request

from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    COLOR_SFR_FAINT_COLORS,
    COLOR_SFR_NOISE_REMOVALS,
    DEEPEST_ROWS,
    ONE_GAUSSIAN,
)
from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.population.calibration.galaxy_fit import fit_euclid_joint_galaxy_candidate
from euclid_polish_lab.population.census.collect import refresh_cached_euclid_population_multi
from euclid_polish_lab.population.survey.galaxy_counts import (
    fit_q1_galaxy_aperture_counts,
    query_q1_galaxy_aperture_counts,
    read_q1_galaxy_aperture_counts,
)
from euclid_polish_lab.population.survey.galaxy_sizes import (
    Q1_GALAXY_RADIUS_TOTAL_QUERIES,
    query_q1_galaxy_radius_statistics,
    read_q1_galaxy_radius_statistics,
)
from euclid_polish_lab.visualization.population_plates import (
    render_galaxy_distribution_plate,
    render_population_atlas,
)
from euclid_polish_lab.web import errors, euclid_session
from euclid_polish_lab.web.errors import Refused, flag_arg, refusing
from euclid_polish_lab.web.helpers.american import american
from euclid_polish_lab.web.helpers.figure_download import requested_format, send_figure
from euclid_polish_lab.web.helpers.galaxy_distributions import (
    build_galaxy_distributions,
    read_galaxy_distributions,
    read_joint_pair,
)
from euclid_polish_lab.web.helpers.population_calibration import (
    activate_joint_galaxy_candidate,
    joint_galaxy_state,
    joint_galaxy_state_summary,
)
from euclid_polish_lab.web.helpers.population_comparison import availability
from euclid_polish_lab.web.helpers.population_jobs import archive_catalog, stage_progress, start_job
from euclid_polish_lab.web.route_table import RouteTable

ROUTES = RouteTable()
_APERTURE_QUERIES = 560


def register(app: Flask) -> None:
    # The Figures › Plates tab shows the reasons of the views verbatim.
    errors.json_errors_for(app, "/view/", "/api/galaxy-distributions")
    ROUTES.register(app)


def _q1_counts_state() -> dict[str, Any] | None:
    try:
        return read_q1_galaxy_aperture_counts()
    except ValueError:
        return None


def _q1_radius_state() -> dict[str, Any] | None:
    try:
        return read_q1_galaxy_radius_statistics()
    except ValueError:
        return None


def galaxy_fit_missing(counts: dict | None, radius: dict | None) -> str | None:
    """Why the galaxy prior cannot be refitted from the cache yet (the first
    missing piece, in words), or None when every aperture checkpoint and Rₑ
    bracket is cached."""
    if not counts:
        return ("No cached Q1 aperture checkpoints: run Query MER + PHZ "
                "(How this is produced) first.")
    done = counts.get("completed_queries", counts.get("query_count"))
    total = counts.get("total_queries")
    if not counts.get("complete") or (done is not None and total is not None and done < total):
        where = f" ({done} of {total} cached)" if done is not None and total is not None else ""
        return f"The Q1 aperture checkpoints are incomplete{where}: run Query MER + PHZ to resume."
    if not radius or not radius.get("complete"):
        where = (f" ({radius.get('completed_queries')} of {radius.get('total_queries')} cached)"
                 if radius else "")
        return f"The Q1 Rₑ brackets are incomplete{where}: run Query MER + PHZ to resume."
    return None


@ROUTES.get("/view/galaxy-distribution-plate")
def view_galaxy_distribution_plate():
    """Download the four-panel galaxy population diagnostic."""
    image_format = requested_format()

    def render(dpi: int) -> bytes:
        page = read_galaxy_distributions(include_training=flag_arg("include_training"))
        return render_galaxy_distribution_plate(page, output_format=image_format, dpi=dpi)

    return send_figure(
        render, image_format, name="euclidpolish_galaxy_distributions_2x2", what="the galaxy plate")


@ROUTES.get("/view/population-atlas")
def view_population_atlas():
    """Download the reviewed Euclid brightness-radius fit."""
    image_format = requested_format()
    candidate = joint_galaxy_state().get("candidate")
    if not candidate:
        abort(404, description=(
            "no joint galaxy-population candidate — fit one on Synthetic › Galaxies"))
    return send_figure(
        lambda dpi: render_population_atlas(candidate, output_format=image_format, dpi=dpi),
        image_format, name="euclidpolish_population_atlas", what="the population atlas")


@ROUTES.get("/api/galaxy-distributions")
def api_galaxy_distributions():
    return jsonify({
        **read_galaxy_distributions(include_training=flag_arg("include_training")),
        "availability": availability(),
        "authenticated": euclid_session.is_authenticated(),
        "q1_counts": _q1_counts_state(),
        "q1_radius": _q1_radius_state(),
        "calibration": american(joint_galaxy_state_summary()),
    })


@ROUTES.get("/api/galaxy-distributions/joint-pair")
def api_galaxy_joint_pair():
    with refusing(ValueError):
        return jsonify(read_joint_pair(request.args.get("x", ""), request.args.get("y", "")))


@ROUTES.post("/api/galaxy-distributions/query-q1-counts")
def api_query_q1_galaxy_counts():
    """Query the counts and sizes of the survey, fit them and draw the page again.

    The star counts and colors have their own action on Synthetic › Stars.
    """
    catalog, color_method = archive_catalog(), _requested_color_method()
    return start_job(
        "galaxy distributions: MER + PHZ queries and fits",
        lambda cap: _query_and_fit(cap, catalog, color_method))


def _requested_color_method() -> dict[str, str]:
    """How the fit treats the colors: ``color_noise_removal`` and ``faint_colors`` of the form.

    What the form leaves out stays as in the active calibration, so that a refit never changes it unasked.
    """
    model = (joint_galaxy_state().get("active") or {}).get("color_sfr_model") or {}
    active = {
        "color_noise_removal": model.get("noise_removal", ONE_GAUSSIAN),
        "faint_colors": model.get("faint_colors", DEEPEST_ROWS),
    }
    choices = {"color_noise_removal": COLOR_SFR_NOISE_REMOVALS, "faint_colors": COLOR_SFR_FAINT_COLORS}
    method = {name: request.form.get(name) or value for name, value in active.items()}
    for name, known in choices.items():
        if method[name] not in known:
            raise Refused(f"{name} cannot be {method[name]!r}; use one of {', '.join(known)}.")
    return method


def _fit_candidate(cap: Any, color_method: dict[str, str]) -> dict[str, Any]:
    """Fit the candidate and write to the log how its colors were treated."""
    candidate = fit_euclid_joint_galaxy_candidate(**color_method)
    cap.write(f"colors: noise removal {color_method['color_noise_removal']}, "
              f"faint colors {color_method['faint_colors']}\n")
    return candidate


def _query_and_fit(cap: Any, catalog: EuclidCatalog, color_method: dict[str, str]) -> dict[str, Any]:
    queries = _APERTURE_QUERIES + Q1_GALAXY_RADIUS_TOTAL_QUERIES
    total = queries + 3
    counts = query_q1_galaxy_aperture_counts(
        relogin=catalog.relogin,
        progress=stage_progress(cap, start=0, steps=_APERTURE_QUERIES, total=total))
    radii = query_q1_galaxy_radius_statistics(
        relogin=catalog.relogin,
        progress=stage_progress(
            cap, start=_APERTURE_QUERIES, steps=Q1_GALAXY_RADIUS_TOTAL_QUERIES, total=total))
    cap.tick(queries, total, "fit Q1 VIS 2FWHM straight line")
    brightness_fit = fit_q1_galaxy_aperture_counts()
    cap.tick(queries + 1, total, "fit aggregate Sersic R_e and MER FWHM relations")
    joint_fit = _fit_candidate(cap, color_method)
    cap.tick(queries + 2, total, "rebuild galaxy-distribution plots")
    plots = build_galaxy_distributions()
    cap.tick(total, total, "MER + PHZ galaxy population ready")
    cap.write(
        f"Q1 MER + PHZ galaxy brightness ready from VIS {counts['bright']:.1f} to {counts['faint']:.1f}: "
        f"{counts['completed_queries']}/{counts['total_queries']} aperture-bin checkpoints over "
        f"{counts['footprint_area_deg2']:.1f} deg²\n")
    cap.write(
        f"Q1 aggregate Sersic R_e + MER FWHM statistics: "
        f"{radii['completed_queries']}/{radii['total_queries']} "
        "grouped queries; no object rows or random field sampling\n")
    cap.write(
        f"Joint galaxy candidate {joint_fit['fingerprint'][:12]}… ready; "
        "review the plots before activation\n")
    return {
        "galaxy_counts": counts,
        "galaxy_radius": radii,
        "brightness_fit": brightness_fit,
        "joint_galaxy_fit": _joint_fit_result(joint_fit),
        "plots": {"version": plots["version"]},
    }


def _joint_fit_result(fit: dict[str, Any]) -> dict[str, Any]:
    """What a job keeps of a fit: the colour forest in it is too large for the job ledger."""
    return {
        "fingerprint": fit.get("fingerprint"),
        "version": fit.get("version"),
        "surface_density_arcmin2": (fit.get("generation") or {}).get("surface_density_arcmin2"),
    }


@ROUTES.post("/api/galaxy-distributions/refresh-population-cones")
def api_refresh_population_cones():
    """Re-query the saved 24-cone population footprint (schema refresh)."""
    catalog = archive_catalog()

    def run(cap: Any) -> dict[str, Any]:
        meta = refresh_cached_euclid_population_multi(progress=cap.tick, relogin=catalog.relogin)
        cap.write(
            f"population cache v{meta['catalog_version']}: {meta['rows']} rows over "
            f"{meta['cone_count']} cones ({meta['area_arcmin2']:.0f} arcmin²)\n")
        for warning in meta.get("warnings", ()):
            cap.write(f"! {warning}\n")
        return {key: meta[key] for key in ("catalog_version", "rows", "cone_count")}

    return start_job("galaxy distributions: re-query population cones", run)


@ROUTES.post("/api/galaxy-distributions/fit-q1-counts")
def api_fit_q1_galaxy_counts():
    """Fit the cached aperture counts; the object catalog is not used."""
    counts = _q1_counts_state()
    if counts is None:
        raise Refused("Query and cache Q1 MER + PHZ aperture counts first.")
    fit_ready = counts.get("fit_ready") or any(
        int(aperture.get("queried_bins") or len(aperture.get("bins", []))) >= 4
        for aperture in counts.get("apertures", {}).values()
    )
    if not fit_ready:
        raise Refused(
            "Cache at least four Q1 magnitude bins per aperture "
            "before fitting. Zero-count bins are allowed.")

    def run(cap: Any) -> dict[str, Any]:
        cap.tick(0, 1, "fit cached Q1 aperture-count curves")
        result = fit_q1_galaxy_aperture_counts()
        cap.tick(1, 1, "Q1 aperture-count curves fitted")
        cap.write(
            f"fitted {len(result['apertures'])} Q1 aperture curves; no object catalog was used\n")
        return result

    return start_job("galaxy distributions: fit cached Q1 aperture counts", run)


@ROUTES.post("/api/galaxy-distributions/fit")
def api_fit_galaxy_prior():
    """Synthetic › Galaxies › Prior: refit the galaxy prior from the
    cached Q1 brackets — the VIS 2FWHM line, the joint size + colour/SFR
    candidate, then the plots. Nothing is queried, so no login is needed;
    400 until every aperture checkpoint and Rₑ bracket is cached (the
    query job, How this is produced, fills them). The form may name the
    treatment of the colors (:func:`_requested_color_method`)."""
    missing = galaxy_fit_missing(_q1_counts_state(), _q1_radius_state())
    if missing:
        raise Refused(missing)
    return start_job(
        "galaxy distributions: fit the prior from cached Q1 data",
        partial(_fit_from_cache, color_method=_requested_color_method()))


def _fit_from_cache(cap: Any, color_method: dict[str, str]) -> dict[str, Any]:
    cap.tick(0, 3, "fit Q1 VIS 2FWHM straight line")
    fit_q1_galaxy_aperture_counts()
    cap.tick(1, 3, "fit aggregate Sersic R_e, MER FWHM and the color forest")
    joint_fit = _fit_candidate(cap, color_method)
    cap.tick(2, 3, "rebuild galaxy-distribution plots")
    plots = build_galaxy_distributions()
    cap.tick(3, 3, "galaxy prior candidate ready")
    cap.write(
        f"Joint galaxy candidate {str(joint_fit.get('fingerprint'))[:12]}… ready "
        "from the cached Q1 brackets; review the plots before activation\n")
    return {
        "joint_galaxy_fit": _joint_fit_result(joint_fit),
        "plots": {"version": plots["version"]},
    }


@ROUTES.post("/api/galaxy-distributions/build")
def api_build_galaxy_distributions():
    return start_job(
        "galaxy distributions: build plot data", lambda cap: build_galaxy_distributions(cap.tick))


@ROUTES.post("/api/galaxy-distributions/activate")
def api_activate_joint_galaxy():
    def run(cap: Any) -> dict[str, Any]:
        cap.tick(0, 1, "activate galaxy population model")
        result = activate_joint_galaxy_candidate()
        cap.tick(1, 1, "galaxy population model active")
        return _joint_fit_result(result)

    return start_job("galaxy distributions: activate joint galaxy model", run)
