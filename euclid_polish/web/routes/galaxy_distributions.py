"""Routes for the galaxy distributions and prior (Synthetic › Galaxies)."""

import io

from flask import abort, jsonify, request, send_file

from euclid_polish.population.calibration.galaxy_fit import fit_euclid_joint_galaxy_candidate
from euclid_polish.population.census.collect import refresh_cached_euclid_population_multi
from euclid_polish.population.survey.galaxy_counts import (
    fit_q1_galaxy_aperture_counts,
    query_q1_galaxy_aperture_counts,
    read_q1_galaxy_aperture_counts,
)
from euclid_polish.population.survey.galaxy_sizes import (
    Q1_GALAXY_RADIUS_TOTAL_QUERIES,
    query_q1_galaxy_radius_statistics,
    read_q1_galaxy_radius_statistics,
)
from euclid_polish.web import errors, euclid_session
from euclid_polish.web.helpers.galaxy_distributions import (
    build_galaxy_distributions,
    read_galaxy_distributions,
    read_joint_pair,
)
from euclid_polish.web.helpers.population_calibration import (
    activate_joint_galaxy_candidate,
    joint_galaxy_state,
    joint_galaxy_state_summary,
)
from euclid_polish.web.helpers.population_comparison import availability
from euclid_polish.web.helpers.publication_figures import (
    render_galaxy_distribution_plate,
    render_population_atlas,
)
from euclid_polish.web.jobs import REGISTRY


def _q1_counts_state():
    try:
        return read_q1_galaxy_aperture_counts()
    except ValueError:
        return None


def _q1_radius_state():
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


def _include_training_requested() -> bool:
    return request.args.get("include_training", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def register(app):
    # The Figures › Plates tab shows these reasons verbatim.
    errors.json_errors_for(app, "/view/")

    @app.route("/view/galaxy-distribution-plate")
    def view_galaxy_distribution_plate():
        """Download the four-panel galaxy population diagnostic."""
        output_format = (request.args.get("format") or "png").strip().lower()
        if output_format not in {"png", "pdf", "svg"}:
            abort(400, description="format must be png, pdf or svg")
        try:
            dpi = int(request.args.get("dpi", "300"))
            figure = render_galaxy_distribution_plate(
                read_galaxy_distributions(
                    include_training=_include_training_requested(),
                ),
                output_format=output_format,
                dpi=dpi,
            )
        except (TypeError, ValueError) as exc:
            abort(400, description=f"could not render the galaxy plate: {exc}")
        mimetype = {
            "png": "image/png", "pdf": "application/pdf",
            "svg": "image/svg+xml",
        }[output_format]
        inline = request.args.get("inline", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        return send_file(
            io.BytesIO(figure), mimetype=mimetype,
            as_attachment=not inline,
            download_name=(
                f"euclidpolish_galaxy_distributions_2x2.{output_format}"
            ),
            max_age=0,
        )

    @app.route("/view/population-atlas")
    def view_population_atlas():
        """Download the reviewed Euclid brightness-radius fit."""
        output_format = (request.args.get("format") or "png").strip().lower()
        if output_format not in {"png", "pdf", "svg"}:
            abort(400, description="format must be png, pdf or svg")
        candidate = joint_galaxy_state().get("candidate")
        if not candidate:
            abort(404, description=(
                "no joint galaxy-population candidate — fit one on Synthetic › Galaxies"))
        try:
            dpi = int(request.args.get("dpi", "300"))
            payload = render_population_atlas(
                candidate, output_format=output_format, dpi=dpi,
            )
        except (TypeError, ValueError) as exc:
            abort(400, description=f"could not render the population atlas: {exc}")
        mimetype = {
            "png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml",
        }[output_format]
        inline = request.args.get("inline", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        return send_file(
            io.BytesIO(payload), mimetype=mimetype, as_attachment=not inline,
            download_name=f"euclidpolish_population_atlas.{output_format}",
            max_age=0,
        )

    @app.get("/api/galaxy-distributions")
    def api_galaxy_distributions():
        return jsonify({
            **read_galaxy_distributions(
                include_training=_include_training_requested(),
            ),
            "availability": availability(),
            "authenticated": euclid_session.is_authenticated(),
            "q1_counts": _q1_counts_state(),
            "q1_radius": _q1_radius_state(),
            "calibration": joint_galaxy_state_summary(),
        })

    @app.get("/api/galaxy-distributions/joint-pair")
    def api_galaxy_joint_pair():
        try:
            return jsonify(read_joint_pair(
                request.args.get("x", ""), request.args.get("y", ""),
            ))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.post("/api/galaxy-distributions/query-q1-counts")
    def api_query_q1_galaxy_counts():
        catalog = euclid_session.catalog()
        if catalog is None:
            return jsonify({
                "ok": False,
                "error": "Log in to the Euclid archive (System › Connections) first.",
            }), 400

        def run(cap):
            # This action owns only galaxy-selected aggregate queries.  Star
            # counts and colours have a separate action on Synthetic › Stars.
            aperture_total = 560
            radius_total = Q1_GALAXY_RADIUS_TOTAL_QUERIES
            fit_steps = 3
            grand_total = aperture_total + radius_total + fit_steps

            def stage(offset, size):
                def report(done, total, label):
                    fraction = 0.0 if total <= 0 else min(max(done / total, 0.0), 1.0)
                    cap.tick(offset + int(round(size * fraction)), grand_total, label)
                return report

            result = query_q1_galaxy_aperture_counts(
                relogin=catalog.relogin,
                progress=stage(0, aperture_total),
            )
            radii = query_q1_galaxy_radius_statistics(
                relogin=catalog.relogin,
                progress=stage(aperture_total, radius_total),
            )
            fit_offset = aperture_total + radius_total
            cap.tick(fit_offset, grand_total, "fit Q1 VIS 2FWHM straight line")
            brightness_fit = fit_q1_galaxy_aperture_counts()
            cap.tick(
                fit_offset + 1,
                grand_total,
                "fit aggregate Sersic R_e and MER FWHM relations",
            )
            joint_fit = fit_euclid_joint_galaxy_candidate()
            cap.tick(fit_offset + 2, grand_total, "rebuild galaxy-distribution plots")
            plots = build_galaxy_distributions()
            cap.tick(grand_total, grand_total, "MER + PHZ galaxy population ready")
            cap.write(
                f"Q1 MER + PHZ galaxy brightness ready from "
                f"VIS {result['bright']:.1f} to {result['faint']:.1f}: "
                f"{result['completed_queries']}/"
                f"{result['total_queries']} aperture-bin checkpoints over "
                f"{result['footprint_area_deg2']:.1f} deg²\n"
            )
            cap.write(
                f"Q1 aggregate Sersic R_e + MER FWHM statistics: "
                f"{radii['completed_queries']}/{radii['total_queries']} "
                "grouped queries; no object rows or random field sampling\n"
            )
            cap.write(
                f"Joint galaxy candidate {joint_fit['fingerprint'][:12]}… ready; "
                "review the plots before activation\n"
            )
            return {
                "galaxy_counts": result,
                "galaxy_radius": radii,
                "brightness_fit": brightness_fit,
                # Keep the multi-megabyte forest out of the job ledger.
                "joint_galaxy_fit": {
                    "fingerprint": joint_fit.get("fingerprint"),
                    "version": joint_fit.get("version"),
                    "surface_density_arcmin2": (
                        (joint_fit.get("generation") or {})
                        .get("surface_density_arcmin2")
                    ),
                },
                "plots": {"version": plots["version"]},
            }

        return jsonify({
            "ok": True,
            "job_id": REGISTRY.spawn(
                label="galaxy distributions: MER + PHZ queries and fits",
                target=run,
            ),
        })

    @app.post("/api/galaxy-distributions/refresh-population-cones")
    def api_refresh_population_cones():
        """Re-query the saved 24-cone population footprint (schema refresh)."""
        catalog = euclid_session.catalog()
        if catalog is None:
            return jsonify({
                "ok": False,
                "error": "Log in to the Euclid archive (System › Connections) first.",
            }), 400

        def run(cap):
            meta = refresh_cached_euclid_population_multi(
                progress=lambda done, total, label: cap.tick(
                    done, total, label,
                ),
                relogin=catalog.relogin,
            )
            cap.write(
                f"population cache v{meta['catalog_version']}: "
                f"{meta['rows']} rows over {meta['cone_count']} cones "
                f"({meta['area_arcmin2']:.0f} arcmin²)\n"
            )
            return {
                "catalog_version": meta["catalog_version"],
                "rows": meta["rows"],
                "cone_count": meta["cone_count"],
            }

        return jsonify({
            "ok": True,
            "job_id": REGISTRY.spawn(
                label="galaxy distributions: re-query population cones",
                target=run,
            ),
        })

    @app.post("/api/galaxy-distributions/fit-q1-counts")
    def api_fit_q1_galaxy_counts():
        counts = _q1_counts_state()
        if counts is None:
            return jsonify({
                "ok": False,
                "error": "Query and cache Q1 MER + PHZ aperture counts first.",
            }), 400
        fit_ready = bool(counts.get("fit_ready")) or any(
            int(aperture.get("queried_bins") or len(aperture.get("bins", [])))
            >= 4
            for aperture in counts.get("apertures", {}).values()
        )
        if not fit_ready:
            return jsonify({
                "ok": False,
                "error": (
                    "Cache at least four Q1 magnitude bins per aperture "
                    "before fitting. Zero-count bins are allowed."
                ),
            }), 400

        def run(cap):
            cap.tick(0, 1, "fit cached Q1 aperture-count curves")
            result = fit_q1_galaxy_aperture_counts()
            cap.tick(1, 1, "Q1 aperture-count curves fitted")
            cap.write(
                f"fitted {len(result['apertures'])} Q1 aperture curves; "
                "no object catalogue was used\n"
            )
            return result

        return jsonify({
            "ok": True,
            "job_id": REGISTRY.spawn(
                label="galaxy distributions: fit cached Q1 aperture counts",
                target=run,
            ),
        })

    @app.post("/api/galaxy-distributions/fit")
    def api_fit_galaxy_prior():
        """Synthetic › Galaxies › Prior: refit the galaxy prior from the
        cached Q1 brackets — the VIS 2FWHM line, the joint size + colour/SFR
        candidate, then the plots. Nothing is queried, so no login is needed;
        400 until every aperture checkpoint and Rₑ bracket is cached (the
        query job, How this is produced, fills them)."""
        missing = galaxy_fit_missing(_q1_counts_state(), _q1_radius_state())
        if missing:
            return jsonify({"ok": False, "error": missing}), 400

        def run(cap):
            cap.tick(0, 3, "fit Q1 VIS 2FWHM straight line")
            fit_q1_galaxy_aperture_counts()
            cap.tick(1, 3, "fit aggregate Sersic R_e, MER FWHM and the colour forest")
            joint_fit = fit_euclid_joint_galaxy_candidate()
            cap.tick(2, 3, "rebuild galaxy-distribution plots")
            plots = build_galaxy_distributions()
            cap.tick(3, 3, "galaxy prior candidate ready")
            cap.write(
                f"Joint galaxy candidate {str(joint_fit.get('fingerprint'))[:12]}… ready "
                "from the cached Q1 brackets; review the plots before activation\n"
            )
            return {
                "joint_galaxy_fit": {
                    "fingerprint": joint_fit.get("fingerprint"),
                    "version": joint_fit.get("version"),
                    "surface_density_arcmin2": (
                        (joint_fit.get("generation") or {}).get("surface_density_arcmin2")
                    ),
                },
                "plots": {"version": plots["version"]},
            }

        return jsonify({
            "ok": True,
            "job_id": REGISTRY.spawn(
                label="galaxy distributions: fit the prior from cached Q1 data",
                target=run,
            ),
        })

    @app.post("/api/galaxy-distributions/build")
    def api_build_galaxy_distributions():
        def run(cap):
            return build_galaxy_distributions(lambda done, total, label: cap.tick(done, total, label))

        return jsonify(
            {
                "ok": True,
                "job_id": REGISTRY.spawn(
                    label="galaxy distributions: build plot data",
                    target=run,
                ),
            }
        )

    @app.post("/api/galaxy-distributions/activate")
    def api_activate_joint_galaxy():
        def run(cap):
            cap.tick(0, 1, "activate galaxy population model")
            result = activate_joint_galaxy_candidate()
            cap.tick(1, 1, "galaxy population model active")
            return {
                "fingerprint": result["fingerprint"],
                "version": result["version"],
                "surface_density_arcmin2": (
                    result["generation"]["surface_density_arcmin2"]
                ),
            }

        return jsonify({
            "ok": True,
            "job_id": REGISTRY.spawn(
                label="galaxy distributions: activate joint galaxy model",
                target=run,
            ),
        })
