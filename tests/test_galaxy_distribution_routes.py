"""The routes of Synthetic > Galaxies and the jobs that they start."""

from __future__ import annotations

import pytest
from flask import Flask

from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.jobs import REGISTRY
from euclid_polish_lab.web.routes import galaxy_distributions as routes


def test_status_route_returns_plot_payload(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(
        routes,
        "read_galaxy_distributions",
        lambda **_kwargs: {"version": 1, "stale": False, "parameters": {}},
    )
    monkeypatch.setattr(routes, "availability", lambda: {"synthetic": {}})
    monkeypatch.setattr(routes, "_q1_counts_state", lambda: None)
    monkeypatch.setattr(
        routes.euclid_session,
        "is_authenticated",
        lambda: True,
    )
    routes.register(app)

    response = app.test_client().get("/api/galaxy-distributions")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["stale"] is False
    assert payload["authenticated"] is True
    assert payload["availability"] == {"synthetic": {}}
    assert "q1_stars" not in payload
    assert "stellar_colors" not in payload


def test_the_calibration_text_is_served_in_american_spelling(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(routes, "read_galaxy_distributions", lambda **_kwargs: {})
    monkeypatch.setattr(routes, "availability", dict)
    monkeypatch.setattr(routes, "_q1_counts_state", lambda: None)
    monkeypatch.setattr(routes, "_q1_radius_state", lambda: None)
    monkeypatch.setattr(routes.euclid_session, "is_authenticated", lambda: False)
    stored = {"active": {"provenance": {"colors": "neighbourhood colours", "path": "/data/catalogue.json"}}}
    monkeypatch.setattr(routes, "joint_galaxy_state_summary", lambda: stored)
    routes.register(app)

    calibration = app.test_client().get("/api/galaxy-distributions").get_json()["calibration"]

    assert calibration["active"]["provenance"] == {"colors": "neighborhood colors", "path": "/data/catalogue.json"}


def test_galaxy_distribution_plate_route_serves_inline_svg(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(
        routes, "read_galaxy_distributions", lambda **_kwargs: {"version": 17},
    )
    monkeypatch.setattr(
        routes,
        "render_galaxy_distribution_plate",
        lambda payload, **kwargs: b"<svg>fixture</svg>",
    )
    routes.register(app)

    response = app.test_client().get(
        "/view/galaxy-distribution-plate?format=svg&inline=1",
    )

    assert response.status_code == 200
    assert response.mimetype == "image/svg+xml"
    assert response.get_data().startswith(b"<svg>")
    assert "attachment" not in response.headers.get("Content-Disposition", "")


def test_recover_phz_route_is_removed():
    app = Flask(__name__)
    routes.register(app)

    response = app.test_client().post("/api/galaxy-distributions/recover-phz")

    assert response.status_code == 404


def test_q1_galaxy_query_requires_login(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(routes.euclid_session, "catalog", lambda: None)
    routes.register(app)

    response = app.test_client().post(
        "/api/galaxy-distributions/query-q1-counts"
    )

    assert response.status_code == 400
    error = response.get_json()["error"]
    # The archive login lives on System › Connections (there is no Catalog page).
    assert "Log in to the Euclid archive" in error
    assert "System › Connections" in error and "Catalog page" not in error


def test_population_cone_refresh_requires_login(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(routes.euclid_session, "catalog", lambda: None)
    routes.register(app)

    response = app.test_client().post(
        "/api/galaxy-distributions/refresh-population-cones"
    )

    assert response.status_code == 400
    error = response.get_json()["error"]
    assert "System › Connections" in error and "Catalog page" not in error


def test_query_mer_phz_runs_only_galaxy_brackets_and_fits(monkeypatch):
    app = Flask(__name__)
    events = []

    class Catalog:
        @staticmethod
        def relogin():
            return True

    class Capture:
        def tick(self, *_args):
            pass

        def write(self, _message):
            pass

    monkeypatch.setattr(routes.euclid_session, "catalog", lambda: Catalog())
    monkeypatch.setattr(
        routes,
        "query_q1_galaxy_aperture_counts",
        lambda **_kwargs: events.append("galaxy brightness") or {
            "bright": 14.0, "faint": 28.0,
            "completed_queries": 560, "total_queries": 560,
            "footprint_area_deg2": 63.1,
        },
    )
    monkeypatch.setattr(
        routes,
        "query_q1_galaxy_radius_statistics",
        lambda **_kwargs: events.append("galaxy radius") or {
            "completed_queries": 4, "total_queries": 4,
        },
    )
    monkeypatch.setattr(
        routes, "fit_q1_galaxy_aperture_counts",
        lambda: events.append("brightness fit") or {"apertures": {"f2": {}}},
    )
    monkeypatch.setattr(
        routes, "fit_euclid_joint_galaxy_candidate",
        lambda: events.append("joint fit") or {"fingerprint": "a" * 64},
    )
    monkeypatch.setattr(
        routes, "build_galaxy_distributions",
        lambda: events.append("plots") or {"version": 12},
    )

    def spawn(*, label, target):
        events.append(label)
        target(Capture())
        return "all-mer-phz"

    monkeypatch.setattr(REGISTRY, "spawn", spawn)
    routes.register(app)

    response = app.test_client().post(
        "/api/galaxy-distributions/query-q1-counts"
    )

    assert response.status_code == 200
    assert response.get_json()["job_id"] == "all-mer-phz"
    assert events[:5] == [
        "galaxy distributions: MER + PHZ queries and fits",
        "galaxy brightness", "galaxy radius", "brightness fit", "joint fit",
    ]
    assert events[-1] == "plots"


def test_q1_aperture_fit_route_uses_count_cache_not_cones(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(
        routes,
        "_q1_counts_state",
        lambda: {"complete": False, "fit_ready": True},
    )
    monkeypatch.setattr(
        REGISTRY,
        "spawn",
        lambda *args, **kwargs: "q1-aperture-fit-job",
    )
    routes.register(app)

    response = app.test_client().post(
        "/api/galaxy-distributions/fit-q1-counts"
    )

    assert response.status_code == 200
    assert response.get_json()["job_id"] == "q1-aperture-fit-job"


def test_q1_aperture_fit_route_requires_cached_counts(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(routes, "_q1_counts_state", lambda: None)
    routes.register(app)

    response = app.test_client().post(
        "/api/galaxy-distributions/fit-q1-counts"
    )

    assert response.status_code == 400
    assert "Q1 MER + PHZ aperture counts" in response.get_json()["error"]


def test_q1_aperture_fit_route_waits_for_four_queried_bins(monkeypatch):
    app = Flask(__name__)
    monkeypatch.setattr(
        routes,
        "_q1_counts_state",
        lambda: {"apertures": {"f4": {"bins": [{}, {}, {}]}}},
    )
    routes.register(app)

    response = app.test_client().post(
        "/api/galaxy-distributions/fit-q1-counts"
    )

    assert response.status_code == 400
    assert "Zero-count bins are allowed" in response.get_json()["error"]


def _complete_caches(monkeypatch, *, counts=None, radius=None):
    monkeypatch.setattr(routes, "_q1_counts_state", lambda: counts if counts is not None else {
        "complete": True, "completed_queries": 560, "total_queries": 560})
    monkeypatch.setattr(routes, "_q1_radius_state", lambda: radius if radius is not None else {
        "complete": True, "completed_queries": 12, "total_queries": 12})


def test_galaxy_prior_fit_refits_from_the_cached_brackets_without_a_login(monkeypatch):
    """Synthetic › Galaxies › Prior: "Fit galaxy prior from cached data"
    refits the brightness line, the joint size + colour/SFR candidate and the
    plots from the cached Q1 brackets; it never queries the archive, so it
    needs no login."""
    app = Flask(__name__)
    events = []

    class Capture:
        def tick(self, *_args):
            pass

        def write(self, _message):
            pass

    _complete_caches(monkeypatch)
    monkeypatch.setattr(routes.euclid_session, "catalog", lambda: None)
    for name in ("query_q1_galaxy_aperture_counts", "query_q1_galaxy_radius_statistics"):
        monkeypatch.setattr(routes, name, lambda **_kw: pytest.fail("the fit must not query the archive"))
    monkeypatch.setattr(routes, "fit_q1_galaxy_aperture_counts",
                        lambda: events.append("brightness fit") or {"apertures": {"f2": {}}})
    monkeypatch.setattr(routes, "fit_euclid_joint_galaxy_candidate", lambda: events.append("joint fit") or {
        "fingerprint": "b" * 64, "version": 15, "generation": {"surface_density_arcmin2": 151.5}})
    monkeypatch.setattr(routes, "build_galaxy_distributions", lambda: events.append("plots") or {"version": 12})

    result = {}

    def spawn(*, label, target):
        events.append(label)
        result.update(target(Capture()))
        return "galaxy-fit"

    monkeypatch.setattr(REGISTRY, "spawn", spawn)
    routes.register(app)

    response = app.test_client().post("/api/galaxy-distributions/fit")

    assert response.status_code == 200
    assert response.get_json()["job_id"] == "galaxy-fit"
    assert events == ["galaxy distributions: fit the prior from cached Q1 data",
                      "brightness fit", "joint fit", "plots"]
    assert result["joint_galaxy_fit"] == {"fingerprint": "b" * 64, "version": 15,
                                          "surface_density_arcmin2": 151.5}


@pytest.mark.parametrize("counts, radius, needle", [
    ({}, None, "Q1 aperture checkpoints"),
    ({"complete": False, "completed_queries": 400, "total_queries": 560}, None, "400 of 560"),
    (None, {"complete": False, "completed_queries": 3, "total_queries": 12}, "Rₑ brackets"),
])
def test_galaxy_prior_fit_waits_for_complete_caches(monkeypatch, counts, radius, needle):
    app = Flask(__name__)
    _complete_caches(monkeypatch, counts=counts, radius=radius)
    if counts == {}:
        monkeypatch.setattr(routes, "_q1_counts_state", lambda: None)
    monkeypatch.setattr(REGISTRY, "spawn", lambda **_kw: pytest.fail("no job while a cache is incomplete"))
    routes.register(app)

    response = app.test_client().post("/api/galaxy-distributions/fit")

    assert response.status_code == 400
    assert needle in response.get_json()["error"]


def test_galaxy_distribution_page_is_registered_in_spa():
    response = create_app().test_client().get("/synthetic/galaxies")

    assert response.status_code == 200
    assert 'id="root"' in response.get_data(as_text=True)


def test_galaxy_distribution_routes_expose_one_galaxy_query_action():
    """The galaxy page has exactly one MER + PHZ query route and one activate
    route; the retired PHZ-recovery and multi-cone query/fit routes stay gone.

    (pytest pins only this backend contract. How the page renders is not
    tested by pytest; the dropped page-source checks are handed to the
    Synthetic workspace's vitest suite, which absorbed the former Realism
    workspace.)"""
    rules: dict[str, set[str]] = {}
    for rule in create_app().url_map.iter_rules():
        rules.setdefault(rule.rule, set()).update(rule.methods or ())

    assert "POST" in rules["/api/galaxy-distributions/query-q1-counts"]
    assert "POST" in rules["/api/galaxy-distributions/fit"]
    assert "POST" in rules["/api/galaxy-distributions/activate"]
    assert "GET" in rules["/api/galaxy-distributions"]
    for retired in (
        "/api/galaxy-distributions/recover-phz",
        "/api/population-comparison/query-euclid-multi",
        "/api/population-comparison/fit-euclid",
    ):
        assert retired not in rules
