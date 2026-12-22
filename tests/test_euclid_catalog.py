"""Tests for euclid_polish_lab.catalog.client.EuclidCatalog (astroquery mocked)."""
from types import SimpleNamespace

import pytest

from euclid_polish_lab.catalog import ArchiveError, archives, client
from euclid_polish_lab.catalog.catalog_object import CatalogObject
from euclid_polish_lab.catalog.client import EuclidAuthError, EuclidCatalog
from tests._stand_ins import ArchiveJob


class _FakeEuclid:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.logged_in = None

    def login(self, user=None, password=None):
        self.logged_in = (user, password)

    def launch_job_async(self, query):
        return ArchiveJob(self.rows)

    def launch_job(self, query):
        return ArchiveJob(self.rows)


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv("EUCLID_USER", raising=False)
    monkeypatch.delenv("EUCLID_PASSWORD", raising=False)


def test_no_credentials_raises(no_env, monkeypatch):
    monkeypatch.setattr(archives, "euclid", lambda: _FakeEuclid())
    with pytest.raises(EuclidAuthError):
        EuclidCatalog()


def test_explicit_credentials_login(no_env, monkeypatch):
    fake = _FakeEuclid()
    monkeypatch.setattr(archives, "euclid", lambda: fake)
    EuclidCatalog(login="alice", password="pw")
    assert fake.logged_in == ("alice", "pw")


def test_env_credentials_login(monkeypatch):
    monkeypatch.setenv("EUCLID_USER", "bob")
    monkeypatch.setenv("EUCLID_PASSWORD", "secret")
    fake = _FakeEuclid()
    monkeypatch.setattr(archives, "euclid", lambda: fake)
    EuclidCatalog()
    assert fake.logged_in == ("bob", "secret")


def test_login_failure_raises(no_env, monkeypatch):
    class _Boom(_FakeEuclid):
        def login(self, **k):
            raise RuntimeError("bad creds")
    monkeypatch.setattr(archives, "euclid", lambda: _Boom())
    with pytest.raises(EuclidAuthError):
        EuclidCatalog(login="x", password="y")


def test_silently_rejected_astroquery_login_raises(no_env, monkeypatch):
    fake = _FakeEuclid()
    fake._TapPlus__isLoggedIn = False
    monkeypatch.setattr(archives, "euclid", lambda: fake)
    with pytest.raises(EuclidAuthError, match="rejected by the archive"):
        EuclidCatalog(login="x", password="y")


def test_query_bright_stars_returns_objects(monkeypatch):
    rows = [{"right_ascension": 10.0, "declination": -5.0,
             "flux_vis_psf": 500.0, "fluxerr_vis_psf": 5.0},
            {"right_ascension": 11.0, "declination": -4.0,
             "flux_vis_psf": 300.0, "fluxerr_vis_psf": 4.0}]
    monkeypatch.setattr(archives, "euclid", lambda: _FakeEuclid(rows))
    cat = EuclidCatalog.anonymous()
    objs = cat.query_bright_stars(5)
    assert len(objs) == 2
    assert all(isinstance(o, CatalogObject) and o.kind == "star" for o in objs)
    assert objs[0].flux_psf_uJy == 500.0 and objs[0].magnitude is not None


@pytest.mark.parametrize("job", [None, SimpleNamespace(get_results=lambda: None)])
def test_a_star_query_without_an_answer_is_an_error(monkeypatch, job):
    """astroquery prints a server error and returns None; the script then reported 0 stars as a success."""
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job_async=lambda _query: job))
    with pytest.raises(ArchiveError, match="did not answer the star query"):
        EuclidCatalog.anonymous().query_bright_stars(5)


def test_anonymous_needs_no_credentials_and_never_logs_in(no_env, monkeypatch):
    def refuse(**_kwargs):
        raise AssertionError("anonymous() must not log in")
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(login=refuse))
    cat = EuclidCatalog.anonymous()
    assert not cat.is_authenticated and cat.user is None
    assert cat.relogin() is False


def test_fetch_names_the_band_that_failed(monkeypatch):
    monkeypatch.setattr(client, "fetch_cutout_at", lambda **_kwargs: (False, "no coverage"))
    with pytest.raises(ArchiveError, match="band VIS failed: no coverage"):
        EuclidCatalog.anonymous().fetch(ra=1.0, dec=2.0, size=4)
