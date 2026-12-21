"""The routes that save the Euclid and TNG credentials on the cluster and tell whether they are there."""

from __future__ import annotations

import pytest

from euclid_polish_lab.web import euclid_session
from euclid_polish_lab.web import remote as web_remote
from euclid_polish_lab.web.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_euclid_auth_save_writes_remote_credentials(client, monkeypatch):
    """Saving Euclid credentials writes ~/.euclid_credentials on FASRC through
    ``write_text`` (password on stdin, never in a command), owner-only.
    Nothing is stored on the laptop."""
    captured = {}

    class _CapSSH:
        def is_connected(self): return True

        def run(self, cmd, timeout=60):
            raise AssertionError(f"credentials must not go through run(): {cmd!r}")

        def write_text(self, remote_path, content, *, executable=False, private=False,
                       timeout=60):
            captured.update(path=remote_path, content=content, private=private)
            return (0, "", "")

    monkeypatch.setattr(web_remote.STATE, "ssh", _CapSSH())
    r = client.post("/euclid-auth/save",
                    data={"euclid_user": "alice", "euclid_password": "s3cr3t!$x"})
    assert r.status_code == 200 and r.get_json()["ok"] is True
    assert captured == {"path": "~/.euclid_credentials", "content": "alice\ns3cr3t!$x\n",
                        "private": True}


def test_euclid_auth_save_rejects_blank(client, monkeypatch):
    class _OkSSH:
        def is_connected(self): return True
        def run(self, cmd, timeout=60): return (0, "", "")

    monkeypatch.setattr(web_remote.STATE, "ssh", _OkSSH())
    r = client.post("/euclid-auth/save",
                    data={"euclid_user": "", "euclid_password": "x"})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_euclid_auth_status_reports_presence(client, monkeypatch):
    class _PresentSSH:
        def is_connected(self): return True
        def run(self, cmd, timeout=60): return (0, "alice\n", "")

    monkeypatch.setattr(web_remote.STATE, "ssh", _PresentSSH())
    r = client.get("/euclid-auth/status")
    assert r.status_code == 200
    body = r.get_json()
    assert body["present"] is True and body["user"] == "alice"


def test_local_euclid_login_is_reachable_without_fasrc(client, monkeypatch):
    """The laptop-side archive session must not be gated on FASRC SSH."""

    class _Down:
        def is_connected(self): return False

    seen = {}

    def fake_login(user, password):
        seen["credentials"] = (user, password)

    monkeypatch.setattr(web_remote.STATE, "ssh", _Down())
    monkeypatch.setattr(euclid_session, "login", fake_login)
    monkeypatch.setattr(euclid_session, "current_user", lambda: "alice")

    r = client.post(
        "/auth/login",
        data={"username": "alice", "password": "opaque password"},
    )

    assert r.status_code == 200
    assert r.get_json() == {"ok": True, "user": "alice"}
    assert seen["credentials"] == ("alice", "opaque password")


def test_tng_auth_save_writes_remote_token(client, monkeypatch):
    """Saving the TNG token writes ~/.tng_api_key on FASRC through
    ``write_text`` (token on stdin, never in a command), owner-only. Nothing
    is stored locally."""
    captured = {}

    class _CapSSH:
        def is_connected(self): return True

        def run(self, cmd, timeout=60):
            raise AssertionError(f"the token must not go through run(): {cmd!r}")

        def write_text(self, remote_path, content, *, executable=False, private=False,
                       timeout=60):
            captured.update(path=remote_path, content=content, private=private)
            return (0, "", "")

    monkeypatch.setattr(web_remote.STATE, "ssh", _CapSSH())
    r = client.post("/tng-auth/save", data={"tng_token": "abc123DEADBEEF"})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True and d["chars"] == len("abc123DEADBEEF")
    assert captured == {"path": "~/.tng_api_key", "content": "abc123DEADBEEF\n",
                        "private": True}
    # The token must never reach the response payload.
    assert "abc123DEADBEEF" not in r.get_data(as_text=True)


def test_tng_auth_save_rejects_blank(client, monkeypatch):
    class _OkSSH:
        def is_connected(self): return True
        def run(self, cmd, timeout=60): return (0, "", "")

    monkeypatch.setattr(web_remote.STATE, "ssh", _OkSSH())
    r = client.post("/tng-auth/save", data={"tng_token": "   "})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_tng_auth_save_requires_connection(client, monkeypatch):
    """No FASRC connection → the request is refused and NOTHING is written.

    The route is marked ``@requires_fasrc``, so the per-route gate answers
    503 ``fasrc_offline`` before the handler runs; the endpoint's own
    ``is_connected`` guard is belt-and-suspenders behind it. Either way the
    token must never be written — the stub's ``run`` raises if touched."""

    class _Down:
        def is_connected(self): return False

        def run(self, cmd, timeout=60):
            raise AssertionError("must not run without a connection")

    monkeypatch.setattr(web_remote.STATE, "ssh", _Down())
    r = client.post("/tng-auth/save", data={"tng_token": "x"})
    # Refused — never a successful save (no write happened: the stub would
    # have raised).
    assert r.status_code == 503
    assert r.get_json()["code"] == "fasrc_offline"


def test_tng_auth_status_reports_presence_without_leaking_token(client, monkeypatch):
    class _PresentSSH:
        def is_connected(self): return True
        def run(self, cmd, timeout=60): return (0, "39\n", "")   # wc -c output

    monkeypatch.setattr(web_remote.STATE, "ssh", _PresentSSH())
    r = client.get("/tng-auth/status")
    assert r.status_code == 200
    body = r.get_json()
    assert body["present"] is True and body["chars"] == 39
    assert "token" not in body and "tng_token" not in body
