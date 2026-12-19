"""Cross-band parallelism in ``scripts/download_all_bands.py``.

Exercises ``run_bands`` — the dispatcher that either downloads bands one at a
time (with a TAP re-login between them) or several at once through a thread
pool — with the actual per-band download mocked out, so no network/SSH is
touched — and ``main``'s unauthenticated fallback.
"""

from __future__ import annotations

import argparse
import importlib
import threading

import pytest

from euclid_polish.config import Config

dab = importlib.import_module("scripts.download_all_bands")


class _FakeReporter:
    """Records reporter calls; thread-safe set_step (parallel path hits it)."""

    def __init__(self):
        self.stages = []
        self.steps = []
        self.warnings = []
        self._lock = threading.Lock()

    def set_stage(self, msg):
        with self._lock:
            self.stages.append(msg)

    def set_step(self, cur, tot, lbl=""):
        with self._lock:
            self.steps.append((cur, tot, lbl))

    def warn(self, msg):
        with self._lock:
            self.warnings.append(msg)

    def error(self, msg):
        with self._lock:
            self.warnings.append(msg)


def _ok(band):
    return {"downloaded": 3, "valid": 3, "corrupted": 0, "failed": 0, "band": band}


def _fake_one_band_recorder(seen, lock):
    def fake(band_name, *, eclient, output_dir, vis_pixels, workers, arcsec,
             progress_cb, show_progress, retry_failed=False):
        with lock:
            seen.append((band_name, show_progress))
        # Drive the progress callback so the combined-bar aggregation runs.
        progress_cb(workers, workers, "done")
        return _ok(band_name)
    return fake


BANDS = ["VIS", "Y_E", "J_E", "H_E"]


def test_parallel_runs_all_bands(monkeypatch):
    seen, lock = [], threading.Lock()
    monkeypatch.setattr(dab, "_download_one_band",
                        _fake_one_band_recorder(seen, lock))
    rep = _FakeReporter()
    summary = dab.run_bands(
        BANDS, eclient=object(), output_dir="x", vis_pixels=255, workers=8, arcsec=25.5,
        reporter=rep, band_workers=4, logged_in=True)

    assert set(summary) == set(BANDS)
    assert {b for b, _ in seen} == set(BANDS)
    # Parallel path turns tqdm off (combined bar instead).
    assert all(show is False for _, show in seen)
    # Final step bar pegged to n_bands/n_bands.
    assert rep.steps[-1] == (len(BANDS), len(BANDS), "done")


class _FakeEclient:
    """Counts ``relogin`` calls (the between-band TAP-session refresh)."""

    def __init__(self):
        self.relogins = 0

    def relogin(self):
        self.relogins += 1
        return True


def test_parallel_relogin_not_called_per_band(monkeypatch):
    # In parallel mode the per-band re-login loop must NOT run (the initial
    # login + the downloader's own session-refresh retry cover it).
    eclient = _FakeEclient()
    monkeypatch.setattr(dab, "_download_one_band",
                        _fake_one_band_recorder([], threading.Lock()))
    dab.run_bands(BANDS, eclient=eclient, output_dir="x", vis_pixels=255, workers=8, arcsec=25.5,
                  reporter=_FakeReporter(), band_workers=4, logged_in=True)
    assert eclient.relogins == 0


def test_sequential_relogins_between_bands(monkeypatch):
    # band_workers=1 keeps the old path: re-login before every band after the
    # first (i > 0), so a long band can't leave a stale TAP session.
    eclient = _FakeEclient()
    seen, lock = [], threading.Lock()
    monkeypatch.setattr(dab, "_download_one_band",
                        _fake_one_band_recorder(seen, lock))
    rep = _FakeReporter()
    dab.run_bands(["VIS", "Y_E", "J_E"], eclient=eclient, output_dir="x", vis_pixels=255,
                  workers=8, arcsec=25.5, reporter=rep, band_workers=1,
                  logged_in=True)
    assert eclient.relogins == 2                  # before band 2 and band 3
    # Sequential path keeps tqdm on.
    assert all(show is True for _, show in seen)


def test_sequential_no_relogin_when_not_logged_in(monkeypatch):
    eclient = _FakeEclient()
    monkeypatch.setattr(dab, "_download_one_band",
                        _fake_one_band_recorder([], threading.Lock()))
    dab.run_bands(["VIS", "Y_E"], eclient=eclient, output_dir="x", vis_pixels=255, workers=8,
                  arcsec=25.5, reporter=_FakeReporter(), band_workers=1,
                  logged_in=False)
    assert eclient.relogins == 0


def test_band_workers_clamped_to_band_count(monkeypatch):
    # Asking for more band-workers than bands must not error; behaves parallel.
    seen, lock = [], threading.Lock()
    monkeypatch.setattr(dab, "_download_one_band",
                        _fake_one_band_recorder(seen, lock))
    summary = dab.run_bands(["VIS", "Y_E"], eclient=object(), output_dir="x", vis_pixels=255,
                            workers=4, arcsec=25.5, reporter=_FakeReporter(),
                            band_workers=99, logged_in=True)
    assert set(summary) == {"VIS", "Y_E"}
    assert all(show is False for _, show in seen)


def test_one_band_failing_does_not_sink_the_rest(monkeypatch):
    def fake(band_name, **k):
        if band_name == "J_E":
            raise RuntimeError("server 500")
        return _ok(band_name)
    monkeypatch.setattr(dab, "_download_one_band", fake)
    rep = _FakeReporter()
    summary = dab.run_bands(BANDS, eclient=object(), output_dir="x", vis_pixels=255, workers=8,
                            arcsec=25.5, reporter=rep, band_workers=4,
                            logged_in=True)
    assert set(summary) == set(BANDS)
    assert summary["J_E"] == {"downloaded": 0, "valid": 0, "corrupted": 0, "failed": 0,
                              "error": "RuntimeError: server 500"}
    assert summary["VIS"]["downloaded"] == 3
    assert rep.warnings == ["J_E: band download failed: RuntimeError: server 500"]


def test_retry_failed_forwarded_to_each_band(monkeypatch):
    seen = []

    def fake(band_name, *, retry_failed, **k):
        seen.append((band_name, retry_failed))
        return _ok(band_name)
    monkeypatch.setattr(dab, "_download_one_band", fake)

    # Parallel mode.
    dab.run_bands(BANDS, eclient=object(), output_dir="x", vis_pixels=255, workers=8, arcsec=25.5,
                  reporter=_FakeReporter(), band_workers=4, logged_in=True,
                  retry_failed=True)
    assert all(rf is True for _, rf in seen)

    # Sequential mode (default retry_failed=False when omitted).
    seen.clear()
    dab.run_bands(["VIS"], eclient=object(), output_dir="x", vis_pixels=255, workers=8, arcsec=25.5,
                  reporter=_FakeReporter(), band_workers=1, logged_in=True)
    assert seen == [("VIS", False)]


def test_warns_on_corrupted_or_failed(monkeypatch):
    def fake(band_name, **k):
        if band_name == "H_E":
            return {"downloaded": 1, "valid": 0, "corrupted": 2, "failed": 1}
        return _ok(band_name)
    monkeypatch.setattr(dab, "_download_one_band", fake)
    rep = _FakeReporter()
    dab.run_bands(BANDS, eclient=_FakeEclient(), output_dir="x", vis_pixels=255,
                  workers=8, arcsec=25.5, reporter=rep, band_workers=1, logged_in=True)
    assert any("H_E" in w and "corrupted=2" in w for w in rep.warnings)


@pytest.mark.parametrize("band_workers", [1, 4])
def test_an_unanswered_archive_query_is_a_warning(monkeypatch, band_workers):
    """The client reports a query without an answer as an ``error`` entry, and changes no flag."""
    def fake(band_name, **k):
        return {**_ok(band_name), **({"error": "mosaic lookup failed: timeout"} if band_name == "Y_E" else {})}
    monkeypatch.setattr(dab, "_download_one_band", fake)
    rep = _FakeReporter()
    dab.run_bands(BANDS, eclient=_FakeEclient(), output_dir="x", vis_pixels=255, workers=8,
                  arcsec=25.5, reporter=rep, band_workers=band_workers, logged_in=True)
    assert rep.warnings == ["Y_E: band download failed: mosaic lookup failed: timeout"]


def test_unauthenticated_warning_points_at_the_credentials_card(monkeypatch, tmp_path, capsys):
    """Without archive credentials the run continues public-only and the
    warning names where the credentials are set (System › Connections)."""
    (tmp_path / Config.CATALOG_FILE).write_text("id,ra,dec,magnitude\n")
    rep = _FakeReporter()

    class _NoLogin:
        def __init__(self):
            raise dab.EuclidAuthError("no credentials")

        @classmethod
        def anonymous(cls):
            return object.__new__(cls)

    monkeypatch.setattr(dab, "parse_args", lambda: argparse.Namespace(
        output_dir=str(tmp_path), vis_pixels=255, workers=1, band_workers=1,
        bands="VIS", retry_failed=False))
    monkeypatch.setattr(dab.Reporter, "from_env", staticmethod(lambda: rep))
    monkeypatch.setattr(dab, "_ensure_euclid_env", lambda: None)
    monkeypatch.setattr(dab, "EuclidCatalog", _NoLogin)
    monkeypatch.setattr(dab, "run_bands", lambda *a, **k: {
        "VIS": {"downloaded": 0, "valid": 0, "corrupted": 0, "error": "mosaic lookup failed: timeout"}})
    monkeypatch.setattr(dab, "validate_all_cutouts", lambda *a, **k: {
        "checked": 0, "unopenable": 0, "valid_all_bands": 0, "n_bands": 1})

    assert dab.main() == 0
    (warning,) = [w for w in rep.warnings if "not authenticated" in w]
    assert "System › Connections" in warning
    assert "Cutouts page" not in warning
    assert "VIS: not downloaded: mosaic lookup failed: timeout" in capsys.readouterr().out
