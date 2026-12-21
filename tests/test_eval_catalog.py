"""Tests for the catalog-based evaluation pipeline.

Covers the generic catalog reader, the local catalog runner (auto-fetch /
early-out), the shared per-object ``reconstruct_cutout_at`` helper (driven with
stubbed download + model so no network / TF weights are needed), and the
``/api/evaluation`` routes including local grouped-analysis jobs.
"""

from __future__ import annotations

import csv as _csv
import json
import os
import time as _time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish_lab.eval import (
    catalog_runner,
    cutout_reconstruction,
    galaxy_catalog,
    grouped_runner,
    lens_catalog,
    synthetic_runner,
)
from euclid_polish_lab.eval import catalog_runner as cr
from euclid_polish_lab.eval.catalog_runner import center_crop
from euclid_polish_lab.eval.eval_catalog import CatalogError, read_eval_catalog
from euclid_polish_lab.eval.grouped_runner import retire_stale_synthetic
from euclid_polish_lab.eval.model_identity import write_model_identity
from euclid_polish_lab.eval.progress import tqdm_progress
from euclid_polish_lab.eval.stamp_geometry import crop_stamp
from euclid_polish_lab.web import euclid_session
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.steps.registry import REGISTRY
from tests._production_fixtures import FakeProductionModel


@pytest.fixture(autouse=True)
def _isolate_galaxy_cache(tmp_path_factory, monkeypatch):
    """Keep grouped-runner tests hermetic against the machine's galaxy cache.

    ``grouped_runner._galaxy_plan`` reads ``galaxy_catalog.default_out_csv``
    (the real data-dir ``galaxies.csv``). If that file exists, it injects real
    ``gal`` rows into every grouped run — forcing a model load / download and
    breaking the lens-reuse tests. Point it at an absent path by default; the
    galaxy-specific tests re-patch it to their own fixture CSV.
    """
    absent = tmp_path_factory.mktemp("nogal") / "galaxies.csv"
    monkeypatch.setattr(galaxy_catalog, "default_out_csv", lambda: str(absent))


# --------------------------------------------------------------------------- #
# Catalog reader
# --------------------------------------------------------------------------- #

def _write_csv(tmp_path, text: str) -> str:
    p = tmp_path / "cat.csv"
    p.write_text(text)
    return str(p)


def _write_sr(folder, value: float, *, side: int = 106, made_at: int | None = 55) -> None:
    """``SR.fits`` as a run leaves it; ``made_at`` is the side of the cutout that the network saw."""
    header = fits.Header()
    if made_at is not None:
        header["CSIZE"] = made_at
    fits.PrimaryHDU(np.full((4, side, side), value, np.float32), header=header).writeto(folder / "SR.fits")


class TestReadEvalCatalog:
    def test_basic_and_aliases(self, tmp_path):
        # Uses the lens-catalog-style headers (id_str / right_ascension /
        # declination) to exercise the alias resolution.
        path = _write_csv(tmp_path,
            "id_str,right_ascension,declination,grade,subset\n"
            "lensA,12.5,-30.1,A,discovery_engine\n"
            "lensB,200.0,5.0,B,gz_euclid\n")
        rows = read_eval_catalog(path)
        assert [r["id"] for r in rows] == ["lensA", "lensB"]
        assert rows[0]["ra"] == 12.5 and rows[0]["dec"] == -30.1
        assert rows[0]["grade"] == "A"
        # Non-canonical columns are preserved under ``extra``.
        assert rows[0]["extra"]["subset"] == "discovery_engine"

    def test_grade_filter_and_max_n(self, tmp_path):
        path = _write_csv(tmp_path,
            "id,ra,dec,grade\n"
            "a,1,1,A\nb,2,2,B\nc,3,3,A\nd,4,4,A\n")
        a_rows = read_eval_catalog(path, grade="A")
        assert [r["id"] for r in a_rows] == ["a", "c", "d"]
        # max_n caps after filtering, in file order.
        assert [r["id"] for r in read_eval_catalog(path, grade="A", max_n=2)] \
            == ["a", "c"]

    def test_missing_required_column_raises(self, tmp_path):
        path = _write_csv(tmp_path, "id,ra\nx,1\n")  # no dec
        with pytest.raises(CatalogError):
            read_eval_catalog(path)

    def test_grade_filter_without_grade_column_raises(self, tmp_path):
        path = _write_csv(tmp_path, "id,ra,dec\nx,1,2\n")
        with pytest.raises(CatalogError):
            read_eval_catalog(path, grade="A")

    def test_bad_coordinate_raises(self, tmp_path):
        path = _write_csv(tmp_path, "id,ra,dec\nx,not_a_number,2\n")
        with pytest.raises(CatalogError):
            read_eval_catalog(path)


# --------------------------------------------------------------------------- #
# Catalog runner (local; auto-fetch + early-out paths, no model needed)
# --------------------------------------------------------------------------- #

class TestRunCatalogEval:
    def test_not_a_fasrc_step(self):
        # Catalog eval runs locally now, not as a FASRC pipeline step.
        with pytest.raises(KeyError):
            REGISTRY.get("eval_catalog")

    def test_autofetch_then_empty_returns_cleanly(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "EVAL_CATALOG_DIR", str(tmp_path / "cat"))
        called = {}

        def fake_fetch(out_csv=None, **k):
            called["out"] = out_csv
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
            with open(out_csv, "w") as f:
                f.write("id,ra,dec\n")          # header only → 0 objects
            return out_csv, 0
        monkeypatch.setattr(lens_catalog, "fetch", fake_fetch)
        logs = []
        res = catalog_runner.run_catalog_eval(
            out_dir=str(tmp_path / "out"), catalog_path=None,
            log=logs.append)
        assert res["n"] == 0 and called["out"].endswith("lenses.csv")

    def test_explicit_missing_catalog_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            catalog_runner.run_catalog_eval(
                out_dir=str(tmp_path / "out"),
                catalog_path=str(tmp_path / "nope.csv"))

    def test_manifest_upsert_preserves_existing_rows(self, tmp_path):
        manifest = tmp_path / "manifest.csv"
        catalog_runner.write_manifest_upsert(str(manifest), [
            {"id": "old", "ra": 1.0, "dec": 2.0, "grade": "A", "ok": True,
             "error": "", "out_subdir": "old", "lr_total_e": 1,
             "sr_total_e": 2, "flux_ratio_sr_over_lr": 2},
        ], catalog_runner.MANIFEST_COLS)
        catalog_runner.write_manifest_upsert(str(manifest), [
            {"id": "new", "ra": 3.0, "dec": 4.0, "grade": "B", "ok": True,
             "error": "", "out_subdir": "new", "lr_total_e": 2,
             "sr_total_e": 2, "flux_ratio_sr_over_lr": 1},
        ], catalog_runner.MANIFEST_COLS)

        rows = read_eval_catalog(str(manifest))
        assert [r["id"] for r in rows] == ["old", "new"]

    def test_manifest_upsert_drop_ids_retires_rows(self, tmp_path):
        manifest = tmp_path / "manifest.csv"
        catalog_runner.write_manifest_upsert(str(manifest), [
            {"id": "keep", "ra": 1.0, "dec": 2.0, "grade": "A", "ok": True,
             "error": "", "out_subdir": "keep", "lr_total_e": 1,
             "sr_total_e": 2, "flux_ratio_sr_over_lr": 2},
            {"id": "stale", "ra": 3.0, "dec": 4.0, "grade": "syn-lens",
             "ok": True, "error": "", "out_subdir": "stale", "lr_total_e": 2,
             "sr_total_e": 2, "flux_ratio_sr_over_lr": 1},
        ], catalog_runner.MANIFEST_COLS)
        catalog_runner.write_manifest_upsert(str(manifest), [
            {"id": "fresh", "ra": 5.0, "dec": 6.0, "grade": "syn-lens",
             "ok": True, "error": "", "out_subdir": "fresh", "lr_total_e": 1,
             "sr_total_e": 1, "flux_ratio_sr_over_lr": 1},
        ], catalog_runner.MANIFEST_COLS, drop_ids={"stale"})

        rows = read_eval_catalog(str(manifest))
        assert [r["id"] for r in rows] == ["keep", "fresh"]


class TestRetireStaleSynthetic:
    """A synthetic regen must retire the previous generation's rows + dirs —
    stamp ids encode the sampling plan, so a plan/naming change strands the
    old ids in the id-keyed upsert forever, as objects without images."""

    def _seed_manifest(self, tmp_path):
        manifest = tmp_path / "manifest.csv"
        rows = [
            {"id": "real_a", "grade": "A", "ok": True, "out_subdir": "real_a"},
            {"id": "syn-lens_0016", "grade": "syn-lens", "ok": True,
             "out_subdir": "syn-lens_0016"},
            {"id": "syn-gal_0034", "grade": "syn-gal", "ok": True,
             "out_subdir": "syn-gal_0034"},
        ]
        catalog_runner.write_manifest_upsert(
            str(manifest), rows, catalog_runner.MANIFEST_COLS)
        for r in rows:
            (tmp_path / r["out_subdir"]).mkdir()
        return manifest

    def test_supersedes_old_generation(self, tmp_path):
        manifest = self._seed_manifest(tmp_path)
        new_rows = [
            {"id": "syn-lens_0001_0", "grade": "syn-lens", "ok": True},
            {"id": "syn-gal_0002_0", "grade": "syn-gal", "ok": True},
        ]
        stale = retire_stale_synthetic(
            str(tmp_path), str(manifest), new_rows, lambda m: None)
        assert stale == {"syn-lens_0016", "syn-gal_0034"}
        assert not (tmp_path / "syn-lens_0016").exists()
        assert not (tmp_path / "syn-gal_0034").exists()
        assert (tmp_path / "real_a").exists()       # non-syn grades untouched

    def test_failed_grade_keeps_previous_stamps(self, tmp_path):
        """No ok rows for a grade (e.g. source catalog missing) → its previous
        stamps survive rather than emptying the group."""

        manifest = self._seed_manifest(tmp_path)
        new_rows = [
            {"id": "syn-lens_0001_0", "grade": "syn-lens", "ok": True},
            {"id": "syn-gal_0002_0", "grade": "syn-gal", "ok": False,
             "error": "boom"},
        ]
        stale = retire_stale_synthetic(
            str(tmp_path), str(manifest), new_rows, lambda m: None)
        assert stale == {"syn-lens_0016"}
        assert (tmp_path / "syn-gal_0034").exists()

    def test_empty_run_is_a_noop(self, tmp_path):
        manifest = self._seed_manifest(tmp_path)
        assert retire_stale_synthetic(
            str(tmp_path), str(manifest), [], lambda m: None) == set()
        assert (tmp_path / "syn-lens_0016").exists()


# --------------------------------------------------------------------------- #
# Shared per-object helper (no network, no TF weights)
# --------------------------------------------------------------------------- #

class TestReconstructCutoutAt:
    def test_writes_outputs_and_metrics(self, tmp_path, monkeypatch):
        h = w = 16

        def fake_fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels):
            data = np.ones((h, w), dtype=np.float32)
            hdr = fits.Header()
            hdr["MAGZERO"] = 30.0
            fits.PrimaryHDU(data, header=hdr).writeto(output_file, overwrite=True)
            return True, None

        monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at", fake_fetch)

        out_dir = str(tmp_path / "obj")
        res = cutout_reconstruction.reconstruct_cutout_at(
            model=FakeProductionModel(), ra=12.3, dec=-4.5, cutout_size_vis_pixels=h,
            out_dir=out_dir, render=False,
        )

        assert os.path.isfile(os.path.join(out_dir, "SR.fits"))
        assert os.path.isfile(os.path.join(out_dir, "original_stack.fits"))
        for band in Config.LR_INPUT_BAND_NAMES:
            assert os.path.isfile(os.path.join(out_dir, f"{band}.fits"))

        # SR FITS carries the provenance + band header.
        with fits.open(res["sr_fits_path"]) as hdul:
            hdr = hdul[0].header
            assert hdr["RA"] == pytest.approx(12.3)
            assert hdr["CSIZE"] == h
            assert "VIS" in hdr["BANDS"]

        # Metrics: flux conservation only (no forward-model residual for real
        # cutouts — the true PSF is unknown). SR is the fake ones(32²) cube, so
        # Σ SR_VIS = 1024; the ratio is self-consistent with the totals.
        m = res["metrics"]
        assert set(m) == {"lr_total_e", "sr_total_e", "flux_ratio_sr_over_lr"}
        assert m["sr_total_e"] == pytest.approx(2 * h * 2 * w)
        assert m["flux_ratio_sr_over_lr"] == pytest.approx(
            m["sr_total_e"] / m["lr_total_e"])
        assert res["png_paths"] == []   # render=False

    def test_reuses_existing_band_fits_without_fetch(self, tmp_path, monkeypatch):
        h = w = 12
        out_dir = str(tmp_path / "obj")
        os.makedirs(out_dir, exist_ok=True)
        for band_name in Config.LR_INPUT_BAND_NAMES:
            band = Config.get_band(band_name)
            data = np.ones((h, w), dtype=np.float32)
            hdr = fits.Header()
            hdr["MAGZERO"] = band.sim_zeropoint_e
            fits.PrimaryHDU(data, header=hdr).writeto(
                os.path.join(out_dir, f"{band_name}.fits"))
            with open(os.path.join(out_dir, f"{band_name}.request.json"), "w") as f:
                json.dump({"ra": 12.3, "dec": -4.5, "cutout_size_vis_pixels": h}, f)

        monkeypatch.setattr(
            cutout_reconstruction, "fetch_cutout_at",
            lambda *a, **k: pytest.fail("cached band FITS should be reused"))


        res = cutout_reconstruction.reconstruct_cutout_at(
            model=FakeProductionModel(), ra=12.3, dec=-4.5, cutout_size_vis_pixels=h,
            out_dir=out_dir, render=False,
        )

        assert os.path.isfile(res["stack_fits_path"])
        assert os.path.isfile(res["sr_fits_path"])



@pytest.fixture
def client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


class TestEvaluationRoutes:
    def test_page_renders(self, client):
        r = client.get("/sky/targets?set=lenses,galaxies")
        assert r.status_code == 200
        assert b'id="root"' in r.data

    def test_runs_api_empty(self, client, tmp_path, monkeypatch):
        # Isolate the shared store to a fresh dir; otherwise this reads whatever
        # data/eval_results happens to hold on the dev machine.
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        r = client.get("/api/evaluation/runs")
        assert r.status_code == 200
        j = r.get_json()
        assert j["run"] == "eval_results"
        assert j["rows"] == []

    def test_runs_api_uses_shared_root(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        os.makedirs(Config.EVAL_RESULTS_DIR, exist_ok=True)
        with open(os.path.join(Config.EVAL_RESULTS_DIR, "manifest.csv"), "w") as f:
            f.write("id,ra,dec,grade,ok,error,out_subdir,flux_ratio_sr_over_lr\n")
            f.write("lensA,1,2,A,True,,lensA,1.02\n")
        r = client.get("/api/evaluation/runs")
        assert r.status_code == 200
        j = r.get_json()
        assert j["run"] == "eval_results"
        assert j["rows"][0]["id"] == "lensA"
        assert j["n_ok"] == 1

    def test_eval_files_download_only_fits(self, client, tmp_path, monkeypatch):
        """``/eval-files`` keeps the jailed per-object FITS download; its
        server-side PNG renderer went with the classic UI (spec §10)."""
        root = tmp_path / "res"
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(root))
        (root / "lensA").mkdir(parents=True)
        fits.PrimaryHDU(np.ones((2, 2), np.float32)).writeto(root / "lensA" / "SR.fits")
        (root / "lensA" / "eye.png").write_bytes(b"\x89PNG")
        (tmp_path / "secret.fits").write_bytes(b"x")

        ok = client.get("/eval-files/lensA/SR.fits")
        assert ok.status_code == 200
        assert ok.mimetype == "application/fits"
        assert "attachment" in ok.headers["Content-Disposition"]
        assert "SR.fits" in ok.headers["Content-Disposition"]

        png = client.get("/eval-files/lensA/eye.png")
        assert png.status_code == 404 and png.get_json()["ok"] is False
        assert client.get("/eval-files/lensA/missing.fits").status_code == 404
        outside = client.get("/eval-files/..%2Fsecret.fits")
        assert outside.status_code in (403, 404)
        assert outside.status_code == 404 or outside.get_json()["ok"] is False
        assert client.get("/eval-files/../secret.fits").status_code in (403, 404)

    def test_run_grouped_spawns_job(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        captured = {}
        monkeypatch.setattr(grouped_runner, "run_grouped_analysis",
                            lambda **k: captured.update(k) or {"n": 0})
        r = client.post("/api/evaluation/run-grouped",
                        data={"run_name": "a1", "n": "3"})
        assert r.status_code == 200 and r.get_json()["job_id"]
        assert captured["out_dir"] == Config.EVAL_RESULTS_DIR
        assert captured["n"] == 3
        assert client.post("/api/evaluation/run-grouped",
                           data={"run_name": "../x"}).status_code == 200

    def test_run_grouped_always_includes_galaxies(self, client, tmp_path, monkeypatch):
        """Real galaxies are a fixed negative control — no UI toggle disables them."""
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        captured = {}
        monkeypatch.setattr(grouped_runner, "run_grouped_analysis",
                            lambda **k: captured.update(k) or {"n": 0})
        # Even a stray galaxies=0 in the form must not turn them off.
        r = client.post("/api/evaluation/run-grouped",
                        data={"n": "3", "galaxies": "0"})
        assert r.status_code == 200
        assert captured["include_galaxies"] is True
        captured.clear()
        r = client.post("/api/evaluation/run-grouped", data={"n": "3"})
        assert r.status_code == 200
        assert captured["include_galaxies"] is True

    def test_query_galaxies_requires_login(self, client, monkeypatch):
        """The standalone galaxy step needs an authenticated session; without
        one it returns 400 rather than silently doing nothing."""
        monkeypatch.setattr(euclid_session, "catalog", lambda: None)
        r = client.post("/api/evaluation/query-galaxies", data={"n_galaxies": "5"})
        assert r.status_code == 400
        assert "log in" in r.get_json()["error"].lower()

    def test_query_galaxies_spawns_job_with_session(self, client, tmp_path, monkeypatch):
        """When logged in, the step spawns a job that runs galaxy_catalog.build
        with the WebUI's session client and this step's own n_galaxies."""

        sentinel = FakeProductionModel()
        monkeypatch.setattr(euclid_session, "catalog", lambda: sentinel)
        lenses = tmp_path / "lenses.csv"
        lenses.write_text("id,ra,dec,grade\nL1,10.0,-5.0,A\n")
        monkeypatch.setattr(catalog_runner, "default_catalog_path",
                            lambda: str(lenses))
        monkeypatch.setattr(galaxy_catalog, "default_out_csv",
                            lambda: str(tmp_path / "galaxies.csv"))
        captured = {}

        def fake_build(out_csv=None, *, n_galaxies, lens_catalog_path,
                       client=None, log=None, **kw):
            captured.update(n_galaxies=n_galaxies, client=client,
                            lens=lens_catalog_path)
            return out_csv, n_galaxies

        monkeypatch.setattr(galaxy_catalog, "build", fake_build)
        r = client.post("/api/evaluation/query-galaxies", data={"n_galaxies": "9"})
        assert r.status_code == 200 and r.get_json()["job_id"]
        # The build runs in a background thread; give it a moment to land.
        for _ in range(100):
            if captured:
                break
            _time.sleep(0.02)
        assert captured["n_galaxies"] == 9
        assert captured["client"] is sentinel
        assert captured["lens"] == str(lenses)

    def test_transformation_404_then_renders(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        run = Config.EVAL_RESULTS_DIR
        os.makedirs(run, exist_ok=True)
        assert client.get("/api/evaluation/transformation").status_code == 404
        assert client.get("/api/evaluation/transformation?run=../e").status_code == 400
        with open(os.path.join(run, "manifest.csv"), "w") as f:
            f.write("id,ra,dec,grade,ok,error,out_subdir,lr_total_e,sr_total_e,"
                    "flux_ratio_sr_over_lr,psnr_lr_hr,psnr_sr_hr\n")
            for g in ("A", "B", "C"):
                f.write(f"{g}1,1,2,{g},True,,{g}1,1e6,1e6,1.0,,\n")
            f.write("s1,,,syn-gal,True,,s1,1e6,1e6,0.9,80,95\n")
            f.write("s2,,,syn-lens,True,,s2,1e6,1e6,0.95,82,99\n")
        r = client.get("/api/evaluation/transformation")
        assert r.status_code == 200 and r.mimetype == "image/png"
        assert os.path.isfile(os.path.join(run, "transformation_summary.png"))

    def test_rerender_drops_cached_pngs(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        obj = os.path.join(Config.EVAL_RESULTS_DIR, "run1", "lensA")
        os.makedirs(obj, exist_ok=True)
        with open(os.path.join(obj, "eye.png"), "wb") as f:
            f.write(b"stale")
        r = client.post("/api/evaluation/rerender", data={"run": "run1"})
        assert r.status_code == 200 and r.get_json()["removed"] == 1
        assert not os.path.isfile(os.path.join(obj, "eye.png"))

    def test_rerender_rejects_traversal(self, client):
        assert client.post("/api/evaluation/rerender",
                           data={"run": "../etc"}).status_code == 400


    def test_fetch_catalog_endpoint(self, client, monkeypatch):
        # Stub the (network) fetch so the route is exercised offline.

        monkeypatch.setattr(
            lens_catalog, "fetch",
            lambda *a, **k: (os.path.join(Config.EVAL_CATALOG_DIR,
                                          "lens_catalog", "lenses.csv"), 309))
        r = client.post("/api/evaluation/fetch-catalog")
        assert r.status_code == 200
        j = r.get_json()
        assert j["ok"] and j["rows"] == 309
        assert j["rel"].endswith("lenses.csv")

    def test_fetch_catalog_endpoint_reports_failure(self, client, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("zenodo down")
        monkeypatch.setattr(lens_catalog, "fetch", boom)
        r = client.post("/api/evaluation/fetch-catalog")
        assert r.status_code == 502
        assert "zenodo down" in r.get_json()["error"]

    def test_runs_api_reads_manifest(self, client, tmp_path, monkeypatch):
        # Redirect the results dir to a tmp tree so we don't touch real data/.
        monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path / "res"))
        # Lay down a fake shared manifest and confirm it surfaces.
        run_dir = Config.EVAL_RESULTS_DIR
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "manifest.csv"), "w") as f:
            f.write("id,ra,dec,grade,ok,error,out_subdir,flux_ratio_sr_over_lr\n")
            f.write("lensA,1,2,A,True,,lensA,1.02\n")
        r = client.get("/api/evaluation/runs")
        assert r.status_code == 200
        rows = r.get_json()["rows"]
        assert rows and rows[0]["id"] == "lensA"


class TestLensCatalogModule:
    def test_normalize_grade_filter(self, tmp_path):
        raw = tmp_path / "raw.csv"
        raw.write_text(
            "subset,id_str,right_ascension,declination,grade\n"
            "discovery_engine,a,1.0,2.0,A\n"
            "gz_euclid,b,3.0,4.0,B\n"
            "discovery_engine,c,5.0,6.0,A\n")
        out = str(tmp_path / "lenses.csv")
        n = lens_catalog.normalize(str(raw), out, grade="A")
        assert n == 2
        rows = read_eval_catalog(out)
        assert [r["id"] for r in rows] == ["a", "c"]
        assert rows[0]["extra"]["subset"] == "discovery_engine"

    def test_fetch_uses_source_without_network(self, tmp_path):
        # source= short-circuits the download, so this never touches the net.

        raw = tmp_path / "raw.csv"
        raw.write_text(
            "subset,id_str,right_ascension,declination,grade\n"
            "discovery_engine,a,1.0,2.0,A\n")
        out = str(tmp_path / "out.csv")
        got, n = lens_catalog.fetch(out, source=str(raw))
        assert got == out and n == 1


class TestSyntheticCutouts:
    def test_grouped_reuses_existing_lens_outputs_without_model_load(
            self, tmp_path, monkeypatch):
        catalog = tmp_path / "lenses.csv"
        catalog.write_text(
            "id,ra,dec,grade\n"
            "a0,1.0,2.0,A\n"
            "b0,3.0,4.0,B\n"
            "c0,5.0,6.0,C\n")
        out = tmp_path / "run"
        for oid in ("a0", "b0", "c0"):
            d = out / oid
            d.mkdir(parents=True)
            # Above the canonical 53²/106² so enforce_object_sizes crops, not drops.
            stack = np.ones((4, 64, 64), dtype=np.float32)
            fits.PrimaryHDU(stack).writeto(d / "original_stack.fits")
            _write_sr(d, 2.0, side=128, made_at=64)
            write_model_identity(str(d), FakeProductionModel().identity)

        monkeypatch.setattr(grouped_runner, "load_production_model",
                            lambda *a, **k: pytest.fail("model should not load"))
        monkeypatch.setattr(catalog_runner, "eval_catalog_object",
                            lambda *a, **k: pytest.fail("lens should be reused"))
        monkeypatch.setattr(grouped_runner, "current_eval_identity", lambda _base: FakeProductionModel().identity)

        logs = []
        res = grouped_runner.run_grouped_analysis(
            str(out), n=1, catalog_path=str(catalog), include_synthetic=False,
            cutout_size=64, log=logs.append)

        assert res["n_ok"] == 3
        # Existence is checked before download: each present object logs a skip,
        # never a "freshly-downloaded" line.
        assert sum("skipping download" in m for m in logs) == 3
        assert not any("freshly-downloaded" in m for m in logs)
        rows = read_eval_catalog(str(out / "manifest.csv"))
        assert [r["id"] for r in rows] == ["a0", "b0", "c0"]
        # Reused FITS are held at the canonical eval geometry.
        with fits.open(out / "a0" / "original_stack.fits") as h:
            assert h[0].data.shape == (4, 53, 53)
        with fits.open(out / "a0" / "SR.fits") as h:
            assert h[0].data.shape == (4, 106, 106)

    def test_crop_stamp_hr_and_lr(self):
        hr = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
        stamp = crop_stamp(hr, cx=128.0, cy=100.0, m=64)
        assert stamp.shape == (64, 64)
        # center (cx,cy) maps to rows [cy-32:cy+32], cols [cx-32:cx+32]
        assert stamp[0, 0] == hr[68, 96]
        lr = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
        lstamp = crop_stamp(lr, cx=64.0, cy=50.0, m=32)
        assert lstamp.shape == (32, 32)

    def test_grouped_skips_synthetic_without_records(self, tmp_path, monkeypatch):
        # No validation records → synthetic raises internally; the grouped run
        # must still finish and write a (possibly empty) manifest. The catalog
        # is empty, so there's no lens network work.
        monkeypatch.setattr(synthetic_runner, "default_records_dir",
                            lambda: None)
        catalog = tmp_path / "lenses.csv"
        catalog.write_text("id,ra,dec,grade\n")
        out = str(tmp_path / "run")
        res = grouped_runner.run_grouped_analysis(
            out, n=1, catalog_path=str(catalog), include_synthetic=True, log=lambda m: None)
        assert res["groups"] == {}
        assert res["manifest"] is None or os.path.isfile(res["manifest"])

class TestCenterCropAndReuse:
    def test_center_crop_plane_and_cube(self):
        plane = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
        c = center_crop(plane, 63)
        assert c.shape == (63, 63)
        # centered: top-left pixel at offset (256-63)//2 = 96
        assert c[0, 0] == plane[96, 96]
        cube = np.zeros((4, 256, 256), dtype=np.float32)
        assert center_crop(cube, 63).shape == (4, 63, 63)
        # no-op when already small enough
        small = np.zeros((10, 10), dtype=np.float32)
        assert center_crop(small, 63).shape == (10, 10)

    def test_enforce_object_sizes_crops_then_drops(self, tmp_path):
        # Oversized LR/SR/HR are center-cropped to the canonical geometry.
        d = tmp_path / "ok"
        d.mkdir()
        fits.PrimaryHDU(np.ones((4, 64, 64), np.float32)).writeto(
            d / "original_stack.fits")
        fits.PrimaryHDU(np.ones((4, 128, 128), np.float32)).writeto(d / "SR.fits")
        fits.PrimaryHDU(np.ones((4, 200, 200), np.float32)).writeto(d / "HR.fits")
        assert cr.enforce_object_sizes(str(d)) is True
        with fits.open(d / "original_stack.fits") as h:
            assert h[0].data.shape == (4, cr.EVAL_LR_SIZE, cr.EVAL_LR_SIZE)
        for name in ("SR.fits", "HR.fits"):
            with fits.open(d / name) as h:
                assert h[0].data.shape == (4, cr.EVAL_HR_SIZE, cr.EVAL_HR_SIZE)
        # Already exact → second pass is a no-op that still validates True.
        assert cr.enforce_object_sizes(str(d)) is True

        # An SR smaller than the target → drop (False); no file is modified.
        small = tmp_path / "small"
        small.mkdir()
        fits.PrimaryHDU(
            np.ones((4, cr.EVAL_LR_SIZE, cr.EVAL_LR_SIZE), np.float32)).writeto(
            small / "original_stack.fits")
        fits.PrimaryHDU(np.ones((4, 64, 64), np.float32)).writeto(small / "SR.fits")
        assert cr.enforce_object_sizes(str(small)) is False
        with fits.open(small / "SR.fits") as h:
            assert h[0].data.shape == (4, 64, 64)

    def test_reuse_catalog_object_log_distinguishes_cache_from_download(self, tmp_path):
        d = cr.object_output_dir(str(tmp_path), "obj1")
        os.makedirs(d)
        fits.PrimaryHDU(np.ones((4, 53, 53), np.float32)).writeto(
            os.path.join(d, "original_stack.fits"))
        fits.PrimaryHDU(np.ones((4, 106, 106), np.float32)).writeto(
            os.path.join(d, "SR.fits"))
        obj = {"id": "obj1", "ra": 1.0, "dec": 2.0}
        cached, fresh = [], []
        cr.reuse_catalog_object(obj, str(tmp_path), from_cache=True, log=cached.append)
        cr.reuse_catalog_object(obj, str(tmp_path), from_cache=False, log=fresh.append)
        assert any("reusing existing" in m for m in cached)
        assert any("freshly-downloaded" in m for m in fresh)
        assert not any("reusing existing" in m for m in fresh)

    def test_seed_object_from_cache(self, tmp_path):
        src = tmp_path / "cache"
        out = tmp_path / "run"
        sd = catalog_runner.object_output_dir(str(src), "x0")
        os.makedirs(sd)
        fits.PrimaryHDU(np.ones((4, 8, 8), np.float32)).writeto(
            os.path.join(sd, "original_stack.fits"))
        fits.PrimaryHDU(np.ones((4, 16, 16), np.float32)).writeto(
            os.path.join(sd, "SR.fits"))
        assert catalog_runner.seed_object_from_cache(str(src), str(out), "x0")
        assert catalog_runner.can_reuse_eval_object(
            catalog_runner.object_output_dir(str(out), "x0"))
        # already present → no re-copy
        assert not catalog_runner.seed_object_from_cache(str(src), str(out), "x0")

    def test_grouped_seeds_and_crops_from_source_without_download(
            self, tmp_path, monkeypatch):
        """A fresh out_dir reuses cached cutouts from lens_source_dir, crops them
        to the canonical eval geometry, and never loads the model or downloads."""

        catalog = tmp_path / "lenses.csv"
        catalog.write_text("id,ra,dec,grade\na0,1.0,2.0,A\n")
        source = tmp_path / "cache"
        sd = source / "a0"
        sd.mkdir(parents=True)
        fits.PrimaryHDU(np.ones((4, 256, 256), np.float32)).writeto(
            sd / "original_stack.fits")
        _write_sr(sd, 1.0, side=512, made_at=256)
        write_model_identity(str(sd), FakeProductionModel().identity)

        monkeypatch.setattr(grouped_runner, "load_production_model",
                            lambda *a, **k: pytest.fail("model should not load"))
        monkeypatch.setattr(catalog_runner, "eval_catalog_object",
                            lambda *a, **k: pytest.fail("should not download"))
        monkeypatch.setattr(grouped_runner, "current_eval_identity", lambda _base: FakeProductionModel().identity)

        out = tmp_path / "run"
        res = grouped_runner.run_grouped_analysis(
            str(out), n=1, catalog_path=str(catalog), include_synthetic=False,
            cutout_size=256, lens_source_dir=str(source), log=lambda m: None)

        assert res["n_ok"] == 1
        # Seeded cutouts are center-cropped to the canonical 53² LR / 106² SR.
        with fits.open(out / "a0" / "original_stack.fits") as h:
            assert h[0].data.shape == (4, 53, 53)
        with fits.open(out / "a0" / "SR.fits") as h:
            assert h[0].data.shape == (4, 106, 106)
        # source cache stays untouched at full size
        with fits.open(source / "a0" / "original_stack.fits") as h:
            assert h[0].data.shape == (4, 256, 256)

    def test_grouped_replaces_a_stale_object_by_the_current_one_of_the_source(self, tmp_path, monkeypatch):
        """After a change of the production model, a run repeated from an updated source needs no model."""
        catalog = tmp_path / "lenses.csv"
        catalog.write_text("id,ra,dec,grade\na0,1.0,2.0,A\n")
        current = FakeProductionModel().identity
        for folder, value, identity in (("cache", 2.0, current),
                                        ("run", 1.0, {**current, "combiner_fingerprint": "old"})):
            obj_dir = tmp_path / folder / "a0"
            obj_dir.mkdir(parents=True)
            fits.PrimaryHDU(np.ones((4, 53, 53), np.float32)).writeto(obj_dir / "original_stack.fits")
            _write_sr(obj_dir, value)
            write_model_identity(str(obj_dir), identity)
        (tmp_path / "run" / "a0" / "mean.fits").write_text("a plane of the stale SR")
        monkeypatch.setattr(grouped_runner, "load_production_model",
                            lambda *a, **k: pytest.fail("model should not load"))
        monkeypatch.setattr(grouped_runner, "current_eval_identity", lambda _base: current)

        res = grouped_runner.run_grouped_analysis(
            str(tmp_path / "run"), n=1, catalog_path=str(catalog), include_synthetic=False,
            include_galaxies=False, lens_source_dir=str(tmp_path / "cache"), log=lambda m: None)

        assert res["n_ok"] == 1
        assert fits.getdata(tmp_path / "run" / "a0" / "SR.fits").max() == 2.0
        assert not (tmp_path / "run" / "a0" / "mean.fits").exists()

    @pytest.mark.parametrize("made_at", [256, None])
    def test_grouped_repeats_an_object_that_was_made_at_another_cutout_size(self, tmp_path, monkeypatch, made_at):
        """The borders of a cutout change the SR, so one of another or an unknown size is not the one asked for."""
        catalog = tmp_path / "lenses.csv"
        catalog.write_text("id,ra,dec,grade\na0,1.0,2.0,A\n")
        model = FakeProductionModel()
        for folder in ("cache", "run"):
            obj_dir = tmp_path / folder / "a0"
            obj_dir.mkdir(parents=True)
            fits.PrimaryHDU(np.ones((4, 53, 53), np.float32)).writeto(obj_dir / "original_stack.fits")
            _write_sr(obj_dir, 1.0, made_at=made_at)
            write_model_identity(str(obj_dir), model.identity)
        sizes = []
        monkeypatch.setattr(catalog_runner, "reconstruct_cutout_at",
                            lambda _model, _ra, _dec, size, *_a, **_k: sizes.append(size) or 1 / 0)
        res = grouped_runner.run_grouped_analysis(
            str(tmp_path / "run"), n=1, catalog_path=str(catalog), include_synthetic=False, model=model,
            include_galaxies=False, lens_source_dir=str(tmp_path / "cache"), log=lambda m: None)
        assert sizes == [55] and res["n_ok"] == 0

    def test_catalog_run_repeats_an_object_that_was_made_at_another_cutout_size(self, tmp_path, monkeypatch):
        catalog = tmp_path / "lenses.csv"
        catalog.write_text("id,ra,dec,grade\na0,1.0,2.0,A\n")
        model = FakeProductionModel()
        obj_dir = tmp_path / "run" / "a0"
        obj_dir.mkdir(parents=True)
        fits.PrimaryHDU(np.ones((4, 53, 53), np.float32)).writeto(obj_dir / "original_stack.fits")
        _write_sr(obj_dir, 1.0, made_at=55)
        write_model_identity(str(obj_dir), model.identity)
        sizes = []
        monkeypatch.setattr(catalog_runner, "reconstruct_cutout_at",
                            lambda _model, _ra, _dec, size, *_a, **_k: sizes.append(size) or 1 / 0)
        for size in (55, 256):
            catalog_runner.run_catalog_eval(out_dir=str(tmp_path / "run"), catalog_path=str(catalog),
                                            cutout_size=size, model=model, log=lambda m: None)
        assert sizes == [256]

    def test_a_second_catalog_run_leaves_the_images_and_the_totals_as_they_are(self, tmp_path, monkeypatch):
        catalog = tmp_path / "lenses.csv"
        catalog.write_text("id,ra,dec,grade\na0,1.0,2.0,A\n")
        model = FakeProductionModel()
        lr = np.arange(4 * 64 * 64, dtype=np.float32).reshape(4, 64, 64)

        def reconstruct(_model, _ra, _dec, size, out_dir, **_kw):
            os.makedirs(out_dir)
            fits.PrimaryHDU(lr).writeto(os.path.join(out_dir, "original_stack.fits"))
            _write_sr(Path(out_dir), 2.0, side=2 * size, made_at=size)
            lr_sum, sr_sum = float(np.sum(lr[0])), 2.0 * (2 * size) ** 2
            return {"metrics": {"lr_total_e": lr_sum, "sr_total_e": sr_sum,
                                "flux_ratio_sr_over_lr": sr_sum / lr_sum}}

        monkeypatch.setattr(catalog_runner, "reconstruct_cutout_at", reconstruct)
        out = tmp_path / "run"
        seen = []
        for loaded in (model, model, None):
            monkeypatch.setattr(catalog_runner, "current_eval_identity", lambda _base: model.identity)
            catalog_runner.run_catalog_eval(out_dir=str(out), catalog_path=str(catalog), cutout_size=64,
                                            model=loaded, log=lambda m: None)
            seen.append([(out / "a0" / "original_stack.fits").read_bytes(),
                         (out / "a0" / "SR.fits").read_bytes(), (out / "manifest.csv").read_text()])
        assert seen[1] == seen[0] and seen[2] == seen[0]

    def test_tqdm_progress_callback_runs(self):
        cb = tqdm_progress("t")
        cb(0, 3, "a")
        cb(1, 3, "b")
        cb(3, 3, "done")         # closes the bar without raising

def test_run_catalog_eval_accepts_preloaded_model(tmp_path, monkeypatch):
    """When a model is passed in, load_production_model is NOT called and the
    supplied model object is threaded to eval_catalog_object."""

    # A catalog with one object that is NOT cached (forces needs_model path).
    cat = tmp_path / "cat.csv"
    cat.write_text("id,ra,dec,grade\nobj1,10.0,-5.0,A\n")

    def _boom(*a, **k):
        raise AssertionError("load_production_model must NOT be called when model= is supplied")
    monkeypatch.setattr(catalog_runner, "load_production_model", _boom)

    seen = {}

    def _fake_eval_object(model, obj, out_dir, **kwargs):
        seen["model"] = model
        rec = dict.fromkeys(catalog_runner.MANIFEST_COLS, "")
        rec.update({"id": obj["id"], "ra": obj["ra"], "dec": obj["dec"],
                    "grade": obj.get("grade", ""), "ok": True,
                    "out_subdir": obj["id"]})
        return rec
    monkeypatch.setattr(catalog_runner, "eval_catalog_object", _fake_eval_object)

    sentinel = FakeProductionModel()
    result = catalog_runner.run_catalog_eval(
        out_dir=str(tmp_path / "out"), catalog_path=str(cat), model=sentinel)
    assert seen["model"] is sentinel
    assert result["n_ok"] >= 1


def test_run_grouped_accepts_preloaded_model(tmp_path, monkeypatch):
    """A supplied model= skips load_production_model and threads through to eval_catalog_object."""

    def _boom(*a, **k):
        raise AssertionError("load_production_model must NOT be called when model= supplied")
    monkeypatch.setattr(grouped_runner, "load_production_model", _boom)

    seen = {}

    def _fake_eval_object(model, obj, out_dir, **kwargs):
        seen["model"] = model
        rec = dict.fromkeys(catalog_runner.MANIFEST_COLS, "")
        rec.update({"id": obj["id"], "ra": obj["ra"], "dec": obj["dec"],
                    "grade": obj.get("grade", ""), "ok": True,
                    "out_subdir": obj["id"]})
        return rec
    monkeypatch.setattr(catalog_runner, "eval_catalog_object", _fake_eval_object)

    # enforce_object_sizes must pass (True) so reuse_catalog_object is called.
    monkeypatch.setattr(catalog_runner, "enforce_object_sizes",
                        lambda obj_dir, **kw: True)

    def _fake_reuse(obj, out_dir, *, grade=None, from_cache=True, log=None):
        rec = dict.fromkeys(catalog_runner.MANIFEST_COLS, "")
        rec.update({"id": obj["id"], "ra": obj["ra"], "dec": obj["dec"],
                    "grade": grade or obj.get("grade", ""), "ok": True,
                    "out_subdir": obj["id"]})
        return rec
    monkeypatch.setattr(catalog_runner, "reuse_catalog_object", _fake_reuse)

    # A tiny lens catalog with one un-cached grade-A object; no synthetic/galaxies.
    cat = tmp_path / "lenses.csv"
    cat.write_text("id,ra,dec,grade\nlensA,10.0,-5.0,A\n")

    sentinel = FakeProductionModel()
    result = grouped_runner.run_grouped_analysis(
        str(tmp_path / "out"), 0, catalog_path=str(cat),
        include_synthetic=False, include_galaxies=False, model=sentinel,
        log=lambda m: None)
    assert seen["model"] is sentinel
    assert result["n_ok"] >= 1


def test_galaxy_plan_reads_all_cached(monkeypatch, tmp_path):
    """Cache-only: _galaxy_plan reads every row of the galaxies.csv the
    standalone Query-galaxies step wrote — it never queries the archive."""

    gal_csv = tmp_path / "galaxies.csv"
    with open(gal_csv, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["id", "ra", "dec", "grade"])
        for i in range(7):
            w.writerow([f"gal_{i}", 10.0 + i * 1e-3, -5.0, "gal"])
    monkeypatch.setattr(galaxy_catalog, "default_out_csv", lambda: str(gal_csv))
    # build() must never be reached on the grouped (cache-only) path.
    monkeypatch.setattr(galaxy_catalog, "build",
                        lambda *a, **k: pytest.fail("grouped run must not query"))
    rows = grouped_runner._galaxy_plan(lambda m: None)
    assert len(rows) == 7 and all(r["grade"] == "gal" for r in rows)
    # The grouped run caps the cache at the balanced 3N target.
    capped = grouped_runner._galaxy_plan(lambda m: None, max_n=3)
    assert len(capped) == 3


def test_galaxy_plan_empty_when_no_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(galaxy_catalog, "default_out_csv",
                        lambda: str(tmp_path / "absent.csv"))
    msgs = []
    rows = grouped_runner._galaxy_plan(msgs.append)
    assert rows == []                              # galaxies must not kill A/B/C
    assert any("Query-galaxies" in m for m in msgs)   # actionable hint logged


def test_grouped_downloads_padded_size(monkeypatch, tmp_path):
    """Real cutouts are requested a few px larger than the canonical LR side, so
    the Euclid cutout service's round-down never drops them below EVAL_LR_SIZE."""
    cat = tmp_path / "lenses.csv"
    cat.write_text("id,ra,dec,grade\na0,1.0,2.0,A\n")
    seen = {}

    def fake_eval(model, obj, out_dir, *, cutout_size, **kw):
        seen["cutout_size"] = cutout_size
        return {"ok": False, "error": "stub"}      # not produced → harmless drop

    monkeypatch.setattr(catalog_runner, "eval_catalog_object", fake_eval)
    monkeypatch.setattr(grouped_runner, "load_production_model", lambda *a, **k: object())
    grouped_runner.run_grouped_analysis(
        str(tmp_path / "out"), n=1, catalog_path=str(cat),
        include_synthetic=False, include_galaxies=False, log=lambda m: None)
    assert seen["cutout_size"] == grouped_runner.EVAL_LR_SIZE + grouped_runner.DOWNLOAD_PAD
