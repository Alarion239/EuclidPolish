"""Code that moved out of the console and the scripts: one object under both names.

Callers and tests patch the console's names, so an old name that became a copy would
silently stop reaching the code.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib import pyplot as plt

import scripts.find_jwst_euclid_overlap as overlap_script
import scripts.flux_conservation as flux_script
import scripts.jwst_resolution as resolution_script
import scripts.plot_flux_conservation as plot_script
from euclid_polish.catalog import jwst_overlap
from euclid_polish.eval import (
    ensemble_diagnostics,
    flux_conservation,
    jwst_tiles,
    mer_photometry,
    power_spectrum,
    real_metrics,
    record_sr,
)
from euclid_polish.image import records, wcs_keywords
from euclid_polish.io import atomic, disk, fits_plane
from euclid_polish.observability import cancel
from euclid_polish.population import active_calibration
from euclid_polish.visualization import presentation_style
from euclid_polish.web import jobs
from euclid_polish.web.helpers import atomic_files as old_atomic
from euclid_polish.web.helpers import (
    experiments,
    jwst_euclid,
    population_calibration,
    publication_figures,
    sky_records,
    viewer_data,
)
from euclid_polish.web.helpers import fits_plane as old_fits_plane
from euclid_polish.web.helpers import real_metrics as old_real_metrics


def test_a_moved_module_is_the_same_module_under_its_old_name():
    assert old_atomic is atomic
    assert old_fits_plane is fits_plane
    assert old_real_metrics is real_metrics


@pytest.mark.parametrize(("old", "old_name", "new", "new_name"), [
    (jobs, "JobCancelled", cancel, "JobCancelled"),
    (experiments, "free_bytes", disk, "free_bytes"),
    (experiments, "DiskSpaceError", disk, "DiskSpaceError"),
    (experiments, "_compact", real_metrics, "compact_metrics"),
    (population_calibration, "active_star", active_calibration, "active_star"),
    (sky_records, "records_fingerprint", records, "records_fingerprint"),
    (sky_records, "sr_path", record_sr, "sr_path"),
    (viewer_data, "celestial_wcs_keywords", wcs_keywords, "celestial_wcs_keywords"),
    (publication_figures, "INK", presentation_style, "INK"),
    (jwst_euclid, "overlap_root", jwst_overlap, "overlap_root"),
    (overlap_script, "discover", jwst_overlap, "discover"),
    (overlap_script, "_write_csv", jwst_overlap, "write_csv"),
    (overlap_script, "_distance_deg", jwst_overlap, "distance_deg"),
    (overlap_script, "_is_direct_imaging", jwst_overlap, "is_direct_imaging"),
    (overlap_script, "_polygon_from_s_region", jwst_overlap, "polygon_from_s_region"),
    (flux_script, "galaxies", mer_photometry, "galaxies"),
    (flux_script, "fetch_catalogue", mer_photometry, "fetch_catalogue"),
    (plot_script, "binned_median", flux_conservation, "binned_median"),
    (plot_script, "isolated", flux_conservation, "isolated"),
    (resolution_script, "_runner", jwst_tiles, "band_runner"),
])
def test_a_moved_name_is_the_same_object_under_its_old_name(old, old_name, new, new_name):
    assert getattr(old, old_name) is getattr(new, new_name)


def test_free_bytes_reads_the_disk_of_a_folder_that_does_not_exist_yet(tmp_path):
    assert disk.free_bytes(tmp_path / "not" / "yet") > 0


def test_discover_reports_each_cone_to_the_log_and_keeps_public_direct_imaging(tmp_path, monkeypatch, capsys):
    tile = {"tile_index": "102", "ra": 10.0, "dec": 20.0}
    region = "POLYGON ICRS 9 19 11 19 11 21 9 21"
    row = {"instrument_name": "NIRCAM/IMAGE", "dataRights": "PUBLIC", "obs_id": "a", "s_region": region,
           "s_ra": 10.0, "s_dec": 20.0}
    monkeypatch.setattr(jwst_overlap, "_load_euclid_tiles", lambda *a, **k: [tile])
    monkeypatch.setattr(jwst_overlap, "mast_rows_for_scope", lambda *a, **k: [
        row, {**row, "obs_id": "b", "instrument_name": "NIRSPEC/MSA"},
        {**row, "obs_id": "c", "dataRights": "EXCLUSIVE_ACCESS"}])
    monkeypatch.setattr(jwst_overlap, "_euclid_exact_matches", lambda *a, **k: [tile])
    lines = []
    rows, _manifest = jwst_overlap.discover(
        cache_dir=tmp_path, radius_deg=0.5, jwst_archive="mast", refresh=False, public_only=True,
        max_cone_deg=3.0, log=lines.append)
    assert [r["jwst_observation_id"] for r in rows] == ["a"]
    assert len(lines) == 1 and lines[0].startswith("[1/1]")
    assert capsys.readouterr().out == ""


def test_overlap_json_keeps_archive_values_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "cache" / "rows.json"
    jwst_overlap.write_json(path, {"b": np.float64(1.5), "a": np.ma.masked, "c": np.arange(2)})
    assert json.loads(path.read_text()) == {"a": None, "b": 1.5, "c": [0, 1]}
    assert os.listdir(path.parent) == ["rows.json"]


def _spectrum_data() -> dict:
    curve = {"theta": [0.05, 0.1, 1.0]}
    curve.update({key: [0.5, None, 0.9] for key in ("T", "T_lo", "T_hi", "r", "r_lo", "r_hi")})
    return {"band_names": ["VIS"], "field_n": 8, "n_fields": 1, "pixel_scale": 0.05, "theta_max": 1.0,
            "lr_scale": 0.1, "bands": {"VIS": {"psf_fwhm": 0.16, "linear": curve, "asinh": curve}}}


def test_drawing_a_figure_leaves_the_pyplot_state_of_the_caller_alone(tmp_path):
    plt.close("all")
    mine = plt.figure()
    rng = np.random.default_rng(0)
    truth = rng.lognormal(3.0, 1.0, (32, 32))
    acc = ensemble_diagnostics.EnsembleDiagnosticsAccumulator()
    members = truth[None] + rng.normal(0.0, 5.0, (4, 32, 32))
    acc.add(truth, members.mean(axis=0), members)
    try:
        assert ensemble_diagnostics.render_std_vs_error(str(tmp_path / "a.png"), acc)
        assert ensemble_diagnostics.render_std_vs_brightness(str(tmp_path / "b.png"), acc)
        assert ensemble_diagnostics.render_calibration(str(tmp_path / "c.png"), acc)
        assert power_spectrum.render_power_spectrum_figure(str(tmp_path / "d.png"), _spectrum_data())
        assert plt.get_fignums() == [mine.number]
    finally:
        plt.close("all")


def test_drawing_a_figure_does_not_choose_the_backend_of_the_process(tmp_path):
    code = ("import json, sys, matplotlib\n"
            "matplotlib.use('svg')\n"
            "from euclid_polish.eval import power_spectrum\n"
            "power_spectrum.render_power_spectrum_figure(sys.argv[1], json.loads(sys.argv[2]))\n"
            "print(matplotlib.get_backend())\n")
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "d.png"), json.dumps(_spectrum_data())],
                          capture_output=True, text=True, check=True)
    assert done.stdout.strip().splitlines()[-1].lower() == "svg"


def test_the_band_runner_names_a_spec_it_cannot_run(monkeypatch):
    monkeypatch.setattr(jwst_tiles.model_catalog, "resolve_spec",
                        lambda spec: SimpleNamespace(available=False, reads=[], reason="no checkpoint"))
    with pytest.raises(ValueError, match="universal:member_001.*no checkpoint"):
        jwst_tiles.band_runner("universal:member_001", "VIS")


def test_the_input_runner_keeps_flux():
    lr = np.zeros((8, 8, 4), np.float32)
    lr[..., 0] = 4.0
    sr = jwst_tiles.band_runner("lr", "VIS")(lr)
    assert sr.shape == (16, 16)
    assert sr.sum() == pytest.approx(lr[..., 0].sum())


def test_noise_sigma_ignores_blank_pixels_and_sources():
    image = np.random.default_rng(0).normal(0.0, 2.0, (300, 300))
    image[:10] = np.nan
    image[100:110, 100:110] = 1e4
    assert jwst_tiles.noise_sigma([image]) == pytest.approx(2.0, rel=0.05)


def test_jwst_images_are_read_from_the_cache_they_were_resampled_to(tmp_path):
    lr = np.ones((4, 4, 4), np.float32)
    np.savez(tmp_path / "t.npz", lr=lr, jwst=np.full((8, 8), 3.0, np.float32), shift=np.array([0.5, -0.5]))
    entry = SimpleNamespace(id="t")
    (found,) = jwst_tiles.jwst_on_sr_grid(str(tmp_path), [entry], "H_E", None).values()
    assert np.array_equal(found[0], lr) and found[1].shape == (8, 8) and found[2] == (0.5, -0.5)


def test_the_catalog_is_fetched_once_and_written_whole(tmp_path, monkeypatch):
    table = mer_photometry.Table({"object_id": [1, 2]})
    queries = []

    class Archive:
        @staticmethod
        def launch_job_async(query):
            queries.append(query)
            return SimpleNamespace(get_results=lambda: table)

    monkeypatch.setattr(mer_photometry, "Euclid", Archive)
    path = tmp_path / "flux" / "mer.fits"
    for _ in range(2):
        assert list(mer_photometry.fetch_catalogue(str(path))["object_id"]) == [1, 2]
    assert len(queries) == 1 and os.listdir(path.parent) == ["mer.fits"]
