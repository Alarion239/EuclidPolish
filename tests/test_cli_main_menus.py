"""Actions of the interactive menu (:mod:`euclid_polish_lab.cli.menu`).

Each test scripts the questionary / ``input()`` answers of one menu action and
fakes every archive, model and subprocess call, so the flows run offline and
fast. They pin the on-disk layouts the CLI reads (per-band cutout dirs, the v2
records), the production model and the forward step's record contract
(``clean_`` untouched, ``hr_`` + ``dirty_`` written with the recorded stars).
"""

from __future__ import annotations

import builtins
import importlib
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.tfio import open_writer, read_images, tfrecord_path
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.psf import PSF
from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter, read_sources
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.catalog import CatalogObject
from euclid_polish_lab.cli.menu import cutouts, psfs, reconstruction, star_catalog, training
from euclid_polish_lab.cli.menu import records as records_menu
from euclid_polish_lab.cli.menu.archive import ArchiveSession
from euclid_polish_lab.cli.menu.prompts import report_failure, run_action
from euclid_polish_lab.psf.psf_extractor import PSFExtractor
from euclid_polish_lab.training.log_plot import default_log_path
from tests._production_fixtures import FakeProductionModel

BANDS = Config.LR_INPUT_BAND_NAMES
HR_SCALE = Config.DEFAULT_PIXEL_SCALE
LR_SCALE = Config.BAND_VIS.pixel_scale_lr_arcsec


def replace(monkeypatch, name, value):
    """Replace a name in every module of the menu that uses it."""
    users = [module for module in list(sys.modules.values())
             if getattr(module, "__name__", "").startswith("euclid_polish_lab.cli.menu.") and name in vars(module)]
    assert users, name
    for module in users:
        monkeypatch.setattr(module, name, value)


class _Ask:
    def __init__(self, value):
        self._value = value

    def ask(self):
        return self._value


class Script:
    """Scripted answers for one menu flow. ``input()`` returns ``""`` (the
    prompt's default) once its answers run out; every questionary prompt and
    its choices are recorded."""

    def __init__(self, monkeypatch, *, inputs=(), selects=(), confirms=(), checkboxes=()):
        self._inputs = list(inputs)
        self._selects = list(selects)
        self._confirms = list(confirms)
        self._checkboxes = list(checkboxes)
        self.prompts: list[str] = []
        self.choices: list[list[dict]] = []
        monkeypatch.setattr(builtins, "input", self._input)
        replace(monkeypatch, "select", self._select)
        replace(monkeypatch, "confirm", self._confirm)
        replace(monkeypatch, "checkbox", self._checkbox)

    def _input(self, prompt=""):
        self.prompts.append(prompt)
        return self._inputs.pop(0) if self._inputs else ""

    def _select(self, message, choices=(), **_kw):
        self.prompts.append(message)
        self.choices.append(list(choices))
        return _Ask(self._selects.pop(0) if self._selects else None)

    def _confirm(self, message, **_kw):
        self.prompts.append(message)
        return _Ask(self._confirms.pop(0) if self._confirms else False)

    def _checkbox(self, message, choices=(), **_kw):
        self.prompts.append(message)
        self.choices.append(list(choices))
        return _Ask(self._checkboxes.pop(0) if self._checkboxes else None)


def _hr(i=0, side=8, value=1.0):
    return Image(data=np.full((side, side, 4), value, np.float32),
                 pixel_scale_arcsec=HR_SCALE, band_names=BANDS, is_clean=True,
                 index=i)


def _lr(i=0, side=4, value=1.0):
    return Image(data=np.full((side, side, 4), value, np.float32),
                 pixel_scale_arcsec=LR_SCALE, band_names=BANDS, is_clean=False,
                 index=i)


def _write_records(records_dir, name, images):
    with open_writer(name, records_dir=str(records_dir)) as w:
        for img in images:
            w.write(img, index=img.index)


def _write_cutout(path, value=1.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = np.arange(256, dtype=np.float32).reshape(16, 16) + value
    fits.PrimaryHDU(data).writeto(path, overwrite=True)


@pytest.fixture
def records(tmp_path, monkeypatch):
    """Point the v2 records at tmp (and the retired v1 dir at an empty one)."""
    v2 = tmp_path / "records_v2"
    v2.mkdir()
    monkeypatch.setattr(Config, "RECORDS_DIR_V2", str(v2))
    monkeypatch.setattr(Config, "RECORDS_DIR", str(tmp_path / "records_v1_empty"))
    return v2


@pytest.fixture
def production(monkeypatch, tmp_path):
    """The production model of the menus, whose SR is 5 e⁻ everywhere, and the folders it was loaded from."""
    model, loads = FakeProductionModel(5.0), []

    def _load(base_dir=None, num_res_blocks=None, *, log=None):
        loads.append(base_dir)
        return model
    replace(monkeypatch, "load_production_model", _load)
    replace(monkeypatch, "default_ensemble_dir", lambda: str(tmp_path / "ensemble"))
    return SimpleNamespace(model=model, loads=loads)


# ---------------------------------------------------------------------------
# Euclid operations: PSF band picker, output size, cutout layout, download
# ---------------------------------------------------------------------------

def test_psf_band_picker_shows_archive_pixel_scale(monkeypatch):
    script = Script(monkeypatch, selects=[None])
    run_action(psfs.extract)
    labels = [c["name"] for c in script.choices[0]]
    assert [c["value"] for c in script.choices[0]] == [b.name for b in Config.BANDS]
    assert all('0.10"/pix' in label for label in labels), labels
    assert not any("0.30" in label for label in labels), labels


def test_extract_psf_bumps_even_output_size_to_odd(tmp_path, monkeypatch, capsys):
    cutouts = tmp_path / "cutouts_vis"
    cutouts.mkdir()
    seen = {}

    class _Spy(PSFExtractor):
        def __init__(self, config=None):
            super().__init__(config)
            seen["config"] = self.config

        def get_cutout_files(self, cutout_dir, cutout_size=None):
            return []
    replace(monkeypatch, "PSFExtractor", _Spy)
    Script(monkeypatch,
           selects=["VIS", str(cutouts), str(tmp_path / "psf")],
           inputs=["64", "", "", "1024"])
    run_action(psfs.extract)
    assert seen["config"].effective_output_size == 1023
    assert "1023" in capsys.readouterr().out


def test_extract_psf_reports_invalid_config_instead_of_crashing(tmp_path, monkeypatch, capsys):
    cutouts = tmp_path / "cutouts_vis"
    cutouts.mkdir()

    def _reject(config=None):
        raise ValueError("Invalid PSFExtractionConfig: boom")
    replace(monkeypatch, "PSFExtractor", _reject)
    Script(monkeypatch, selects=["VIS", str(cutouts), str(tmp_path / "psf")],
           inputs=["64", "", "", "1024"])
    run_action(psfs.extract)
    assert "boom" in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["many", "0"])
def test_extract_psf_rejects_a_bad_star_count(tmp_path, monkeypatch, capsys, answer):
    cutouts = tmp_path / "cutouts_vis"
    cutouts.mkdir()
    replace(monkeypatch, "PSFExtractor",
                        lambda config=None: pytest.fail("no extraction for a bad star count"))
    Script(monkeypatch, selects=["VIS", str(cutouts), str(tmp_path / "psf")],
           inputs=["64", answer])
    run_action(psfs.extract)
    out = capsys.readouterr().out
    assert "✗" in out and "number of stars" in out.lower()


def test_visualize_psf_reads_the_band_psf_file(tmp_path, monkeypatch):
    psf_dir = tmp_path / "euclid_psf"
    yy, xx = np.mgrid[-7:8, -7:8]
    kernel = np.exp(-(xx ** 2 + yy ** 2) / 8.0).astype(np.float32)
    PSF(kernel, pixel_scale=0.05, oversampling=2).save(
        str(psf_dir), filename=Config.get_band("Y_E").psf_fits_filename)
    monkeypatch.setattr(Config, "VIS_PSF_DIR", str(tmp_path / "vis_psf"))
    saved = []

    class _Viz:
        def __init__(self, *a, **k):
            pass

        def add_scale_panel(self, *a, **k):
            pass

        def add_statistics_panel(self, data, info):
            saved.append(float(np.sum(data)))

        def save_figure(self, path):
            saved.append(path)
    replace(monkeypatch, "BaseVisualizer", _Viz)
    Script(monkeypatch, selects=["custom", "Y_E"], inputs=[str(psf_dir)])
    run_action(psfs.visualize)
    assert saved == [pytest.approx(1.0),
                     os.path.join(str(tmp_path / "vis_psf"), "euclid_psf_Y_E.png")]


def test_visualize_psf_explains_a_file_without_a_pixel_scale(tmp_path, monkeypatch, capsys):
    name = Config.get_band("Y_E").psf_fits_filename
    fits.PrimaryHDU(np.ones((15, 15), np.float32)).writeto(tmp_path / name)
    Script(monkeypatch, selects=["custom", "Y_E"], inputs=[str(tmp_path)])
    run_action(psfs.visualize)
    out = capsys.readouterr().out
    assert "✗" in out and "pixel" in out.lower() and "scale" in out.lower()


def _catalog(output_dir, ids):
    objects = [CatalogObject(ra=150.0 + i * 0.01, dec=2.0, id=i, magnitude=18.0)
               for i in ids]
    CatalogObject.write(objects, os.path.join(str(output_dir), Config.CATALOG_FILE))


def _by_id(output_dir):
    return {o.id: o for o in CatalogObject.read(
        os.path.join(str(output_dir), Config.CATALOG_FILE))}


def test_check_integrity_scans_band_dirs_and_flags_that_band(tmp_path, monkeypatch, capsys):
    out = tmp_path / "stars"
    _catalog(out, [1, 2])
    root = out / Config.CUTOUTS_SUBDIR
    _write_cutout(str(root / "VIS" / "star_0002_64.fits"))
    bad = root / "Y_E" / "star_0001_64.fits"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a fits file")
    Script(monkeypatch, selects=[str(out)])
    run_action(cutouts.check_integrity)
    text = capsys.readouterr().out
    assert "Total files:      2" in text
    objs = _by_id(out)
    assert objs[1].is_corrupted(64, band="Y_E")
    assert not objs[1].is_corrupted(64, band="VIS")
    assert not objs[2].is_corrupted(64, band="VIS")


def test_visualize_cutouts_reads_the_band_dir(tmp_path, monkeypatch):
    out = tmp_path / "stars"
    _catalog(out, [1])
    _write_cutout(str(out / Config.CUTOUTS_SUBDIR / "Y_E" / "star_0001_64.fits"))
    monkeypatch.setattr(Config, "VIS_CUTOUTS_DIR", str(tmp_path / "vis_cutouts"))
    saved = []

    class _Viz:
        def __init__(self, *a, **k):
            pass

        def add_scale_panel(self, *a, **k):
            pass

        def add_statistics_panel(self, data, info):
            saved.append(info["stats"])

        def save_figure(self, path):
            saved.append(path)
    replace(monkeypatch, "BaseVisualizer", _Viz)
    Script(monkeypatch, selects=[str(out), "Y_E"], inputs=["1"])
    run_action(cutouts.visualize)
    assert saved and saved[-1] == os.path.join(str(tmp_path / "vis_cutouts"),
                                               "star_0001_Y_E.png")
    assert saved[0]["Band"] == "Y_E"


def test_download_summary_lists_rejected_ids(tmp_path, monkeypatch, capsys):
    out = tmp_path / "stars"
    _catalog(out, [7])

    class _Client:
        def download_cutouts(self, objects, output_dir, cfg, show_progress=True):
            return {"downloaded": 0, "valid": 0, "corrupted": 1, "failed": 0,
                    "rejected_ids": [7], "unmatched_ids": [],
                    "invalid_coordinate_ids": [], "cutout_size": 64, "band": cfg.band, "error": "mosaic lookup failed: timeout"}

    class _Catalog:
        @staticmethod
        def anonymous():
            return _Client()
    replace(monkeypatch, "EuclidCatalog", _Catalog)
    Script(monkeypatch, selects=[str(out)], checkboxes=[["VIS"]],
           inputs=["64", "1"], confirms=[True])
    run_action(lambda: cutouts.download(ArchiveSession()))
    text = capsys.readouterr().out
    assert ("VIS: rejected (failed download/validation or saturated core) "
            "star ids = [7]") in text
    assert "VIS: not downloaded: mosaic lookup failed: timeout" in text


def test_download_refuses_a_size_that_is_no_number(tmp_path, monkeypatch, capsys):
    _catalog(tmp_path, [7])
    Script(monkeypatch, selects=[str(tmp_path)], checkboxes=[["VIS"]], inputs=["wide"])
    run_action(lambda: cutouts.download(ArchiveSession()))
    assert "✗ Invalid cutout size: must be an integer" in capsys.readouterr().out


def test_a_damaged_file_ends_an_action_with_its_reason_only(capsys):
    def load_a_model():
        with report_failure("Reconstruction"):
            raise DamagedFileError("origin.json is not valid JSON. Restore a copy of it")
    run_action(load_a_model)
    printed = capsys.readouterr()
    assert printed.out == "\n✗ origin.json is not valid JSON. Restore a copy of it\n"
    assert "Traceback" not in printed.err


@pytest.mark.parametrize("action", [
    cutouts.check_integrity, cutouts.visualize, lambda: cutouts.download(ArchiveSession()),
    lambda: star_catalog.show_info(ArchiveSession()), lambda: star_catalog.query_region(ArchiveSession()),
    lambda: star_catalog.query_brightest(ArchiveSession()), star_catalog.draw_positions])
def test_escape_at_the_folder_ends_the_action(monkeypatch, capsys, action):
    script = Script(monkeypatch, selects=[None])
    run_action(action)
    assert capsys.readouterr().out == "\n✗ Cancelled\n"
    assert len(script.prompts) == 1


# ---------------------------------------------------------------------------
# Sky generation: the forward step keeps clean_ and writes hr_ + dirty_
# ---------------------------------------------------------------------------

class _FakeForward:
    """``process`` returns an LR (2× rebinned) and the HR target = scene +
    stars, like the real forward model; records the star planes it got."""

    instances: list = []

    def __init__(self, *a, **k):
        self.star_planes = []
        self.config = k.get("config")
        _FakeForward.instances.append(self)

    def process(self, hr, rng=None, *, star_hr_4ch=None, star_positions="nearest_pixel", star_points=None):
        self.star_planes.append(star_hr_4ch)
        data = hr.data + (star_hr_4ch if star_hr_4ch is not None else 0.0)
        lr = data.reshape(data.shape[0] // 2, 2, data.shape[1] // 2, 2, 4).sum(axis=(1, 3))
        return (Image(data=lr.astype(np.float32), pixel_scale_arcsec=LR_SCALE,
                      band_names=BANDS, is_clean=False),
                Image(data=data.astype(np.float32), pixel_scale_arcsec=HR_SCALE,
                      band_names=BANDS, is_clean=True))


def _star(x, y, mag=18.0):
    return {"type": "star", "x_pix": x, "y_pix": y, "mag_vis": mag,
            "mag_y_e": mag, "mag_j_e": mag, "mag_h_e": mag}


def test_convolve_keeps_clean_and_writes_starfull_hr(records, monkeypatch, capsys):
    _write_records(records, "clean_validate", [_hr(0), _hr(1)])
    clean_path = tfrecord_path(str(records), "clean_validate")
    clean_bytes = open(clean_path, "rb").read()
    with SourceCatalogWriter(os.path.join(str(records), "sources_validate.csv")) as w:
        w.add_field(1, {"stars": [_star(3.0, 4.0)]})
    _FakeForward.instances.clear()
    replace(monkeypatch, "ObservationSimulator", _FakeForward)
    replace(monkeypatch, "load_all_band_psf_sets", lambda **k: {})
    replace(monkeypatch, "psf_inventory", lambda **k: {})
    Script(monkeypatch, inputs=["", "n"], confirms=[True])

    run_action(records_menu.convolve)

    assert open(clean_path, "rb").read() == clean_bytes      # never reopened for writing
    hr = read_images(tfrecord_path(str(records), "hr_validate"), num_images=10)
    lr = read_images(tfrecord_path(str(records), "dirty_validate"), num_images=10)
    assert [h.index for h in hr] == [0, 1] and [x.index for x in lr] == [0, 1]
    planes = _FakeForward.instances[0].star_planes
    assert planes[0] is None                                  # field 0 recorded no stars
    assert planes[1][4, 3, 0] > 0                             # field 1's star re-injected
    assert hr[1].data[4, 3, 0] > hr[0].data[4, 3, 0]          # and kept in the HR target
    # The numbers are those of the class defaults, and the text names that recipe.
    assert _FakeForward.instances[0].config == ObservationSimulatorConfig()
    text = capsys.readouterr().out
    assert "Recipe 'legacy'" in text and "Poisson" not in text


def test_generate_records_each_fields_stars(records, tmp_path, monkeypatch):
    catalog = tmp_path / "cosmos.fits"
    catalog.write_bytes(b"x")

    class _Sim:
        def __init__(self, *a, **k):
            pass

        def simulate_field(self, rng):
            return _hr(), {"stars": [_star(2.0, 3.0)]}
    replace(monkeypatch, "CosmosTngPrior", lambda path: [])
    replace(monkeypatch, "active_star", lambda: {"stub": True})
    replace(monkeypatch, "SkySimulator", _Sim)
    replace(monkeypatch, "SkySimulatorConfig", lambda **k: k)
    Script(monkeypatch, inputs=[str(catalog), "2", "0", "0", "", "12"], confirms=[True])

    run_action(records_menu.generate)

    stars = read_sources(os.path.join(str(records), "sources_train.csv"))
    assert sorted(stars) == [0, 1]
    assert stars[1][0]["type"] == "star" and stars[1][0]["x_pix"] == 2.0


# ---------------------------------------------------------------------------
# Training menu
# ---------------------------------------------------------------------------

def _touch_records(records, *names):
    for name in names:
        open(tfrecord_path(str(records), name), "wb").close()


def test_train_summary_lists_every_output_band(records, monkeypatch, capsys, production):
    _touch_records(records, "dirty_train", "hr_train", "clean_train")
    Script(monkeypatch, confirms=[False])
    run_action(training.train)
    out = capsys.readouterr().out
    assert "Output channels: 4 (VIS, Y_E, J_E, H_E)" in out


def test_train_adds_a_model_via_train_ensemble(
        records, tmp_path, monkeypatch, capsys, production):
    _touch_records(records, "dirty_train", "hr_train", "clean_train")
    replace(monkeypatch, "next_member_names",
                        lambda base, k: ["member_07"])
    runs = []
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **k: runs.append(cmd) or
                        subprocess.CompletedProcess(cmd, 0))
    scored = []
    replace(monkeypatch, "evaluate_member_on_records",
                        lambda mdir, rdir: scored.append((mdir, rdir)) or
                        {"subset": "test", "n_scored": 2, "psnr_stretched": 41.25},
                        )
    Script(monkeypatch, inputs=["16", "", "1000", "2", "100"], confirms=[True])

    run_action(training.train)

    ens = str(tmp_path / "ensemble")
    assert len(runs) == 1
    cmd = runs[0]
    assert cmd[0] == sys.executable
    assert cmd[2].endswith(os.path.join("scripts", "train_ensemble.py"))
    args = dict(zip(cmd[3::2], cmd[4::2], strict=True))
    assert args == {"--mode": "add", "--count": "1", "--member-names": "member_07",
                    "--base-dir": ens, "--records-dir": str(records),
                    "--steps": "1000", "--batch-size": "2",
                    "--evaluate-every": "100", "--num-res-blocks": "16"}
    assert scored == [(os.path.join(ens, "member_07"), str(records))]
    assert "41.250 dB" in capsys.readouterr().out

    # The argv is a valid train_ensemble.py add run: one member on recorded pairs
    # under that name and depth.
    train_ensemble = importlib.import_module("scripts.train_ensemble")
    (spec,) = train_ensemble.build_specs(train_ensemble.parse_args(cmd[3:]), ens)
    assert (spec.name, spec.op, spec.target_steps, spec.num_res_blocks) == (
        "member_07", "add", 1000, 16)
    assert not spec.forward_onthefly


def test_train_reports_a_failed_member_run(records, monkeypatch, capsys,
                                           production):
    _touch_records(records, "dirty_train", "hr_train", "clean_train")
    replace(monkeypatch, "next_member_names",
                        lambda base, k: ["member_07"])
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **k: subprocess.CompletedProcess(cmd, 2))
    replace(monkeypatch, "evaluate_member_on_records",
                        lambda *a: pytest.fail("no eval after a failed run"))
    Script(monkeypatch, confirms=[True])
    run_action(training.train)
    assert "exited with status 2" in capsys.readouterr().out


def test_evaluate_scores_production_sr_on_the_starfull_target(
        records, monkeypatch, capsys, production):
    """PSNR of the production SR (5 e⁻ everywhere) against ``hr_`` (6 and 7 e⁻), averaged over fields; ``clean_`` is unused."""
    monkeypatch.setattr(Config, "TARGET_PSF_FWHM_ARCSEC", 0.0)
    _write_records(records, "dirty_test", [_lr(0), _lr(1)])
    _write_records(records, "hr_test", [_hr(0, value=6.0), _hr(1, value=7.0)])
    _write_records(records, "clean_test", [_hr(0, value=1e4), _hr(1, value=1e4)])
    Script(monkeypatch, inputs=["", ""])

    run_action(training.evaluate)

    out = capsys.readouterr().out
    assert production.loads and len(production.model.seen) == 2
    peak, knee = float(Config.PSNR_PEAK_E), float(Config.STRETCH_SCALE_E)
    peak_str = float(Config.PSNR_PEAK_STRETCHED)
    raw = np.mean([10 * np.log10(peak ** 2 / (v - 5.0) ** 2) for v in (6.0, 7.0)])
    stretched = np.mean([
        10 * np.log10(peak_str ** 2 / (np.arcsinh(v / knee) - np.arcsinh(5.0 / knee)) ** 2)
        for v in (6.0, 7.0)])
    assert f"PSNR (raw e⁻):                 {raw:.3f} dB" in out
    assert f"PSNR (stretched, loss-aligned): {stretched:.3f} dB" in out
    assert "test set" in out and "2 fields" in out


def test_reconstruct_from_records_v2_with_production_model(
        records, monkeypatch, production):
    monkeypatch.setattr(Config, "TARGET_PSF_FWHM_ARCSEC", 0.0)
    _write_records(records, "dirty_validate", [_lr(0)])
    _write_records(records, "hr_validate", [_hr(0, value=3.0)])
    rendered = {}

    def _render(lr_images, model, out_dir, *, hr_images=None, **_k):
        rendered.update(lr=lr_images, model=model, hr=hr_images)
        return []
    replace(monkeypatch, "reconstruct_and_render", _render)
    Script(monkeypatch, selects=["tfrecord", "validate"], inputs=["1", ""])

    run_action(reconstruction.reconstruct)

    assert rendered["model"] is production.model
    assert [img.index for img in rendered["lr"]] == [0]
    assert float(rendered["hr"][0].data.mean()) == pytest.approx(3.0)


def test_reconstruct_file_uses_the_production_sr(
        tmp_path, monkeypatch, production):
    lr_path = tmp_path / "lr.npy"
    np.save(lr_path, np.ones((4, 4, 4), np.float32))
    monkeypatch.setattr(Config, "VIS_RECONSTRUCTION_DIR", str(tmp_path / "recon"))
    plotted = {}
    replace(monkeypatch, "plot_reconstruction",
                        lambda lr, sr, **k: plotted.update(lr=lr, sr=sr, **k))
    Script(monkeypatch, selects=["file"], inputs=[str(lr_path), "", "", ""])

    run_action(reconstruction.reconstruct)

    assert plotted["sr"].shape == (8, 8, 4)
    assert float(plotted["sr"].mean()) == pytest.approx(5.0)
    assert plotted["output_path"].startswith(str(tmp_path / "recon"))


def test_fetch_and_superresolve_uses_the_production_model(
        tmp_path, monkeypatch, production):
    fetched = {}
    replace(monkeypatch, "fetch_and_superresolve",
                        lambda **k: fetched.update(k) or ("SR.fits", "SR.png"))
    Script(monkeypatch, inputs=["10", "-5", "8", str(tmp_path / "ens")])

    run_action(lambda: reconstruction.fetch(ArchiveSession()))

    assert production.loads == [str(tmp_path / "ens")]
    assert fetched["model"] is production.model


def _member(ensemble_dir, name, step):
    d = ensemble_dir / name
    d.mkdir(parents=True)
    (d / "checkpoint").write_text(
        f'model_checkpoint_path: "ckpt-{step}"\n'
        f'all_model_checkpoint_paths: "ckpt-{step}"\n')
    (d / f"ckpt-{step}.index").write_bytes(b"")
    return d


def test_inspect_lists_every_model_of_the_registry(tmp_path, monkeypatch, capsys, production):
    ens = tmp_path / "ensemble"
    _member(ens, "member_02", 5)
    _member(ens, "member_10", 7)
    ensemble_registry.add_universal_entry(str(ens), "member_238")
    (_member(ens, "member_238", 9) / "origin.json").write_text(
        '{"asinh_knees": [1, 100], "learned_output_knee": {"init": 0.1}}')
    Script(monkeypatch)
    run_action(training.inspect)
    out = capsys.readouterr().out
    assert "member_02: 1 checkpoint(s), latest ckpt-5" in out
    assert "member_10: 1 checkpoint(s), latest ckpt-7" in out
    assert "member_238: 1 checkpoint(s), latest ckpt-9" in out
    assert "Total: 3 model(s)" in out


def test_plot_training_log_defaults_to_the_newest_member(tmp_path, monkeypatch, production):
    ens = tmp_path / "ensemble"
    _member(ens, "member_99", 5)
    newest = _member(ens, "member_100", 7)          # sorts before member_99 by name
    log = default_log_path(str(newest))
    open(log, "w").close()
    plotted = []
    replace(monkeypatch, "plot_training_log",
                        lambda path, out, smooth_window=0: plotted.append(path) or (0, 0))
    Script(monkeypatch)
    run_action(training.plot_log)
    assert plotted == [log]


# ---------------------------------------------------------------------------
# Visualization: training data lives in the v2 records
# ---------------------------------------------------------------------------

def test_visualize_training_data_reads_records_v2(records, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "VIS_CLEAN_DIR", str(tmp_path / "vis_clean"))
    _write_records(records, "clean_train", [_hr(0)])
    drawn = []
    replace(monkeypatch, "draw_clean_image",
                        lambda data, out, index=None, vmax=None: drawn.append(index))
    Script(monkeypatch, selects=["clean"], inputs=["1", ""])
    run_action(records_menu.visualize)
    assert drawn == [0]


def test_visualize_pairs_hr_target_with_dirty(records, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "TARGET_PSF_FWHM_ARCSEC", 0.0)
    monkeypatch.setattr(Config, "VIS_DIRTY_DIR", str(tmp_path / "vis_dirty"))
    _write_records(records, "dirty_test", [_lr(0)])
    _write_records(records, "hr_test", [_hr(0, value=2.0)])
    pairs = []
    replace(monkeypatch, "draw_clean_dirty_pair",
                        lambda hr, lr, path, index=None, vmax=None:
                        pairs.append((index, float(hr.mean()))))
    Script(monkeypatch, selects=["pair"], inputs=["1", ""])
    run_action(records_menu.visualize)
    assert pairs == [(0, 2.0)]
