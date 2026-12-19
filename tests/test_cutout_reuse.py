"""``reconstruct_cutout_at`` reuses only cutouts of the same request, and leaves
nothing of an earlier ensemble next to a new single-model SR."""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval import catalog_runner, synthetic_runner
from euclid_polish.eval.disagreement import write_disagreement_cubes
from euclid_polish.web.helpers import jobs_impl

BANDS = Config.LR_INPUT_BAND_NAMES
RA, DEC, SIZE = 150.0, 2.0, 12
CUBES = ("mean.fits", "std.fits", "pca0.fits", "disagreement.json")


def _write_cutout(path, ra, dec, size, *, wcs=True, value=1.0):
    header = fits.Header()
    header["MAGZERO"] = 24.6
    if wcs:
        header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
        header["CRVAL1"], header["CRVAL2"] = ra, dec
        header["CRPIX1"] = header["CRPIX2"] = (size + 1) / 2
        header["CDELT1"], header["CDELT2"] = -0.1 / 3600, 0.1 / 3600
    fits.PrimaryHDU(np.full((size, size), value, np.float32), header=header).writeto(
        path, overwrite=True)


@pytest.fixture
def archive(monkeypatch):
    """A fake archive that records every download; the SR comes from one model."""
    downloads = []

    def fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels):
        downloads.append((band_name, ra, dec, cutout_size_vis_pixels))
        _write_cutout(output_file, ra, dec, cutout_size_vis_pixels)
        return True, None

    def one_model(_model, lr):
        height, width, bands = lr.shape
        return lr[..., 0], np.ones((2 * height, 2 * width, bands), np.float32), None

    monkeypatch.setattr(jobs_impl, "fetch_cutout_at", fetch)
    monkeypatch.setattr(jobs_impl, "sr_from_model", one_model)
    return downloads


def _run(out_dir, ra=RA, dec=DEC, size=SIZE):
    return jobs_impl.reconstruct_cutout_at(None, ra, dec, size, str(out_dir), render=False)


def test_the_same_request_is_not_downloaded_twice(tmp_path, archive):
    _run(tmp_path)
    assert json.loads((tmp_path / "VIS.request.json").read_text()) == {
        "ra": RA, "dec": DEC, "cutout_size_vis_pixels": SIZE}
    _run(tmp_path)
    assert [band for band, *_ in archive] == list(BANDS)


@pytest.mark.parametrize("changed", [{"size": SIZE + 1}, {"dec": DEC + 1 / 3600}, {"ra": RA + 1 / 3600}])
def test_another_position_or_size_is_downloaded_again(tmp_path, archive, changed):
    _run(tmp_path)
    archive.clear()
    result = _run(tmp_path, **changed)
    assert len(archive) == len(BANDS)
    size = changed.get("size", SIZE)
    assert result["bands"]["VIS"]["shape"] == (size, size)
    _run(tmp_path, **changed)
    assert len(archive) == len(BANDS)


def test_a_failed_download_leaves_no_sidecar_for_the_old_request(tmp_path, archive, monkeypatch):
    _run(tmp_path)
    monkeypatch.setattr(jobs_impl, "fetch_cutout_at", lambda **_kw: (False, "offline"))
    with pytest.raises(RuntimeError, match="offline"):
        _run(tmp_path, dec=DEC + 1.0)
    assert not (tmp_path / "VIS.request.json").exists()


@pytest.mark.parametrize(("ra", "dec", "size", "wcs", "reused"), [
    (RA, DEC, SIZE, True, True),
    (RA, DEC, SIZE - 1, True, True),                # the service rounds a request down
    (RA, DEC, SIZE + 20, True, False),
    (RA, DEC + 1 / 3600, SIZE, True, False),
    (RA, DEC, SIZE, False, False),                  # nothing says where it points
])
def test_a_cutout_without_a_sidecar_is_judged_by_its_header(tmp_path, archive, ra, dec, size, wcs, reused):
    for band in BANDS:
        _write_cutout(tmp_path / f"{band}.fits", ra, dec, size, wcs=wcs)
    _run(tmp_path)
    assert len(archive) == (0 if reused else len(BANDS))


def test_positions_on_both_sides_of_ra_zero_are_close(tmp_path, archive):
    for band in BANDS:
        _write_cutout(tmp_path / f"{band}.fits", 359.999999, 0.0, SIZE)
    _run(tmp_path, ra=0.000001, dec=0.0)
    assert archive == []


def _leave_ensemble_outputs(directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    members = np.random.default_rng(0).normal(size=(2, 24, 24, 4)).astype(np.float32)
    write_disagreement_cubes(str(directory), members, identity=identity,
                             disagreement_members=identity["run_labels"])


ENSEMBLE = {"member_labels": ["1·psnr", "2·psnr"], "combiner_kind": "spatial_gate",
            "combiner_fingerprint": "f" * 64, "run_labels": ["1·psnr", "2·psnr"]}
SINGLE = {"member_labels": ["9·u"], "combiner_kind": "universal",
          "combiner_fingerprint": "a" * 64, "run_labels": ["9·u"]}


def test_a_single_model_sr_removes_the_old_disagreement_cubes(tmp_path, archive):
    _leave_ensemble_outputs(tmp_path, ENSEMBLE)
    assert all((tmp_path / name).exists() for name in CUBES)
    _run(tmp_path)
    assert (tmp_path / "SR.fits").exists()
    assert not any((tmp_path / name).exists() for name in (*CUBES, "members.json"))


def test_a_single_model_identity_drops_the_old_disagreement_members(tmp_path):
    _leave_ensemble_outputs(tmp_path, ENSEMBLE)
    catalog_runner.record_model_identity(str(tmp_path), SINGLE)
    assert json.loads((tmp_path / "members.json").read_text()) == SINGLE
    state = catalog_runner.object_model_state(str(tmp_path), SINGLE)
    assert (state["state"], state["n_run"]) == ("current", 1)


def test_an_ensemble_identity_keeps_its_own_disagreement_members_only(tmp_path):
    _leave_ensemble_outputs(tmp_path, ENSEMBLE)
    catalog_runner.record_model_identity(str(tmp_path), ENSEMBLE)
    recorded = json.loads((tmp_path / "members.json").read_text())
    assert recorded["disagreement_members"] == ENSEMBLE["run_labels"]
    other = {**ENSEMBLE, "member_labels": ["3·psnr", "4·psnr"], "run_labels": ["3·psnr", "4·psnr"]}
    catalog_runner.record_model_identity(str(tmp_path), other)
    assert "disagreement_members" not in json.loads((tmp_path / "members.json").read_text())


def test_a_polluted_record_still_reports_the_members_that_ran(tmp_path):
    """A folder written before the fix holds both the new model and old names."""
    (tmp_path / "members.json").write_text(
        json.dumps({**SINGLE, "disagreement_members": ENSEMBLE["run_labels"]}))
    assert catalog_runner.object_model_state(str(tmp_path), SINGLE)["n_run"] == 1


def test_synthetic_stamps_drop_the_old_ensemble_too(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt" / "wdsr"))

    class _Record:
        def __init__(self, data):
            self.index, self.data = 0, data

    class _OneModel:
        member_labels = run_labels = ("00·psnr",)
        n_members = 1
        combiner_kind = None

        def member_arrays(self, _lr):
            return np.ones((1, 128, 128, 4), np.float32)

    monkeypatch.setattr(synthetic_runner, "read_images", lambda path, num_images=0: [
        _Record(np.ones((64, 64, 4) if "dirty" in str(path) else (128, 128, 4), np.float32))])
    monkeypatch.setattr(synthetic_runner, "read_sources", lambda _path: {
        0: [{"type": "lens", "x_pix": 64.0, "y_pix": 64.0, "flux_vis_e": 1.0}]})
    stamp = tmp_path / "run" / "syn-lens_0000_0"
    _leave_ensemble_outputs(stamp, ENSEMBLE)

    result = synthetic_runner.run_synthetic_eval(
        str(tmp_path / "run"), n=1, model=_OneModel(), records_dir=str(tmp_path),
        on_progress=lambda *a: None, log=lambda *a: None)

    assert result["n_ok"] == 1
    assert not any((stamp / name).exists() for name in CUBES)
    recorded = json.loads((stamp / "members.json").read_text())
    assert recorded["member_labels"] == ["00·psnr"] and "disagreement_members" not in recorded
