"""The classical baselines of the test table: the empty image, the interpolated input,
a Wiener filter and Richardson-Lucy with the known PSF, tuned on validation fields."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import fftconvolve

from euclid_polish.image import Image, Role
from euclid_polish_lab.eval import baselines
from euclid_polish_lab.eval.knee_psnr import integrated_psnr, knee_psnr
from euclid_polish_lab.eval.stored_models import scoring

BANDS = ("VIS", "Y_E", "J_E", "H_E")
SIDE = 64
FWHM = 0.066
NOISE = 2.0


def _kernel(sigma: float = 3.0) -> np.ndarray:
    y, x = np.indices((31, 31)) - 15
    k = np.exp(-0.5 * (x**2 + y**2) / sigma**2)
    return k / k.sum()


def _field(seed: int) -> tuple[np.ndarray, Image]:
    """``(LR, HR record)``: point sources seen through :func:`_kernel`, 2x2 summed, with noise."""
    rng = np.random.default_rng(seed)
    hr = np.zeros((2 * SIDE, 2 * SIDE, 4))
    for b in range(4):
        for y, x in rng.integers(20, 2 * SIDE - 20, size=(8, 2)):
            hr[y, x, b] = rng.uniform(1000, 8000)
    lr = np.stack([fftconvolve(hr[..., b], _kernel(), mode="same").reshape(SIDE, 2, SIDE, 2).sum((1, 3))
                   for b in range(4)], -1) + rng.normal(0, NOISE, (SIDE, SIDE, 4))
    record = Image(data=hr.astype(np.float32), pixel_scale_arcsec=0.05, band_names=BANDS, is_clean=True,
                   role=Role.HR, index=seed)
    return lr.astype(np.float32), record


KERNELS = [_kernel()] * 4
GRID = baselines.Grid(wiener_beta=(0.01, 0.1, 1.0), rl_start=(1e-3,), rl_iterations=(5, 20, 40))


@pytest.fixture(scope="module")
def tuned() -> baselines.Settings:
    return baselines.tune([_field(1), _field(2)], KERNELS, FWHM, GRID)


def _score(sr: np.ndarray, record: Image) -> float:
    return float(integrated_psnr(knee_psnr(sr, scoring.field_truth(record, FWHM))).mean())


def test_every_baseline_gives_an_image_of_the_networks_shape(tuned):
    lr, _record = _field(3)
    made = baselines.make(KERNELS, tuned)
    assert list(made) == ["empty", "interpolation", "wiener", "richardson_lucy"]
    for model in made.values():
        out = model.super_resolve(lr)
        assert out.shape == (2 * SIDE, 2 * SIDE, 4) and out.dtype == np.float32 and np.isfinite(out).all()


def test_deconvolution_with_the_known_psf_beats_interpolation_on_a_held_out_field(tuned):
    lr, record = _field(3)
    made = baselines.make(KERNELS, tuned)
    got = {name: _score(model.super_resolve(lr), record) for name, model in made.items()}
    assert got["richardson_lucy"] > got["interpolation"] + 1.0
    assert got["wiener"] > got["interpolation"]


def test_richardson_lucy_keeps_a_source_where_it_is_and_with_its_flux(tuned):
    hr = np.zeros((2 * SIDE, 2 * SIDE))
    hr[61, 70] = 5000.0
    lr = fftconvolve(hr, _kernel(), mode="same").reshape(SIDE, 2, SIDE, 2).sum((1, 3))
    lr += np.random.default_rng(0).normal(0, 0.01, lr.shape)
    out = baselines.RichardsonLucy(KERNELS, tuned).super_resolve(np.stack([lr] * 4, -1).astype(np.float32))
    peak = np.unravel_index(out[..., 0].argmax(), out.shape[:2])
    assert abs(peak[0] - 61) <= 1 and abs(peak[1] - 70) <= 1
    assert out[..., 0].sum() == pytest.approx(5000.0, rel=0.05)


def test_blank_pixels_do_not_spoil_the_neighbourhood(tuned):
    lr, _record = _field(3)
    lr[10:14, 10:14] = 0.0
    for model in baselines.make(KERNELS, tuned).values():
        assert np.isfinite(model.super_resolve(lr)).all()


def test_settings_say_what_they_were_tuned_on_and_survive_a_file(tuned, tmp_path):
    assert tuned.n_fields == 2 and len(tuned.wiener_beta) == 4 and len(tuned.rl_iterations) == 4
    path = tmp_path / "settings.npz"
    tuned.save(path)
    again = baselines.Settings.load(path)
    assert again.rl_iterations == tuned.rl_iterations and again.wiener_beta == tuned.wiener_beta
    np.testing.assert_array_equal(again.prior, tuned.prior)


def test_baselines_are_scored_with_the_networks_own_measures(tuned):
    fields = [(3, *_field(3))]
    got = baselines.score({"empty": baselines.EmptyImage()}, iter(fields), FWHM)["empty"]
    curve = scoring.field_curve(np.zeros((2 * SIDE, 2 * SIDE, 4), np.float32), fields[0][2], FWHM)
    assert got["integrated"] == pytest.approx(integrated_psnr(curve).tolist(), abs=1e-4)
    assert got["n_fields"] == 1 and got["mean"] == pytest.approx(float(integrated_psnr(curve).mean()), abs=1e-4)


@pytest.mark.parametrize("name", ["settings.npz", "scores.json"])
def test_a_finished_run_is_only_replaced_when_asked(tmp_path, monkeypatch, name):
    monkeypatch.setattr(baselines, "mean_kernels", lambda _folder: KERNELS)
    monkeypatch.setattr(baselines, "validation_fields", lambda _folder, n: [_field(1)][:n])
    monkeypatch.setattr(baselines.scoring, "field_pairs", lambda _folder, _indices: iter([(3, *_field(3))]))
    monkeypatch.setattr(baselines, "Grid", lambda: GRID)
    command = ["--records", "r", "--test-records", "t", "--out", str(tmp_path)]
    (tmp_path / name).write_text("mine")
    with pytest.raises(SystemExit):
        baselines.main(command)
    assert [path.name for path in tmp_path.iterdir()] == [name] and (tmp_path / name).read_text() == "mine"
    assert baselines.main([*command, "--overwrite"]) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["scores.json", "settings.npz"]
    assert (tmp_path / name).read_bytes() != b"mine"
