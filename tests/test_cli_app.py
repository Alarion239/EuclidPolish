"""The ``euclid-polish`` command: files in, files out, one line for a mistake."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import euclid_polish as ep
from euclid_polish.cli import app
from euclid_polish.config import Config
from euclid_polish.forward import RECIPES
from euclid_polish.training.recipe import TrainingRecipe
from tests._inference_fixtures import field, save_member

BANDS = ep.EUCLID.band_names
REPO = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def member(tmp_path_factory) -> Path:
    return save_member(tmp_path_factory.mktemp("cli") / "member", "learned output knee")


@pytest.fixture
def lr_file(tmp_path) -> Path:
    path = tmp_path / "lr.fits"
    ep.Image(field(20, 24), 0.10, BANDS, is_clean=False).save_fits(str(path))
    return path


@pytest.fixture
def pairs(tmp_path) -> list[str]:
    """``--lr`` and ``--hr`` arguments for six small fields."""
    hr = np.random.default_rng(0).gamma(0.3, 60.0, (6, 32, 32, 4)).astype(np.float32)
    np.save(tmp_path / "hr.npy", hr)
    np.save(tmp_path / "lr.npy", hr.reshape(6, 16, 2, 16, 2, 4).sum(axis=(2, 4)))
    return ["--lr", str(tmp_path / "lr.npy"), "--hr", str(tmp_path / "hr.npy")]


def run(*args: object) -> int:
    return app.main([str(arg) for arg in args])


def failure(capsys, *args: object) -> str:
    """The message of a run that must fail with one line on stderr."""
    capsys.readouterr()
    assert run(*args) == 2
    out, err = capsys.readouterr()
    assert out == ""
    lines = [line for line in err.splitlines() if ": error: " in line]
    assert len(lines) == 1 and "Traceback" not in err and err.endswith(lines[0] + "\n")
    return lines[0]


# -- the entry point --------------------------------------------------------- #

def test_the_module_runs_and_help_loads_nothing_heavy():
    help_text = subprocess.run([sys.executable, "-m", "euclid_polish", "--help"], cwd=REPO, check=True,
                               capture_output=True, text=True).stdout
    assert all(name in help_text for name in ("upsample", "simulate", "train", "info", "export"))
    code = ("import sys\nfrom euclid_polish.cli.app import main\n"
            "try: main(['train', '--help'])\nexcept SystemExit: pass\n"
            "print([m for m in ('tensorflow', 'astropy', 'numba', 'scipy', 'matplotlib') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True, capture_output=True, text=True)
    assert done.stdout.splitlines()[-1] == "[]"


def test_a_missing_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as stop:
        run()
    assert stop.value.code == 2 and "COMMAND" in capsys.readouterr().err


@pytest.mark.parametrize("place", ["before", "after"])
def test_debug_shows_the_exception(place, tmp_path):
    args = ["info", tmp_path / "none"]
    with pytest.raises(FileNotFoundError, match="no model"):
        run(*(["--debug", *args] if place == "before" else [*args, "--debug"]))


def test_ctrl_c_gives_the_usual_status(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(app, "_info", interrupted)
    assert run("info") == 130
    assert capsys.readouterr().err == "euclid-polish: interrupted\n"


def test_what_the_library_prints_goes_to_stderr(monkeypatch, capsys):
    def noisy(args):
        print("progress")
        return "result"

    monkeypatch.setattr(app, "_info", noisy)
    assert run("info") == 0
    assert capsys.readouterr() == ("result\n", "progress\n")


# -- upsample and export ----------------------------------------------------- #

def test_upsample_one_file_equals_the_api(member, lr_file, tmp_path, capsys):
    out = tmp_path / "sr.fits"
    assert run("upsample", "--model", member, "--files", lr_file, "--out", out, "--tta", "d4") == 0
    assert capsys.readouterr().out == f"{out}\n"
    sr = ep.Image.from_fits(str(out))
    expected = ep.load_model(member)(ep.Image.from_fits(str(lr_file)), tta="d4")
    np.testing.assert_array_equal(sr.data, expected.data)
    assert sr.band_names == BANDS and sr.pixel_scale_arcsec == pytest.approx(0.05)


def test_upsample_archive_cutouts_by_band(member, tmp_path):
    cube = field(20, 24)
    files = []
    for k in (2, 0, 3, 1):                              # the order on the command line does not matter
        header = fits.Header({"MAGZERO": 24.0, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0,
                              "CRVAL2": -30.0, "CRPIX1": 12.0, "CRPIX2": 10.0, "CDELT1": -0.1 / 3600,
                              "CDELT2": 0.1 / 3600})
        fits.PrimaryHDU(cube[..., k], header).writeto(tmp_path / f"{BANDS[k]}.fits")
        files.append(f"{BANDS[k]}={tmp_path / BANDS[k]}.fits")
    assert run("upsample", "--model", member, "--files", *files, "--out", tmp_path / "sr.fits", "--tile", "none") == 0
    image = ep.read_euclid_cutouts({band: tmp_path / f"{band}.fits" for band in BANDS})
    sr = ep.Image.from_fits(str(tmp_path / "sr.fits"))
    np.testing.assert_array_equal(sr.data, ep.load_model(member)(image).data)
    assert sr.wcs is not None


def test_an_exported_model_gives_the_same_pixels(member, lr_file, tmp_path, capsys):
    assert run("export", "--model", member, "--out", tmp_path / "portable") == 0
    assert capsys.readouterr().out == f"{tmp_path / 'portable'}\n"
    for name, model in (("a", member), ("b", tmp_path / "portable")):
        assert run("upsample", "--model", model, "--files", lr_file, "--out", tmp_path / f"{name}.fits") == 0
    a, b = (fits.getdata(tmp_path / f"{name}.fits") for name in "ab")
    np.testing.assert_array_equal(a, b)
    assert "training checkpoint" in failure(capsys, "export", "--model", member, "--out", member)


def test_upsample_mistakes(member, lr_file, tmp_path, capsys):
    def message(*files, out=tmp_path / "sr.fits", model=member):
        return failure(capsys, "upsample", "--model", model, "--files", *files, "--out", out)

    assert "no model" in message(lr_file, model=tmp_path / "none")
    assert "does not exist" in message(lr_file, out=tmp_path / "none" / "sr.fits")
    assert "is an input" in message(lr_file, out=lr_file)
    assert "is an input" in message(f"VIS={lr_file}", out=lr_file)
    assert "expected BAND=FILE, got" in message(f"VIS={lr_file}", lr_file)
    assert "twice" in message(f"VIS={lr_file}", f"VIS={lr_file}")
    assert "one multi-band FITS file" in message(lr_file, lr_file)
    (tmp_path / "text.fits").write_text("no FITS file")
    assert "text.fits" in message(tmp_path / "text.fits")
    assert not (tmp_path / "sr.fits").exists()
    with pytest.raises(SystemExit):
        run("upsample", "--model", member, "--files", lr_file, "--out", tmp_path / "sr.fits", "--tile", "big")
    assert "auto, none or a number" in capsys.readouterr().err


# -- simulate ---------------------------------------------------------------- #

def images(folder: Path) -> tuple[ep.Image, ep.Image]:
    return ep.Image.from_fits(str(folder / "lr.fits")), ep.Image.from_fits(str(folder / "truth.fits"))


def test_simulate_a_random_scene(tmp_path, capsys):
    def simulate(name, *more):
        assert run("simulate", "--psf", "gaussian", "--size", 64, "--seed", 3, "--out-dir", tmp_path / name, *more) == 0
        return images(tmp_path / name)

    lr, truth = simulate("a", "--recipe", "clean")
    assert capsys.readouterr().out == f"{tmp_path / 'a' / 'lr.fits'}\n{tmp_path / 'a' / 'truth.fits'}\n"
    assert lr.shape == (32, 32, 4) and truth.shape == (64, 64, 4) and lr.band_names == BANDS
    noisy, same_truth = simulate("b", "--recipe", "clean", "--noise-sigma", 7)
    np.testing.assert_array_equal(truth.data, same_truth.data)      # the telescope does not change the scene
    assert np.std(noisy.data - lr.data) == pytest.approx(7, rel=0.05)
    again, _ = simulate("c", "--recipe", "clean", "--noise-sigma", 7)
    np.testing.assert_array_equal(noisy.data, again.data)


def test_simulate_your_scene_with_your_psfs(tmp_path, capsys):
    scene = np.zeros((64, 64, 4), np.float32)
    scene[32, 32] = 1e4
    ep.Image(scene, 0.05, BANDS, is_clean=True).save_fits(str(tmp_path / "scene.fits"))
    ep.PSF.gaussian(0.3, 0.05).save(str(tmp_path), "psf.fits")
    psf = [f"{band}={tmp_path / 'psf.fits'}" for band in BANDS]
    args = ["simulate", "--scene", tmp_path / "scene.fits", "--recipe", "clean"]
    assert run(*args, "--psf", *psf, "--out-dir", tmp_path / "out") == 0
    lr, truth = images(tmp_path / "out")
    np.testing.assert_array_equal(truth.data, scene)
    np.testing.assert_allclose(lr.data.sum(axis=(0, 1)), 1e4, rtol=0.01)
    np.testing.assert_allclose(lr.data[..., 0], lr.data[..., 3], rtol=1e-4, atol=1e-2)    # one PSF for all

    assert "missing: ['Y_E', 'J_E', 'H_E']" in failure(capsys, *args, "--psf", psf[0], "--out-dir", tmp_path / "no")
    (tmp_path / "scene.fits").rename(tmp_path / "truth.fits")
    args[2] = tmp_path / "truth.fits"
    assert "is an input" in failure(capsys, *args, "--psf", "gaussian", "--out-dir", tmp_path)
    np.testing.assert_array_equal(ep.Image.from_fits(str(tmp_path / "truth.fits")).data, scene)


def test_simulate_mistakes_leave_no_folder(tmp_path, capsys, monkeypatch):
    out = ["--out-dir", tmp_path / "out"]
    assert "choose from" in failure(capsys, "simulate", "--psf", "gaussian", "--recipe", "best", *out)
    assert "multiple of 2" in failure(capsys, "simulate", "--psf", "gaussian", "--size", 33, *out)
    monkeypatch.setattr(Config, "EUCLID_PSF_DIR", str(tmp_path / "none"))
    assert "--psf gaussian" in failure(capsys, "simulate", *out)
    assert not (tmp_path / "out").exists()


def test_the_help_names_the_recipes():
    text = next(action.help for action in app.build_parser()._subparsers._group_actions[0].choices["simulate"]._actions
                if "--recipe" in action.option_strings)
    assert all(name in text for name in RECIPES)


# -- train and info ---------------------------------------------------------- #

def test_train_then_describe_export_and_use_the_model(pairs, lr_file, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = ["--set", "num_res_blocks=1", "--set", "evaluate_every=2", "--set", "hr_crop_size=16",
                "--set", "seed=3", "--set", "asinh_knees=[1,100]", "--set", "learn_output_knee=true"]
    before = set(tmp_path.iterdir())
    assert run("train", *pairs, "--steps", 2, *settings, "--out", "run") == 0
    assert set(tmp_path.iterdir()) - before == {tmp_path / "run"}       # nothing outside --out
    out, err = capsys.readouterr()
    assert out == "run\n"
    assert "Step 2/2" in err and "unused settings" not in err
    assert "is not empty; give --resume" in failure(capsys, "train", *pairs, *settings, "--out", "run")

    assert run("info", "run") == 0
    text = " ".join(capsys.readouterr().out.split())
    model = ep.load_model("run")
    for expected in ("bands in VIS Y_E J_E H_E", "0.1 -> 0.05 arcsec (x2)", "input knees 1 100 e-",
                     "network EuclidPOLISH", "output electrons", "blocks 1 of 32 filters",
                     f"parameters {model.num_parameters:,}", "num_res_blocks 1", 'loss "l2"', "steps 2",
                     'source "ArrayPairs"', "hr_crop 16"):
        assert expected in text
    assert "blank_pixels" not in text       # says nothing about pairs made elsewhere
    assert "lr_peak 0.001" in text and "evaluate_every" in text and "not recorded" not in text

    assert run("export", "--model", "run", "--out", "portable") == 0
    assert run("upsample", "--model", "portable", "--files", lr_file, "--out", "sr.fits") == 0
    np.testing.assert_array_equal(ep.Image.from_fits("sr.fits").data, model(ep.Image.from_fits(str(lr_file))).data)
    capsys.readouterr()
    assert run("info", "portable") == 0
    assert "not recorded" in capsys.readouterr().out


class _Training:
    """Stands in for ``ep.train`` and keeps what it was called with."""

    def __call__(self, data, out_dir, *, recipe, resume):
        self.data, self.out_dir, self.recipe, self.resume = data, out_dir, recipe, resume


@pytest.fixture
def training(monkeypatch) -> _Training:
    recorder = _Training()
    monkeypatch.setattr(ep, "train", recorder, raising=False)
    return recorder


def test_the_recipe_also_sets_the_crops_and_the_telescope(training, tmp_path):
    np.save(tmp_path / "scenes.npy", np.ones((20, 64, 64, 4), np.float32))
    assert run("train", "--scenes", tmp_path / "scenes.npy", "--psf", "gaussian", "--noise-sigma", 5, "--steps", 40,
               "--set", "hr_crop_size=32", "--set", "crops_per_field=3", "--set", "target_psf_fwhm_arcsec=0.1",
               "--set", "psf_warp_prob=0.25", "--set", "blank_pixels=off", "--resume", "--out", "run") == 0
    about = training.data.describe()
    assert (about["hr_crop"], about["crops_per_scene"], about["target_fwhm_arcsec"]) == (32, 3, 0.1)
    assert about["scenes"] == "pool of 20 scenes" and about["validation_fields"] == 2
    config = training.data._forward.config
    assert config.psf_warp_prob == 0.25 and config.blank_pixels is None
    assert "GaussianNoise(sigma_e=5.0)" in about["forward"]
    assert training.resume is True and training.out_dir == "run"
    # Used settings are back at their defaults, so that the run does not call them unused.
    assert training.recipe == TrainingRecipe.small(40).replace(hr_crop_size=256)


def test_recipes_by_name_and_from_a_file(training, pairs, tmp_path):
    crop = ["--set", "hr_crop_size=32"]
    assert run("train", *pairs, *crop, "--recipe", "euclid-polish", "--steps", 10_000,
               "--set", "isotropy_scales=[[32,2,3]]", "--out", "run") == 0
    assert training.recipe.network == TrainingRecipe.euclid_polish().network
    assert training.recipe.schedule.steps == 10_000
    assert run("train", *pairs, *crop, "--recipe", "euclid-polish", "--steps", 10_000, "--set", "steps=5000",
               "--set", "isotropy_scales=[[32,2,3]]", "--out", "run") == 0
    assert training.recipe.schedule.steps == 5000       # --set has the last word
    for name, named in (("polish", TrainingRecipe.polish(500)), ("euclid-polish", TrainingRecipe.euclid_polish(500))):
        assert run("train", *pairs, *crop, "--recipe", name, "--steps", 500, "--out", "run",
                   *(["--set", "isotropy_scales=[[32,2,3]]"] if name == "euclid-polish" else [])) == 0
        assert (training.recipe.network, training.recipe.loss) == (named.network, named.loss)
    mine = TrainingRecipe.small(30).replace(num_res_blocks=2, hr_crop_size=32)
    (tmp_path / "mine.json").write_text(json.dumps(mine.to_dict()))
    assert run("train", *pairs, "--recipe", tmp_path / "mine.json", "--set", "loss=l1", "--out", "run") == 0
    assert training.recipe.settings() == mine.replace(loss="l1", hr_crop_size=256).settings()


def test_a_crop_for_large_isotropy_windows(training, tmp_path):
    np.save(tmp_path / "hr.npy", np.ones((2, 512, 512, 4), np.float32))
    np.save(tmp_path / "lr.npy", np.ones((2, 256, 256, 4), np.float32))
    assert run("train", "--lr", tmp_path / "lr.npy", "--hr", tmp_path / "hr.npy", "--recipe", "euclid-polish",
               "--set", "hr_crop_size=512", "--set", "isotropy_scales=[[512,2,3]]", "--out", "run") == 0
    assert training.recipe.scene.hr_crop_size == training.data.describe()["hr_crop"] == 512


def test_train_mistakes(training, pairs, tmp_path, capsys):
    def message(*args):
        return failure(capsys, "train", "--out", tmp_path / "run", *args)

    (tmp_path / "list.json").write_text("[1]")
    (tmp_path / "flat.json").write_text('{"steps": 5}')
    (tmp_path / "value.json").write_text('{"schedule": 5}')
    (tmp_path / "text.npy").write_text("no array")
    np.savez(tmp_path / "several.npz", a=np.ones(2))
    assert "got 'large'" in message(*pairs, "--recipe", "large")
    for name, problem in (("list", "JSON object"), ("flat", "'steps' is not a group"), ("value", "not a recipe")):
        text = message(*pairs, "--recipe", tmp_path / f"{name}.json")
        assert f"{name}.json" in text and problem in text
    assert "did you mean 'num_res_blocks'" in message(*pairs, "--set", "num_res_block=3")
    assert "give both" in message(*pairs[:2])
    assert "--noise-sigma simulates" in message(*pairs, "--noise-sigma", 3)
    assert "text.npy" in message("--lr", tmp_path / "text.npy", *pairs[2:])
    assert "several arrays" in message("--lr", tmp_path / "several.npz", *pairs[2:])
    np.save(tmp_path / "one.npy", np.ones((8, 8, 4)))
    assert "one.npy must have shape (N, H, W, bands), got (8, 8, 4)" in message(
        "--scenes", tmp_path / "one.npy", "--psf", "gaussian")
    with pytest.raises(SystemExit):
        message("--set", "steps")
    assert "NAME=VALUE" in capsys.readouterr().err


def test_info_of_a_member_and_of_one_with_a_bad_record(member, tmp_path, capsys):
    assert run("info", member) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "output electrons" in text and "learn_output_knee true" in text and "training data" not in text
    assert "not recorded evaluate_every, milestones, lr_peak," in text      # no defaults are claimed for these
    bad = save_member(tmp_path / "bad", "default knee")
    (bad / "origin.json").write_text('{"loss_norm": "l9"}')
    assert run("info", bad) == 0
    assert "unreadable: loss must be one of" in capsys.readouterr().out


def test_info_of_the_installation(monkeypatch, capsys):
    find_spec = app.importlib.util.find_spec
    monkeypatch.setattr(app.importlib.util, "find_spec",
                        lambda name: None if name == "lenstronomy" else find_spec(name))
    assert run("info") == 0
    out = capsys.readouterr().out
    assert ep.__version__ in out
    assert ("missing lenstronomy: pip install 'euclid-polish[simulate]' "
            "(from a checkout: pip install '.[simulate]')") in out
