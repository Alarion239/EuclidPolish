"""Live training compares its scenes, its stars and its PSF kernels with those of the record files."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.forward.record_sets import (
    description,
    observation,
    parallel,
    provenance,
    request,
    serial,
)
from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.psf_library import load_all_band_psf_sets, psf_path_for_band
from euclid_polish.psf.rotpool import build_rotation_pool, rotpool_path
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.stellar_sed import stellar_prior_density_arcmin2
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.run_setup import write_run_files
from euclid_polish_lab.training import members
from scripts import pregenerate_psf_rotations, run_pipeline, train_ensemble
from tests._record_sets import InlinePool
from tests.test_examples import commands, page
from tests.test_forward_onthefly import _stellar_prior_payload

CLUSTERS = 16                        # the split keeps cluster 15 for the test
STARS = _stellar_prior_payload()


def _write_kernels(folder: Path, *, vis_width: float = 1.0, order=range(CLUSTERS)) -> str:
    folder.mkdir()
    rows, columns = np.indices((21, 21)) - 10
    for band in EUCLID.bands:
        width = vis_width if band.name == "VIS" else 1.0
        kernels = []
        for index in order:
            kernel = np.exp(-0.5 * (rows**2 + columns**2) / (width + 0.02 * index) ** 2)
            kernels.append(PSF((kernel / kernel.sum()).astype(np.float32), EUCLID.hr_scale_arcsec))
        path = Path(psf_path_for_band(band, folder))
        PSFSet.from_psfs(kernels, centroids=[(60.0 + index, -47.0) for index in order]).save(
            str(path.parent), path.name)
    return str(folder)


def _write_pool(kernels: str, folder: Path, monkeypatch) -> str:
    """The pool of ``scripts/pregenerate_psf_rotations.py`` in a folder of its own."""
    monkeypatch.setattr("sys.argv", ["pregenerate_psf_rotations.py", "--psf-dir", kernels, "--out-dir", str(folder),
                                     "--rotations", "1", "--workers", "1"])
    assert pregenerate_psf_rotations.main() == 0
    return str(folder)


def _make(root: Path, kernels: str, *flags: str, workers: int = 0) -> ProvStore:
    """Small records of ``scripts/run_pipeline.py`` in ``root``, and the store that knows them. With
    ``workers``, made as that many parallel ones would, in this process."""
    (root / "records").mkdir(parents=True)
    store = ProvStore(str(root / "prov"))
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(request, "make_generation_context",
                        lambda config, seed=None: begin_generation_run(store, config, seed=seed))
        args = run_pipeline.parse_args([
            *flags, "--records-dir", str(root / "records"), "--psf-dir", kernels, "--ntrain", "1", "--nvalid", "1",
            "--ntest", "1", "--image-size", "96", "--galaxy-density-arcmin2", "0", "--lens-density-arcmin2", "0",
            "--star-prior-json", json.dumps(STARS), "--onthefly-train", "--seed", "3"])
        run = run_pipeline._record_run(args)
        if workers:
            patched.setattr(parallel, "_maker", None)
            patched.setattr(parallel, "fork_context", lambda: None)
            patched.setattr(parallel, "ProcessPoolExecutor", InlinePool)
            parallel.make_records(run, workers)
        else:
            serial.generate_scenes(run, run.models.scene_simulator(run.models.psf_sets(), None))
            serial.observe_scenes(run)
    return store


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A set of records, the folder of its kernels and its store."""
    root = tmp_path_factory.mktemp("made")
    kernels = _write_kernels(root / "kernels")
    # The console writes six digits of the density.
    store = _make(root, kernels, "--star-density-arcmin2", f"{stellar_prior_density_arcmin2(STARS):g}",
                  "--test-sources", "held_out")
    return root / "records", kernels, store


def _know(store: ProvStore, monkeypatch) -> None:
    for module in (observation, description, provenance):
        monkeypatch.setattr(module, "default_store", lambda: store)


@pytest.fixture
def records(made, tmp_path, monkeypatch) -> Path:
    """A copy of the set that a test may change."""
    folder, _, store = made
    _know(store, monkeypatch)
    return Path(shutil.copytree(folder, tmp_path / "records"))


def _describe(records: Path, kind: str, split: str, change) -> None:
    """Change what the description of one file says."""
    for path in records.glob("*artifact.json"):
        content = json.loads(path.read_text())
        said = content["descriptors"]
        if (said["kind"], said["subset"]) == (kind, split):
            change(said)
            path.write_text(json.dumps(content))
            return
    raise AssertionError(f"no description of {kind} {split}")


def _check(records: Path, psf_dir: str, *flags: str, stars=STARS) -> None:
    args = train_ensemble.parse_args([
        "--count", "1", "--steps", "10", "--forward-onthefly", "1", "--records-dir", str(records),
        "--psf-dir", psf_dir, "--test-sources", "held_out", *flags])
    specs = train_ensemble.build_specs(args, str(records / "ensemble"))
    train_ensemble._check_observations(args, specs, stars)


def test_records_and_training_of_one_recipe_fit(made, records, tmp_path, monkeypatch, capsys):
    pool = _write_pool(made[1], tmp_path / "pool", monkeypatch)
    capsys.readouterr()
    _check(records, pool)
    assert "⚠" not in capsys.readouterr().out


def _documented(name: str, script: str) -> list[str]:
    """The options of the first command of a page that runs ``script``."""
    return next(words[words.index(script) + 1:] for words in commands(page(name)) if script in words)


def test_the_documented_records_fit_the_documented_recipe(made, tmp_path, monkeypatch, capsys):
    values = {"$DENSITY": str(stellar_prior_density_arcmin2(STARS))}
    flags = [values.get(word, word) for word in _documented("docs/data_preparation.md", "scripts/run_pipeline.py")]
    _know(_make(tmp_path, made[1], *flags), monkeypatch)
    pool = _write_pool(made[1], tmp_path / "pool", monkeypatch)
    capsys.readouterr()
    recipe = _documented("docs/production_training.md", "scripts/train_ensemble.py")
    _check(tmp_path / "records", pool, "--test-sources", "shared", *recipe)
    assert "⚠" not in capsys.readouterr().out


# -- kernels -- #

@pytest.mark.parametrize("pooled", [True, False])
def test_training_on_other_kernels_stops(made, records, tmp_path, monkeypatch, capsys, pooled):
    other = _write_kernels(tmp_path / "other", vis_width=1.2)
    if pooled:
        other = _write_pool(other, tmp_path / "pool", monkeypatch)
    with pytest.raises(ValueError, match="psf_kernels: VIS .* in the records, VIS .* in training") as error:
        _check(records, other)
    assert "Y_E" not in str(error.value)
    _check(records, other, "--allow-observation-mismatch")
    assert "psf_kernels: VIS" in capsys.readouterr().out


def test_a_pool_that_does_not_name_its_kernels_only_warns(made, records, tmp_path, capsys):
    pool = str(tmp_path / "pool")
    build_rotation_pool(load_all_band_psf_sets(psf_dir=made[1]), psf_dir=pool, rotations=1, workers=1)
    _check(records, pool)
    assert "do not say from which PSF kernels they were built" in capsys.readouterr().out


def test_records_that_do_not_name_their_kernels_only_warn(made, records, capsys):
    _describe(records, "dirty", "validate", lambda said: said.pop("psf_kernels"))
    _check(records, made[1])
    assert "does not say with which PSF kernels it was observed" in capsys.readouterr().out


def test_a_new_run_records_its_kernels_and_a_continued_one_names_a_change(made, tmp_path, monkeypatch, capsys):
    recipe = TrainingRecipe().replace(forward_onthefly=True)
    folder = tmp_path / "member_01"

    def write(psf_dir: str) -> dict:
        with train_ensemble.settings_context(euclid_psf_dir=psf_dir):
            write_run_files(str(folder), recipe, EUCLID, forked_from=None, record={}, new=True,
                            learned_knee_bounds=None, data=None)
        return json.loads((folder / "origin.json").read_text())

    origin = write(made[1])
    assert origin["psf_kernels"].keys() == set(EUCLID.band_names)
    assert write(_write_pool(made[1], tmp_path / "pool", monkeypatch))["psf_kernels"] == origin["psf_kernels"]
    assert "psf_kernels" not in write(str(tmp_path / "nothing"))
    write(made[1])

    spec = members.MemberTrainSpec(name="member_01", seed=1, target_steps=10, op="continue", forward_onthefly=True)
    capsys.readouterr()
    members.report_changed_kernels([spec], str(tmp_path), psf_dir=made[1])
    assert capsys.readouterr().out == ""
    members.report_changed_kernels([spec], str(tmp_path), psf_dir=_write_kernels(tmp_path / "x", vis_width=1.2))
    assert "↻ member_01: changing recorded psf_kernels: VIS" in capsys.readouterr().out


def test_a_run_resumed_on_other_kernels_is_no_longer_one_shot(made, tmp_path, capsys):
    recipe, folder = TrainingRecipe().replace(forward_onthefly=True), tmp_path / "run"

    def write(psf_dir: str, *, new: bool) -> dict:
        with train_ensemble.settings_context(euclid_psf_dir=psf_dir):
            write_run_files(str(folder), recipe, EUCLID, forked_from=None, record={}, new=new,
                            learned_knee_bounds=None, data=None)
        return json.loads((folder / "origin.json").read_text())

    origin = write(made[1], new=True)
    assert origin["one_shot"] is True
    assert write(made[1], new=False) == origin
    assert write(str(tmp_path / "nothing"), new=False) == origin        # kernels without a name tell no change
    assert "one-shot" not in capsys.readouterr().out
    assert write(_write_kernels(tmp_path / "x", vis_width=1.2), new=False) == {**origin, "one_shot": False}
    assert "no longer one-shot: it was resumed with other values of psf_kernels" in capsys.readouterr().out


# -- held-out clusters -- #

@pytest.mark.parametrize("kind, split", [("dirty", "validate"), ("dirty", "test"), ("clean", "train")])
def test_every_file_holds_out_the_clusters_of_the_training(made, records, kind, split):
    _describe(records, kind, split, lambda said: said.update(held_out_clusters=[[275.74, 66.55]]))
    with pytest.raises(ValueError, match=rf"{kind}_{split}.* was made with \[\[275.74, 66.55\]\]"):
        _check(records, made[1])


def _said(records: Path, kind: str, split: str) -> dict:
    """What the description of one file says."""
    said: dict = {}
    _describe(records, kind, split, said.update)
    return said


def test_clean_training_scenes_of_other_kernels_can_be_trained_on(made, records, tmp_path, monkeypatch, capsys):
    """Clean scenes show no PSF and are not observed, so their description names neither."""
    other = _write_kernels(tmp_path / "other", vis_width=1.5, order=range(CLUSTERS - 1, -1, -1))
    _make(tmp_path / "other_run", other, "--star-density-arcmin2",
          f"{stellar_prior_density_arcmin2(STARS):g}", "--test-sources", "held_out", workers=1)
    # The clean training file of the other set, and its description, in place of this set's.
    shutil.copy(tmp_path / "other_run" / "records" / "clean_train.tfrecord", records)
    for folder in (records, tmp_path / "other_run" / "records"):
        for path in folder.glob("*artifact.json"):
            said = json.loads(path.read_text())["descriptors"]
            if (said["kind"], said["subset"]) != ("clean", "train"):
                continue
            if folder == records:
                path.unlink()
            else:
                shutil.copy(path, records)
    said = _said(records, "clean", "train")
    assert not {"observation", "psf_kernels", "psf_kinds", "held_out_clusters"} & said.keys()
    assert said["test_sources"] == "held_out" and said["scenes"]
    assert {"observation", "psf_kernels", "psf_kinds", "held_out_clusters"} <= _said(
        records, "dirty", "validate").keys()
    pool = _write_pool(made[1], tmp_path / "pool", monkeypatch)
    capsys.readouterr()
    _check(records, pool)
    assert "⚠" not in capsys.readouterr().out


@pytest.mark.parametrize("key, value, message", [
    ("test_sources", "shared", "clean_train.* was generated with 'shared'"),
    ("scenes", {}, "scenes: ")])
def test_the_galaxies_and_scenes_of_clean_training_are_still_checked(made, records, key, value, message):
    _describe(records, "clean", "train", lambda said: said.update({key: value}))
    with pytest.raises(ValueError, match=message):
        _check(records, made[1])


def test_a_test_split_of_shared_sources_is_not_held_out(made, records):
    _describe(records, "dirty", "test", lambda said: said.update(test_sources="shared"))
    with pytest.raises(ValueError, match="dirty_test.* was generated with 'shared'"):
        _check(records, made[1])


def test_a_set_without_a_test_split_can_be_trained_on(made, records):
    for path in records.glob("*_test.tfrecord"):
        path.unlink()
    _check(records, made[1])


# -- scenes and stars -- #

def _other(value):
    if isinstance(value, bool):
        return not value
    return "changed" if value is None or isinstance(value, str) else value * 2 + 1


def test_every_scene_setting_has_to_be_that_of_the_validation(made, records):
    """All but the size of the field. The stars are those of the training, whatever clean_train had."""
    said: dict = {}
    _describe(records, "clean", "train", lambda descriptors: said.update(descriptors["scenes"]))
    free = {"image_size"}
    stars = {"star_density_arcmin2", "star_prior", "infield_bright_stars", "infield_bright_mag_min"}
    assert free | stars < said.keys()
    for name, value in said.items():
        changed = {**copy.deepcopy(said), name: _other(value)}
        _describe(records, "clean", "train", lambda descriptors, now=changed: descriptors.update(scenes=now))
        if name in free | stars:
            _check(records, made[1])
        else:
            with pytest.raises(ValueError, match=f"scenes: {name}: .* in the records, .* in clean_train"):
                _check(records, made[1])


@pytest.mark.parametrize("name, value", [("star_density_arcmin2", 600.0), ("star_prior", "0" * 64)])
def test_the_stars_of_the_validation_are_those_of_the_training(made, records, name, value):
    _describe(records, "dirty", "validate", lambda said: said["scenes"].update({name: value}))
    with pytest.raises(ValueError, match=f"stars: {name}: '?{value}'? in the records, .* in training"):
        _check(records, made[1])


def test_another_star_prior_stops_the_training(made, records):
    stars = {**STARS, "fitted_on": "another release"}
    with pytest.raises(ValueError, match="stars: star_prior: "):
        _check(records, made[1], stars=stars)


def test_pools_name_the_kernels_of_every_band(made, tmp_path, monkeypatch):
    pool = _write_pool(made[1], tmp_path / "pool", monkeypatch)
    assert all(Path(rotpool_path(band, pool)).is_file() for band in EUCLID.bands)
