"""One-call training, ``Model.train`` with a recipe or a data object, and the folder a run leaves behind."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.forward import ForwardModel, noise
from euclid_polish.image import Image
from euclid_polish.image.tfio import tfrecord_path, write_images
from euclid_polish.inference import ModelSpec, SuperResolver, load_model
from euclid_polish.inference.checkpoint import read_model_spec
from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.model import Model
from euclid_polish.psf import PSF
from euclid_polish.sky.generation.sersic_scenes import SersicScenes
from euclid_polish.training import run_setup
from euclid_polish.training.api import train
from euclid_polish.training.data import ArrayPairs, SimulatedPairs, TrainingData
from euclid_polish.training.origin import read_origin, write_origin
from euclid_polish.training.recipe import UNRECORDED, TrainingRecipe, check_crop
from euclid_polish.training.trainer import Trainer
from euclid_polish_lab.eval.stored_models.training_time import train_time
from euclid_polish_lab.training import log_plot
from euclid_polish_lab.web.cluster.training_curve import read_log
from euclid_polish_lab.web.helpers.remote_curves import series_from_records
from tests._inference_fixtures import save_member

CAMERA = Instrument(
    "MyCam", (Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300.0),),
    lr_scale_arcsec=0.2, hr_scale_arcsec=0.1)
KNEES = (0.1, 1.0, 100.0)
LEARNED = {"asinh_knees": KNEES, "learn_output_knee": True, "output_knee": 1.0}
#: Network settings of every output contract, with the form ``polish.json`` gives it.
CONTRACTS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "default knee": ({}, {"output": "stretched", "knees_e": (100.0,), "output_knee_e": 100.0}),
    "custom knee": ({"asinh_knee": 10.0}, {"output": "stretched", "knees_e": (10.0,), "output_knee_e": 10.0}),
    "learned output knee": (LEARNED, {"output": "electrons", "knees_e": KNEES, "output_knee_e": None,
                                      "learned_knee_bounds_e": (0.01, 1e4)}),
}


def pairs(instrument: Instrument = EUCLID, side: int = 32) -> ArrayPairs:
    """Six small noisy fields in memory."""
    rng = np.random.default_rng(0)
    bands, scale = len(instrument.bands), instrument.rebin
    hr = rng.gamma(0.3, 60.0, (6, side, side, bands))
    lr = hr.reshape(6, side // scale, scale, side // scale, scale, bands).sum(axis=(2, 4))
    return ArrayPairs(lr + rng.normal(0, 5, lr.shape), hr, validation=2, hr_crop=side // 2, instrument=instrument)


def simulated(instrument: Instrument) -> SimulatedPairs:
    forward = ForwardModel({band.name: PSF.gaussian(band.psf_fwhm_arcsec, instrument.hr_scale_arcsec)
                            for band in instrument.bands},
                           noise.GaussianNoise(sigma_e=5.0), instrument=instrument)
    return SimulatedPairs(SersicScenes(size=64, instrument=instrument), forward, validation=2,
                          crops_per_scene=4, hr_crop=32)


def recipe(steps: int = 4, **changes: Any) -> TrainingRecipe:
    return TrainingRecipe.small(steps).replace(**{"num_res_blocks": 1, "evaluate_every": 2, "seed": 3, **changes})


def weights(folder: Path) -> list[np.ndarray]:
    reader = tf.train.load_checkpoint(str(folder))
    return [reader.get_tensor(name) for name in sorted(reader.get_variable_to_shape_map())
            if name.startswith("model/")]


# -- train() ---------------------------------------------------------------- #

@dataclass
class Run:
    instrument: Instrument
    folder: Path
    model: SuperResolver
    rows: list[Any]


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory) -> Callable[[Instrument], Run]:
    """One run on simulated scenes per instrument, shared because tracing a network takes seconds."""
    @functools.cache
    def run(instrument: Instrument) -> Run:
        folder, rows = tmp_path_factory.mktemp("trained") / "run", []
        model = train(simulated(instrument), folder, recipe=recipe(), eval_callback=rows.append)
        return Run(instrument, folder, model, rows)

    return run


@pytest.mark.parametrize("instrument", [EUCLID, CAMERA], ids=["four bands", "one band"])
def test_train_on_simulated_scenes_and_load_the_folder_in_a_new_process(instrument, finished_run, tmp_path):
    run = finished_run(instrument)
    folder, model, rows = run.folder, run.model, run.rows
    assert [row["step"] for row in rows] == [2, 4]
    assert model.bands == instrument.band_names

    lr = np.random.default_rng(1).normal(0, 50, (12, 10, len(instrument.bands))).astype(np.float32)
    sr = model(Image(lr, instrument.lr_scale_arcsec, instrument.band_names, is_clean=False))
    assert sr.data.shape == (24, 20, len(instrument.bands))
    assert sr.pixel_scale_arcsec == pytest.approx(instrument.hr_scale_arcsec)

    np.save(tmp_path / "lr.npy", lr)
    code = ("import sys, numpy as np; from euclid_polish.inference import load_model; "
            "np.save(sys.argv[3], load_model(sys.argv[1])(np.load(sys.argv[2])))")
    subprocess.run([sys.executable, "-c", code, str(folder), str(tmp_path / "lr.npy"), str(tmp_path / "sr.npy")],
                   check=True, cwd=Path(__file__).parents[1], env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"})
    np.testing.assert_allclose(np.load(tmp_path / "sr.npy"), sr.data, rtol=1e-5, atol=1e-3)


def test_the_folder_records_the_instrument_and_the_data(finished_run):
    folder = finished_run(CAMERA).folder
    spec = ModelSpec.from_json((folder / "polish.json").read_text())
    assert (spec.bands_in, spec.bands_out, spec.scale, spec.pixel_scale_arcsec) == (("r",), ("r",), 2, 0.2)
    assert spec.zeropoints_ab == (pytest.approx(CAMERA["r"].sim_zeropoint_e),)
    assert spec.zeropoints_assumed is False and spec.artifact_mask is None
    assert spec.target_fwhm_arcsec == pytest.approx(simulated(CAMERA).target_fwhm_arcsec)
    origin = json.loads((folder / "origin.json").read_text())
    assert origin["data"]["source"] == "SimulatedPairs" and origin["data"]["bands"] == ["r"]
    assert origin["target_steps"] == 4 and origin["num_res_blocks"] == 1 and origin["seed"] == 3
    assert not {"hr_crop_size", "psf_warp_prob", "noise_model"} & origin.keys()     # not how these pairs are made


def test_a_run_writes_nothing_outside_its_folder(tmp_path):
    code = ("import sys, numpy as np; from euclid_polish.training import ArrayPairs, TrainingRecipe, train; "
            "hr = np.random.default_rng(0).random((3, 16, 16, 4)); "
            "data = ArrayPairs(hr.reshape(3, 8, 2, 8, 2, 4).sum(axis=(2, 4)), hr, validation=1, hr_crop=16); "
            "train(data, sys.argv[1], recipe=TrainingRecipe.small(1).replace(num_res_blocks=1, seed=3)); "
            "from euclid_polish.provenance.defaults import mint_id; "      # as every simulated image does
            "assert not mint_id().is_sentinel")
    work, folder = tmp_path / "work", tmp_path / "run"
    work.mkdir()
    subprocess.run([sys.executable, "-c", code, str(folder)], check=True, cwd=work,
                   env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])})
    assert list(work.iterdir()) == []
    record, = folder.glob("*.trainingrun.json")
    run = json.loads(record.read_text())
    assert run["seed"] == 3 and run["config"]["fields"]["data"]["source"] == "ArrayPairs"
    assert json.loads((folder / "provenance.json").read_text())["produced_by"] == run["id"]


def test_pairs_of_unknown_smoothing_record_no_target_fwhm(tmp_path):
    train(pairs(), tmp_path / "run", recipe=recipe(2))
    assert ModelSpec.from_json((tmp_path / "run" / "polish.json").read_text()).target_fwhm_arcsec is None
    assert json.loads((tmp_path / "run" / "origin.json").read_text())["target_psf_fwhm_arcsec"] is None


def test_the_folder_records_the_schedule(tmp_path):
    chosen = recipe(2, lr_peak=2e-3, loss="l1", milestones=(2,))
    train(pairs(CAMERA), tmp_path / "run", recipe=chosen)
    origin = json.loads((tmp_path / "run" / "origin.json").read_text())
    read = TrainingRecipe.from_origin(origin)
    assert read.schedule == chosen.schedule and read.execution == chosen.execution


def test_other_bands_have_their_own_columns_in_the_log(tmp_path):
    names = ("raw", "vis", "b2", "b3", "b4")    # "psnr_raw" and "psnr_vis" are columns with another meaning
    bands = tuple(Band.simple(name, 0.2, 0.5, 28.0, 100.0) for name in names)
    camera, rows = Instrument("Cam", bands, lr_scale_arcsec=0.2, hr_scale_arcsec=0.1), []
    chosen = recipe(2, evaluate_every=1)
    train(pairs(camera), tmp_path / "run", recipe=chosen, eval_callback=rows.append)
    log = tmp_path / "run" / "training_log.csv"
    columns = [f"psnr_band_{name}" for name in names]
    assert log.read_text().splitlines()[0] == (
        "step,wall_time,loss,psnr_stretched,psnr_raw,"
        "psnr_band_raw,psnr_band_vis,psnr_band_b2,psnr_band_b3,psnr_band_b4,"
        "gnorm_avg,gnorm_max,clip_norm,duration_s,combined_loss,is_baseline,"
        "full_loss,full_loss_accuracy,full_loss_nonneg,full_loss_isotropy,full_loss_equivariance")
    assert all(np.isfinite(rows[-1][name]) for name in columns)

    records = log_plot.read_training_log(str(log))      # every reader takes such a log
    assert [records[-1][name] for name in columns] == [rows[-1][name] for name in columns]
    log_plot.plot_training_log(str(log), str(tmp_path / "log.png"))
    assert plot_labels(records, tmp_path) >= set(names)
    assert [row["step"] for row in read_log(log.read_text())] == ["1", "2"]
    assert train_time(str(tmp_path / "run"))["rows"] == 2
    assert series_from_records(records)["psnr"]
    train(pairs(camera), tmp_path / "run", recipe=chosen.replace(steps=3), resume=True)
    assert not list((tmp_path / "run").glob("training_log.*.bak"))


def plot_labels(records: list[dict], folder: Path) -> set[str]:
    """The names of the curves in the plot of a training log."""
    figures = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plt, "close", figures.append)
        log_plot.plot_training_records(records, str(folder / "labels.png"))
        figure = plt.gcf()
    labels = {line.get_label().split()[0] for axes in figure.axes for line in axes.get_lines()}
    plt.close("all")
    return labels


def test_a_camera_with_equal_grids_can_be_trained(tmp_path):
    camera = CAMERA.replace(hr_scale_arcsec=0.2)
    model = train(pairs(camera), tmp_path / "run", recipe=recipe(2, icnr=True))
    assert model.spec.scale == 1
    lr = np.random.default_rng(1).normal(0, 50, (12, 10, 1)).astype(np.float32)
    assert model(lr).shape == (12, 10, 1)
    np.testing.assert_allclose(Model.load(tmp_path / "run").upsample_array(lr).reshape(12, 10, 1), model(lr),
                               rtol=1e-5, atol=1e-3)


def test_penalties_do_not_need_the_crop_of_the_recipe(tmp_path):
    chosen = recipe(1, evaluate_every=1, loss="l2", isotropy_penalty=0.5,
                    isotropy_scales=((128.0, 3.0, 21.0, 1.0),), **LEARNED)
    assert chosen.scene.hr_crop_size == 96
    train(pairs(side=256), tmp_path / "run", recipe=chosen)
    with pytest.raises(ValueError, match="must fit the 64-px training crops"):
        train(pairs(side=128), tmp_path / "other", recipe=chosen)


def test_the_seed_fixes_the_weights(tmp_path):
    for name, seed in (("a", 3), ("b", 3), ("c", 4)):
        train(simulated(CAMERA), tmp_path / name, recipe=recipe(2, seed=seed))
    a, b, c = (weights(tmp_path / name) for name in "abc")
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert any(np.any(x != y) for x, y in zip(a, c, strict=True))


def test_a_used_folder_needs_resume(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="resume=True"):
        train(pairs(CAMERA), folder, recipe=recipe())
    assert os.listdir(folder) == ["notes.txt"]


def test_resume_continues_the_run_and_keeps_its_origin(tmp_path):
    folder, rows = tmp_path / "run", []
    train(pairs(CAMERA), folder, recipe=recipe(4))
    before = read_origin(folder)
    assert before["one_shot"] is True
    train(pairs(CAMERA), folder, recipe=recipe(8), resume=True, eval_callback=rows.append)
    assert rows[-1]["step"] == 8 and rows[0]["step"] > 2
    # A longer schedule than the one the run started with: all it was started with stays, but not one_shot.
    assert read_origin(folder) == {**before, "one_shot": False}
    with pytest.raises(ValueError, match="num_res_blocks=2.*the model has 1"):
        train(pairs(CAMERA), folder, recipe=recipe(num_res_blocks=2), resume=True)


def test_resuming_on_other_data_says_what_it_relabels(tmp_path, caplog):
    folder = tmp_path / "run"
    train(pairs(CAMERA), folder, recipe=recipe(2))
    train(pairs(CAMERA), folder, recipe=recipe(2), resume=True)
    assert "the data of this run changes" not in caplog.text
    longer = CAMERA.replace(bands=(Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1,
                                               exposure_time_s=3000.0),))
    old, new = CAMERA["r"].sim_zeropoint_e, longer["r"].sim_zeropoint_e
    train(simulated(longer), folder, recipe=recipe(2), resume=True)
    assert f"changes zeropoints_ab in polish.json from ({old},) to ({new},)" in caplog.text
    assert "changes target_fwhm_arcsec in polish.json from None to" in caplog.text
    assert load_model(folder).spec.zeropoints_ab == (new,)


def test_a_run_that_would_never_validate_is_refused(tmp_path):
    with pytest.raises(ValueError, match="evaluate_every=10 is more than steps=5"):
        train(pairs(CAMERA), tmp_path / "run", recipe=recipe(5, evaluate_every=10))
    assert not (tmp_path / "run").exists()


# -- the folder of a run ---------------------------------------------------- #

@pytest.mark.parametrize(("instrument", "contract"), [
    *((EUCLID, contract) for contract in CONTRACTS), (CAMERA, "learned output knee"),
], ids=lambda value: getattr(value, "name", value))
def test_every_output_contract_can_be_loaded_and_agrees_with_the_model(instrument, contract, tmp_path):
    network, expected = CONTRACTS[contract]
    folder = tmp_path / "run"
    settings = recipe(2, **network)
    model = Model(str(folder), instrument=instrument, **settings.model_kwargs())
    model.train(data=pairs(instrument), recipe=settings)
    resolver = load_model(folder)
    assert {name: getattr(resolver.spec, name) for name in expected} == expected
    lr = np.random.default_rng(1).normal(0, 50, (12, 10, len(instrument.bands))).astype(np.float32)
    lr_image = Image(lr, instrument.lr_scale_arcsec, instrument.band_names, is_clean=False)
    own = model.upsample(lr_image)
    np.testing.assert_allclose(own.data.reshape(24, 20, -1), resolver(lr_image).data, rtol=1e-5, atol=1e-3)
    reloaded = Model.load(folder).upsample(lr_image)
    assert reloaded.band_names == instrument.band_names
    np.testing.assert_array_equal(reloaded.data, own.data)


@pytest.mark.parametrize("contract", CONTRACTS)
def test_the_knees_are_read_from_polish_json_if_there_is_no_origin(contract, tmp_path):
    settings = recipe(1, evaluate_every=1, **CONTRACTS[contract][0])
    folder = tmp_path / "run"
    train(pairs(), folder, recipe=settings)
    lr = np.random.default_rng(1).normal(0, 50, (12, 10, 4)).astype(np.float32)
    expected = Model.load(folder).upsample_array(lr)
    (folder / "origin.json").unlink()
    for path in (folder, folder / "final"):
        np.testing.assert_array_equal(Model.load(path).upsample_array(lr), expected)


def records(folder: Path) -> tuple[str, str]:
    """Two training and one validation field in the files of the generation step."""
    rng = np.random.default_rng(0)
    for split, count in (("train", 2), ("validate", 1)):
        hr = rng.gamma(0.3, 60.0, (count, 128, 128, 4)).astype(np.float32)
        lr = hr.reshape(count, 64, 2, 64, 2, 4).sum(axis=(2, 4))
        for kind, fields, scale in (("dirty", lr, 0.10), ("hr", hr, 0.05)):
            write_images([Image(field, scale, EUCLID.band_names, kind == "hr") for field in fields],
                         f"{kind}_{split}", records_dir=str(folder))
    return tfrecord_path(str(folder), "dirty_train"), tfrecord_path(str(folder), "hr_train")


def test_a_run_on_records_leaves_a_folder_that_describes_itself(tmp_path):
    folder = tmp_path / "run"
    Model(str(folder), num_res_blocks=1, asinh_knee=10.0, seed=1).train(
        *records(tmp_path), steps=2, batch_size=2, evaluate_every=1, loss_norm="l2")
    spec = load_model(folder).spec
    assert spec.knees_e == (10.0,) and spec.bands_in == EUCLID.band_names
    assert not spec.zeropoints_assumed
    origin = json.loads((folder / "origin.json").read_text())
    assert origin["op"] == "add" and origin["asinh_knee"] == 10.0 and origin["batch_size"] == 2
    assert origin["loss_norm"] == "l2"
    assert set(UNRECORDED) <= origin.keys()         # the schedule and the execution of the run
    assert (origin["evaluate_every"], origin["lr_peak"]) == (1, TrainingRecipe().schedule.lr_peak)
    fork = Model(str(tmp_path / "fork"), init_weights_from=str(folder))
    fork.train(*records(tmp_path), steps=1, batch_size=1, evaluate_every=1)
    origin = json.loads((tmp_path / "fork" / "origin.json").read_text())
    assert (origin["op"], origin["forked_from"], origin["asinh_knee"]) == ("fork", str(folder), 10.0)


def test_the_caller_can_give_the_origin_of_a_new_network(tmp_path):
    folder = tmp_path / "run"
    Model(str(folder), num_res_blocks=1).train(data=pairs(), steps=1, batch_size=1, evaluate_every=1,
                                               origin={"op": "add", "asinh_knee": None, "mine": 1})
    origin = json.loads((folder / "origin.json").read_text())
    assert list(origin) == ["op", "asinh_knee", "mine", "created_at", "commit"]
    Model(str(folder)).train(data=pairs(), steps=2, batch_size=1, evaluate_every=1, origin={"op": "other"})
    assert json.loads((folder / "origin.json").read_text()) == origin      # it says how the network started


def test_a_first_run_that_ends_without_a_checkpoint_says_nothing_about_the_next(tmp_path):
    """A folder without weights has no past, so the next run replaces what the first one wrote."""
    folder = tmp_path / "run"

    def stop(step: int, steps: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Model(str(folder), num_res_blocks=1, asinh_knee=100.0).train(
            data=pairs(), steps=3, batch_size=1, evaluate_every=3, loss_norm="l2",
            step_callback=stop, step_callback_every=1)
    assert json.loads((folder / "origin.json").read_text())["asinh_knee"] == 100.0
    model = Model(str(folder), num_res_blocks=1, asinh_knee=10.0)
    model.train(data=pairs(), steps=1, batch_size=1, evaluate_every=1)
    origin = json.loads((folder / "origin.json").read_text())
    assert (origin["asinh_knee"], origin["loss_norm"]) == (10.0, "l1")
    lr = np.random.default_rng(1).normal(0, 50, (12, 10, 4)).astype(np.float32)
    np.testing.assert_allclose(Model(str(folder)).upsample_array(lr), load_model(folder)(lr), rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize(("keyword", "hint"), [
    ("xla", "setting of that name is the keyword 'jit_compile'"), ("evaluate_evry", "did you mean 'evaluate_every'"),
    ("num_res_blocks", "belongs to the model: Model")])
def test_an_unknown_keyword_is_refused_before_a_file_is_written(tmp_path, keyword, hint):
    folder = tmp_path / "run"
    with pytest.raises(TypeError, match=f"no keyword '{keyword}'.*{hint}"):
        Model(str(folder), num_res_blocks=1).train(data=pairs(), steps=1, batch_size=1, **{keyword: True})
    assert not folder.exists()


def test_model_and_load_model_read_one_description(tmp_path):
    """polish.json is what the network was built from; an origin.json beside it may come from elsewhere."""
    folder = save_member(tmp_path / "run", "custom knee")
    read_model_spec(folder).save(folder)
    write_origin(folder, {"op": "add", "asinh_knee": 100.0})
    assert Model.load(folder).network_settings.asinh_knee == load_model(folder).spec.knees_e[0] == 30.0


def _write(folder: Path, **settings: Any) -> ModelSpec:
    run_setup.write_run_files(
        str(folder), TrainingRecipe().replace(**settings), EUCLID, forked_from=None, record={}, new=True,
        learned_knee_bounds=None, data=None)
    return ModelSpec.from_json((folder / "polish.json").read_text())


def test_a_network_trained_with_the_artifact_mask_warns_once_that_model_does_not_apply_it(tmp_path, caplog):
    folder = save_member(tmp_path / "run", "default knee")
    Model.load(folder)
    assert "does not mask" not in caplog.text
    (folder / "origin.json").write_text(json.dumps({"nisp_artefacts_input_version": "v2"}))
    Model.load(folder)
    assert caplog.text.count("does not mask its input") == 1
    read_model_spec(folder).save(folder)        # a newer member has polish.json too
    (folder / "origin.json").unlink()
    Model.load(folder)
    assert caplog.text.count("does not mask its input") == 2


def test_the_artifact_mask_is_recorded_when_training_used_it(tmp_path):
    used = _write(tmp_path / "used", forward_onthefly=True, nisp_artefacts="mask")
    assert used.artifact_mask is not None
    assert json.loads((tmp_path / "used" / "origin.json").read_text())["nisp_artefacts_input_version"] \
        == used.artifact_mask
    assert _write(tmp_path / "off", forward_onthefly=True, nisp_artefacts="off").artifact_mask is None


def test_a_folder_with_a_checkpoint_but_no_origin_gets_none(tmp_path):
    """How an old network started is not known, and a guess would be read as a fact."""
    folder = tmp_path / "run"
    Model(str(folder), num_res_blocks=1).train(data=pairs(), steps=1, batch_size=1, evaluate_every=1)
    (folder / "origin.json").unlink()
    Model(str(folder)).train(data=pairs(), steps=2, batch_size=1, evaluate_every=1)
    assert not (folder / "origin.json").exists()


# -- Model.train with a recipe or data --------------------------------------- #

def test_a_recipe_excludes_keywords_that_it_holds(tmp_path):
    model = Model(str(tmp_path), **recipe().model_kwargs())
    for clash in ({"steps": 5}, {"loss_norm": "l2"}, {"isotropy_knee": 0.1}, {"evaluate_every": 1}):
        with pytest.raises(ValueError, match=f"{next(iter(clash))}.*recipe.replace"):
            model.train(data=pairs(), recipe=recipe(), **clash)


def test_data_excludes_files_and_settings_of_the_euclid_examples(tmp_path):
    model = Model(str(tmp_path), num_res_blocks=1)
    with pytest.raises(ValueError, match="not both"):
        model.train("a_train.tfrecord", "b_train.tfrecord", data=pairs())
    for nothing in ({}, {"lr_path": "a_train.tfrecord"}):
        with pytest.raises(ValueError, match="lr_path and hr_path, or data"):
            model.train(**nothing)
    with pytest.raises(ValueError, match="psf_warp_prob.*data object makes the examples"):
        model.train(data=pairs(), psf_warp_prob=0.5)


def test_settings_of_the_recipe_that_data_decides_are_named(tmp_path, capsys):
    settings, _ = run_setup.resolve_settings(recipe(hr_crop_size=64), {}, network=TrainingRecipe().network, data={})
    assert settings.hr_crop_size == run_setup.TrainSettings.hr_crop_size
    assert "unused settings of the recipe: hr_crop_size" in capsys.readouterr().out


def test_settings_that_the_data_shares_with_the_recipe_are_not_named(capsys):
    chosen = recipe(hr_crop_size=32, crops_per_field=4, target_psf_fwhm_arcsec=0.1, smooth_light_prob=0.5,
                    forward_onthefly=True)
    plain = chosen.replace(smooth_light_prob=0.0, forward_onthefly=False)
    data = {"hr_crop": 32, "crops_per_scene": 4, "target_fwhm_arcsec": 0.1}
    run_setup.resolve_settings(chosen, {}, network=TrainingRecipe().network, data=data)
    assert "unused settings of the recipe: forward_onthefly, smooth_light_prob\n" in capsys.readouterr().out
    run_setup.resolve_settings(plain, {}, network=TrainingRecipe().network, data=data)
    assert capsys.readouterr().out == ""
    run_setup.resolve_settings(plain, {}, network=TrainingRecipe().network, data={**data, "hr_crop": 64})
    assert "unused settings of the recipe: hr_crop_size\n" in capsys.readouterr().out


def test_penalties_are_recorded_for_crops_that_are_larger_than_those_of_a_recipe(tmp_path):
    scales = ((512.0, 3.0, 21.0, 1.0),)
    chosen = TrainingRecipe().replace(isotropy_penalty=0.1, isotropy_scales=scales, **LEARNED)
    check_crop(chosen.penalties, 512, 2)
    run_setup.write_run_files(
        str(tmp_path), chosen, EUCLID, forked_from=None, record={}, new=True, learned_knee_bounds=(0.01, 1e4),
        data={"hr_crop": 512})
    assert json.loads((tmp_path / "origin.json").read_text())["isotropy_scales"] == [list(scales[0])]


def test_penalties_that_need_electrons_work_with_data(tmp_path):
    network = {"asinh_knees": KNEES, "learn_output_knee": True, "output_knee": 1.0}
    tiles = tmp_path / "tiles.npy"
    np.save(tiles, np.random.default_rng(2).normal(0, 5, (2, 20, 20, 4)).astype(np.float32))
    model = Model(str(tmp_path / "run"), num_res_blocks=1, seed=1, **network)
    model.train(data=pairs(), steps=2, batch_size=2, evaluate_every=1, loss_norm="l2", loss_floor=0.5,
                isotropy_penalty=0.1, isotropy_scales=((16, 2, 8),),
                real_equivariance=0.1, real_equivariance_tiles=str(tiles), real_equivariance_mask=(1, 0))
    origin = json.loads((tmp_path / "run" / "origin.json").read_text())
    assert origin["isotropy_penalty"] == 0.1 and origin["real_equivariance"] == 0.1
    assert load_model(tmp_path / "run").spec.output == "electrons"


def test_settings_that_do_not_fit_the_data_are_refused(tmp_path):
    learned = Model(str(tmp_path / "a"), num_res_blocks=1, **LEARNED)
    with pytest.raises(ValueError, match=r"windows \[64\] must fit the 16-px"):
        learned.train(data=pairs(), isotropy_penalty=0.1, isotropy_scales=((64, 3, 21),))
    with pytest.raises(ValueError, match="isotropy_penalty=0.1 needs a learned output knee"):
        Model(str(tmp_path / "b"), num_res_blocks=1).train(data=pairs(), isotropy_penalty=0.1)
    with pytest.raises(ValueError, match=r"bands \('r',\).*instrument=data.instrument"):
        Model(str(tmp_path / "b"), num_res_blocks=1).train(data=pairs(CAMERA))
    camera = Model(str(tmp_path / "c"), num_res_blocks=1, instrument=CAMERA, **LEARNED)
    with pytest.raises(ValueError, match="sky noise mer_rms_e.* r has none"):
        camera.train(data=pairs(CAMERA), loss_floor=1.0)


def test_batches_of_another_shape_are_refused(tmp_path):
    class Wrong(TrainingData):
        instrument = EUCLID

        def train_dataset(self, *, batch_size, seed=None):
            return pairs().train_dataset(batch_size=batch_size, seed=seed).map(lambda lr, hr: (hr, hr))

        def validation_dataset(self, *, batch_size):
            return pairs().validation_dataset(batch_size=batch_size)

    with pytest.raises(ValueError, match=r"Wrong.train_dataset must yield \(lr, hr\)"):
        Model(str(tmp_path), num_res_blocks=1).train(data=Wrong(), steps=1)


def _no_shape(x: tf.Tensor) -> tf.Tensor:
    return tf.numpy_function(lambda value: value, [x], tf.float32)


@pytest.mark.parametrize(("change", "message"), [
    (lambda data: data.as_numpy_iterator(), "must return a tf.data.Dataset, got "),
    (lambda data: data.map(lambda lr, hr: (_no_shape(lr), _no_shape(hr))), r"must yield \(lr, hr\)"),
    (lambda data: data.map(lambda lr, hr: tuple(tf.ensure_shape(_no_shape(x), (2, None, None, 4))
                                                for x in (lr, hr))), "one size, with a static shape.*ensure_shape"),
    (lambda data: data.map(lambda lr, hr: (tf.cast(lr, tf.float64), hr)), "float32"),
    (lambda data: data.unbatch(), r"shapes \(B, h, w, 4\)"),
    (lambda data: data.map(lambda lr, hr: {"lr": lr, "hr": hr}), r"must yield \(lr, hr\)"),
    (lambda data: data.take(3), r"ends after 3 batches, but the run has 5 steps.*\.repeat\(\)"),
], ids=["no dataset", "no rank", "no static shape", "float64", "no batches", "dict", "finite"])
def test_a_wrong_training_dataset_is_named(change, message, tmp_path):
    class Wrong(TrainingData):
        instrument = EUCLID

        def train_dataset(self, *, batch_size, seed=None):
            return change(pairs().train_dataset(batch_size=batch_size, seed=seed))

        def validation_dataset(self, *, batch_size):
            return pairs().validation_dataset(batch_size=batch_size)

    with pytest.raises(ValueError, match=f"Wrong.train_dataset .*{message}"):
        Model(str(tmp_path), num_res_blocks=1).train(data=Wrong(), steps=5, batch_size=2)


# -- knees of other instruments ---------------------------------------------- #

def test_bands_set_the_knee_of_a_new_network(tmp_path):
    red = Band.simple("r", 0.2, 0.7, 28.1, 300.0, stretch_scale_e=25.0)
    blue = Band.simple("b", 0.2, 0.7, 28.1, 300.0, stretch_scale_e=50.0)
    model = Model(str(tmp_path), num_res_blocks=1, instrument=CAMERA.replace(bands=(red,)))
    assert model.network_settings.asinh_knee == 25.0
    with pytest.raises(ValueError, match=r"different stretch scales \[25.0, 50.0\]"):
        Model(str(tmp_path), num_res_blocks=1, instrument=CAMERA.replace(bands=(red, blue)))


@pytest.mark.parametrize("knee, same", [(None, True), (100.0, True), (10.0, False)])
def test_validation_reads_stretched_images_with_the_knee_it_is_given(knee, same, tmp_path):
    """Without the knee, the trainer assumes the default one, and the PSNR in electrons is wrong."""
    net = Model(str(tmp_path / "net"), num_res_blocks=1, seed=1)._tf_model
    rng = np.random.default_rng(0)
    batch = (rng.normal(0, 1, (1, 8, 8, 4)).astype(np.float32), rng.normal(0, 1, (1, 16, 16, 4)).astype(np.float32))
    data = tf.data.Dataset.from_tensors(batch)
    default = Trainer(net, checkpoint_dir=str(tmp_path / "a")).evaluate(data)
    given = Trainer(net, checkpoint_dir=str(tmp_path / "b"), asinh_knee=knee).evaluate(data)
    assert float(given["psnr_stretched"]) == pytest.approx(float(default["psnr_stretched"]))
    assert (float(given["psnr_raw"]) == pytest.approx(float(default["psnr_raw"]), rel=1e-6)) is same
