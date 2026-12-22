"""Live training can turn on every correction of the observation, and then observes as the records do."""

from __future__ import annotations

import json
from dataclasses import fields, replace

import numpy as np
import pytest

from euclid_polish.forward.record_sets import provenance
from euclid_polish.forward.record_sets.provenance import record_psf_wings
from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun, SplitRequest
from euclid_polish.image import Image
from euclid_polish.image.tfio import write_images
from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.settings import get_settings
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish.training import run_setup
from euclid_polish.training.forward_onthefly import OnTheFlyForward, live_observation
from euclid_polish.training.settings import FACTS, ObservationSettings
from euclid_polish_lab.training import members
from euclid_polish_lab.training.members import MemberTrainSpec, continue_identity
from scripts import train_ensemble
from scripts.run_pipeline import _observation_config_from_args
from scripts.run_pipeline import parse_args as parse_run_args
from tests.test_forward_onthefly import _stellar_prior_payload

#: Every correction with its value in records that do not name it, and with the values that turn it on.
SWITCHES = {
    "lr_pixels": ("sum", ("center",)),
    "source_noise": ("photon", ("mer_rms", "smooth_light")),
    "defect_rates": ("nominal", ("measured",)),
    "psf_warp_center": ("free", ("core",)),
    "psf_negative_pixels": ("clip", ("keep",)),
    "psf_wings": ("as_measured", ("halo_matched",)),
}
CASES = [{}, *({name: value} for name, (_, values) in SWITCHES.items() for value in values),
         {name: values[-1] for name, (_, values) in SWITCHES.items()}]


def flags(settings: dict[str, str]) -> list[str]:
    return [part for name, value in settings.items() for part in ("--" + name.replace("_", "-"), value)]


def kernels(*, signed: bool = False) -> dict[str, PSFSet]:
    sets = {band.name: PSFSet.from_psfs([PSF.gaussian(band.psf_fwhm_arcsec, EUCLID.hr_scale_arcsec, 31)])
            for band in EUCLID.bands}
    return {name: one.as_signed() for name, one in sets.items()} if signed else sets


@pytest.mark.parametrize("settings", CASES, ids=lambda case: "+".join(case.values()) or "off")
def test_live_training_observes_as_the_records_with_the_same_settings(tmp_path, settings):
    args = parse_run_args(flags(settings))
    run = RecordRun(records_dir=str(tmp_path), splits=SplitRequest({"test": 1}), seed=1, log=print,
                    models=ModelSetup(scenes=SkySimulatorConfig(), population=None, psf_dir=str(tmp_path),
                                      observation=_observation_config_from_args(args), psf_wings=args.psf_wings))
    recorded = run.models.observation
    live = ObservationSettings(forward_onthefly=True, **settings)
    for item in fields(ObservationSimulatorConfig):
        assert getattr(live_observation(live), item.name) == getattr(recorded, item.name), item.name

    sets = kernels(signed=live.keeps_negative_pixels)
    spec = MemberTrainSpec(name="m", seed=1, target_steps=10, forward_onthefly=True, **settings)
    assert live_observation(spec) == recorded
    forward = run_setup.live_forward(
        run_setup_settings(spec), sets, "kernels", seed=1, scale=2)
    assert forward._sim.config == recorded


def run_setup_settings(spec: MemberTrainSpec):
    """The settings that ``Model.train`` hands to the live forward model."""
    recipe = spec.recipe().settings()
    return run_setup.TrainSettings(**{
        **{item.name: recipe[item.name] for item in fields(run_setup.TrainSettings) if item.name in recipe},
        "star_prior_payload": _stellar_prior_payload()})


@pytest.mark.parametrize("name", SWITCHES)
def test_a_run_names_the_switch_and_an_old_file_means_off(tmp_path, name):
    off, (*_, on) = SWITCHES[name]
    assert getattr(ObservationSettings(), name) == FACTS[name].absent == off
    assert ObservationSettings(forward_onthefly=True).record()[name] == off
    assert ObservationSettings(forward_onthefly=True, **{name: on}).record()[name] == on
    assert name not in ObservationSettings().record()
    with pytest.raises(ValueError, match="forward_onthefly"):
        ObservationSettings(**{name: on})

    argv = ["--count", "1", "--steps", "10", "--forward-onthefly", "1", *flags({name: on})]
    spec = train_ensemble.build_specs(train_ensemble.parse_args(argv), str(tmp_path / "new"))[0]
    assert getattr(spec, name) == on and f"{name}={on}" in spec.describe()
    argv = [*argv[:-2], "--member-spec", json.dumps([{name: on}])]
    spec = train_ensemble.build_specs(train_ensemble.parse_args(argv), str(tmp_path / "other"))[0]
    assert getattr(spec, name) == on
    old = tmp_path / "member_300"
    old.mkdir()
    (old / "origin.json").write_text(json.dumps({"seed": 1, "forward_onthefly": True}))
    assert continue_identity("member_300", str(old), {}, {})[name] == off


def test_matched_wings_keep_the_negative_pixels():
    """The subtraction leaves noise of both signs, and clipping it would bring the halo back."""
    settings = ObservationSettings(forward_onthefly=True, psf_wings="halo_matched")
    assert settings.psf_negative_pixels == "keep"
    assert settings.record()["psf_negative_pixels"] == "keep"


def test_live_training_refuses_kernels_that_were_clipped():
    options = {"inject_stars": False, "psf_negative_pixels": "keep"}
    with pytest.raises(ValueError, match="--keep-negative-pixels"):
        OnTheFlyForward(kernels(), **options)
    assert OnTheFlyForward(kernels(signed=True), **options)._sim.config.psf_negative_pixels == "keep"


def test_live_training_refuses_signed_kernels_that_it_would_record_as_clipped():
    spec = MemberTrainSpec(name="m", seed=1, target_steps=10, forward_onthefly=True)
    with pytest.raises(ValueError, match="psf_negative_pixels='keep'"):
        run_setup.live_forward(run_setup_settings(spec), kernels(signed=True), "kernels", seed=1, scale=2)


def test_a_centered_warp_above_its_limit_is_refused_with_the_settings():
    with pytest.raises(ValueError, match="at most 20"):
        ObservationSettings(forward_onthefly=True, psf_warp_center="core", psf_warp_alpha_max=30.0)


def test_validation_records_must_have_the_wings_of_the_run(monkeypatch):
    recorded = {"validate": "as_measured"}
    monkeypatch.setattr(members, "record_psf_wings", recorded.__getitem__)
    live = {"seed": 1, "target_steps": 10, "forward_onthefly": True}
    plain = MemberTrainSpec(name="plain", **live)
    matched = MemberTrainSpec(name="matched", psf_wings="halo_matched", **live)
    members.require_matching_psf_wings([plain], "validate")
    with pytest.raises(ValueError, match="matched.*'halo_matched'.*'as_measured'"):
        members.require_matching_psf_wings([plain, matched], "validate")
    recorded["validate"] = "halo_matched"
    members.require_matching_psf_wings([matched], "validate")
    members.require_matching_psf_wings([MemberTrainSpec(name="stored", seed=1, target_steps=10)], "validate")


def test_a_record_file_names_the_wings_of_its_kernels(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "default_store", lambda: ProvStore(str(tmp_path / "another store")))
    image = Image(np.ones((4, 4, 4), np.float32), 0.1, band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=False)
    for wings in ("as_measured", "halo_matched"):
        context = begin_generation_run(ProvStore(str(tmp_path / "store")), SkySimulatorConfig())
        context.descriptors["psf_wings"] = wings
        folder = tmp_path / wings
        path = write_images([replace(image, stamp=context.stamp("dirty", "validate"))], name="dirty_validate",
                            records_dir=str(folder))
        assert record_psf_wings(path) == "as_measured"      # nothing describes the file yet
        context.finalize("dirty", "validate", path)
        assert record_psf_wings(path) == wings
    assert record_psf_wings(write_images([image], name="older", records_dir=str(tmp_path))) == "as_measured"


def test_a_run_reads_the_rotation_pools_of_the_folder_it_names(tmp_path, monkeypatch):
    """Pools with corrected kernels are not in the folder that the settings name."""
    read = []
    monkeypatch.setattr(train_ensemble, "build_specs",
                        lambda args, base: [MemberTrainSpec(name="m", seed=1, target_steps=10)])
    monkeypatch.setattr(train_ensemble, "stage_records", lambda folder, names, on_log: folder)
    monkeypatch.setattr(train_ensemble, "train_members",
                        lambda *args, **options: read.append(get_settings().path("euclid_psf_dir")))
    for name in ("_check_records", "_check_noise_models", "_star_prior"):
        monkeypatch.setattr(train_ensemble, name, lambda args, specs: None)
    usual = get_settings().path("euclid_psf_dir")
    for more in ([], ["--psf-dir", str(tmp_path)]):
        monkeypatch.setattr("sys.argv", ["train_ensemble.py", "--base-dir", str(tmp_path), *more])
        train_ensemble.main()
    assert [str(folder) for folder in read] == [str(usual), str(tmp_path)]
    assert get_settings().path("euclid_psf_dir") == usual
