"""What record files say about their observation, and the check of live training against it."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.forward import observation_config
from euclid_polish.forward.record_sets import observation, request
from euclid_polish.forward.record_sets.observation import (
    RecordedObservation,
    describe_observation,
    observation_differences,
    read_recorded_observation,
    recorded_test_sources,
)
from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun, SplitRequest
from euclid_polish.image import Image
from euclid_polish.image.tfio import open_writer
from euclid_polish.provenance.records import ConfigSnapshot, Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish.sky.generation.gen_provenance import (
    GenerateAndConvolveProvenanceConfig,
    begin_generation_run,
)
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from euclid_polish.training.forward_onthefly import live_observation
from euclid_polish.training.settings import ObservationSettings
from euclid_polish_lab.training import members
from euclid_polish_lab.training.members import (
    MemberTrainSpec,
    require_matching_test_sources,
    require_validation_of_the_live_observation,
)

LIVE = ObservationSettings(forward_onthefly=True)


@pytest.fixture
def store(tmp_path, monkeypatch) -> ProvStore:
    store = ProvStore(str(tmp_path / "prov"))
    monkeypatch.setattr(observation, "default_store", lambda: store)
    monkeypatch.setattr(request, "make_generation_context",
                        lambda cfg, seed=None: begin_generation_run(store, cfg, seed=seed))
    return store


def _run(folder, config: ObservationSimulatorConfig, **models) -> RecordRun:
    setup = ModelSetup(scenes=SkySimulatorConfig(image_size=96), observation=config, population=None,
                       psf_dir=str(folder), **models)
    return RecordRun(records_dir=str(folder), splits=SplitRequest({"validate": 1}), models=setup, seed=1,
                     log=lambda _line: None)


def _write(folder, kind: str, stamp: Stamp | None) -> str:
    image = Image(data=np.zeros((8, 8, 4), np.float32), pixel_scale_arcsec=0.1,
                  band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=False)
    image.stamp = stamp
    with open_writer(f"{kind}_validate", records_dir=str(folder)) as writer:
        writer.write(image, index=0)
    return writer.path


def _record(folder, run: RecordRun, kind: str = "dirty", *, observes: bool = True) -> str:
    """One record of a run, with the description that the run writes next to it."""
    context = run.provenance(run.models.observation if observes else run.models.scenes, observes=observes)
    assert context is not None
    path = _write(folder, kind, context.stamp(kind, "validate"))
    context.finalize(kind, "validate", path)
    return path


# -- what a file says -- #

def test_a_file_says_its_whole_observation_without_the_store(tmp_path, store, monkeypatch):
    config = observation_config("training", psf_warp_alpha_max=7.0, blank_pixels="q1")
    path = _record(tmp_path, _run(tmp_path, config, test_sources="held_out"))
    monkeypatch.setattr(observation, "default_store", lambda: ProvStore(str(tmp_path / "elsewhere")))
    recorded = read_recorded_observation(path)
    assert recorded == RecordedObservation(describe_observation(config), "held_out", complete=True)
    assert recorded.settings["psf_warp_alpha_max"] == 7.0 and recorded.settings["blank_pixels"] == "q1"
    assert recorded.settings.keys() == ConfigSnapshot.from_dataclass(config).fields.keys()
    assert recorded_test_sources(path) == "held_out"


def test_scenes_say_only_their_sources(tmp_path, store):
    path = _record(tmp_path, _run(tmp_path, ObservationSimulatorConfig()), "clean", observes=False)
    [sidecar] = tmp_path.glob("*artifact.json")
    assert "observation" not in json.loads(sidecar.read_text())["descriptors"]
    assert recorded_test_sources(path) == "shared"


@pytest.mark.parametrize("nested", [False, True])
def test_an_older_file_is_read_from_the_description_of_its_run(tmp_path, store, nested):
    config = ObservationSimulatorConfig(psf_warp_prob=1.0, psf_warp_alpha_max=5.0)
    produced_with = (GenerateAndConvolveProvenanceConfig(generation=SkySimulatorConfig(), observation=config)
                     if nested else config)
    context = begin_generation_run(store, produced_with, seed=1)
    path = _write(tmp_path, "dirty", context.stamp("dirty", "validate"))
    context.finalize("dirty", "validate", path)
    recorded = read_recorded_observation(path)
    assert recorded is not None and not recorded.complete and recorded.test_sources == "shared"
    assert recorded.settings["psf_warp_alpha_max"] == 5.0


def test_a_file_without_a_known_run_says_nothing(tmp_path, store):
    assert read_recorded_observation(_write(tmp_path, "dirty", None)) is None
    assert recorded_test_sources(_write(tmp_path, "dirty", None)) == "shared"


# -- comparison -- #

def test_generation_and_live_training_observe_alike_by_default():
    assert observation_differences(describe_observation(observation_config("training")),
                                   live_observation(LIVE)) == []


def test_every_differing_setting_is_named():
    records = describe_observation(observation_config(
        "training", psf_warp_alpha_max=20.0, blank_pixels="q1", star_positions="exact"))
    lines = observation_differences(records, live_observation(LIVE))
    assert [line.split(":")[0] for line in lines] == ["psf_warp_alpha_max", "blank_pixels", "star_positions"]
    assert lines[0] == "psf_warp_alpha_max: 20.0 in the records, 5.0 in training"


def test_a_setting_that_the_records_do_not_have_is_off():
    records = describe_observation(observation_config("training"))
    del records["star_positions"]
    assert observation_differences(records, live_observation(LIVE)) == []
    [line] = observation_differences(records, live_observation(replace(LIVE, star_positions="exact")))
    assert line == "star_positions: 'nearest_pixel' in the records, 'exact' in training"


def test_settings_that_do_nothing_are_no_difference():
    live = live_observation(LIVE)
    assert live.blank_pixels
    masked = describe_observation(live) | {"saturation_mask_prob": 0.2}
    assert observation_differences(masked, live) == []
    without_blanks = live_observation(replace(LIVE, blank_pixels="off", saturation_mask_prob=0.4))
    [line] = observation_differences(describe_observation(without_blanks) | {"saturation_mask_prob": 0.2},
                                     without_blanks)
    assert line.startswith("saturation_mask_prob")
    still = live_observation(replace(LIVE, psf_warp_prob=0.0))
    assert observation_differences(describe_observation(still) | {"psf_warp_alpha_max": 20.0}, still) == []


def test_more_varied_training_noise_is_no_difference():
    live = live_observation(replace(LIVE, noise_texture_jitter=True))
    records = describe_observation(observation_config("training"))
    assert observation_differences(records, live) == []
    [line] = observation_differences(records, live, ignore=())
    assert line.startswith("noise_texture_exposures")


# -- the check before a run -- #

def _spec(**settings) -> MemberTrainSpec:
    return MemberTrainSpec(**{"name": "member_01", "seed": 1, "target_steps": 10, "forward_onthefly": True,
                              **settings})


def _records(monkeypatch, recorded: RecordedObservation | None) -> None:
    monkeypatch.setattr(members, "_recorded_observation", lambda _path: recorded)


def test_records_that_match_pass_in_silence(monkeypatch, capsys):
    _records(monkeypatch, RecordedObservation(
        describe_observation(observation_config("training")), "shared", complete=True))
    require_validation_of_the_live_observation([_spec()], "dirty_validate")
    assert capsys.readouterr().out == ""


def test_records_that_say_another_observation_stop_the_run(monkeypatch, capsys):
    settings = describe_observation(observation_config("training", psf_warp_alpha_max=20.0, blank_pixels="q1"))
    _records(monkeypatch, RecordedObservation(settings, "shared", complete=True))
    with pytest.raises(ValueError) as error:
        require_validation_of_the_live_observation([_spec()], "dirty_validate")
    assert "member_01: psf_warp_alpha_max: 20.0 in the records, 5.0 in training" in str(error.value)
    assert "member_01: blank_pixels: 'q1' in the records, 'dr1_light2' in training" in str(error.value)
    require_validation_of_the_live_observation([_spec()], "dirty_validate", allow_mismatch=True)
    assert "psf_warp_alpha_max: 20.0" in capsys.readouterr().out


def test_older_records_only_warn(monkeypatch, capsys):
    settings = describe_observation(observation_config("training", psf_warp_alpha_max=20.0))
    _records(monkeypatch, RecordedObservation(settings, "shared", complete=False))
    require_validation_of_the_live_observation([_spec()], "dirty_validate")
    assert "psf_warp_alpha_max: 20.0 in the records" in capsys.readouterr().out
    _records(monkeypatch, None)
    require_validation_of_the_live_observation([_spec()], "dirty_validate")
    assert "does not say how it was observed" in capsys.readouterr().out


def test_record_only_training_is_not_compared(monkeypatch):
    monkeypatch.setattr(members, "_recorded_observation", lambda _path: pytest.fail("read"))
    monkeypatch.setattr(members, "_test_sources", lambda _path: pytest.fail("read"))
    specs = [SimpleNamespace(forward_onthefly=False)]
    require_validation_of_the_live_observation(specs, "dirty_validate")     # type: ignore[arg-type]
    require_matching_test_sources(specs, ["clean_train"])                   # type: ignore[arg-type]


def test_training_and_records_have_to_hold_out_the_same(monkeypatch):
    said = {"clean_train": "held_out", "dirty_validate": "held_out"}
    monkeypatch.setattr(members, "_test_sources", said.__getitem__)
    require_matching_test_sources([_spec(test_sources="held_out")], said)
    with pytest.raises(ValueError, match="test_sources='shared', but clean_train was generated with 'held_out'"):
        require_matching_test_sources([_spec()], said)
    said["clean_train"] = "shared"
    with pytest.raises(ValueError, match="test_sources='held_out', but clean_train"):
        require_matching_test_sources([_spec(test_sources="held_out")], said)
