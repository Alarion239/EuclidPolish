"""What record files say about their observation, and the check of live training against it."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from euclid_polish.forward import observation_config
from euclid_polish.forward.record_sets import description, observation, request
from euclid_polish.forward.record_sets.description import (
    MissingDescriptionError,
    RecordedScenes,
    describe_scenes,
)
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
from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from euclid_polish.tng.settings import TNGSettings
from euclid_polish.training.forward_onthefly import describe_live_observation, live_observation
from euclid_polish.training.settings import FACTS, ObservationSettings
from euclid_polish_lab.training import members
from euclid_polish_lab.training.members import (
    MemberTrainSpec,
    require_matching_test_sources,
    require_validation_of_the_live_observation,
)

LIVE = ObservationSettings(forward_onthefly=True)


@pytest.fixture(autouse=True)
def no_kernels(monkeypatch):
    """The kernels have tests of their own; here no folder of this machine is read."""
    monkeypatch.setattr(members, "kernel_fingerprints", lambda *_args, **_options: {})


def _described(config: ObservationSimulatorConfig) -> dict[str, Any]:
    return describe_observation(config, psf_wings="as_measured")


AS_TRAINED = RecordedObservation(_described(observation_config("training")), "shared", complete=True, psf_kernels={})
SCENES = RecordedScenes(describe_scenes(SkySimulatorConfig(image_size=96), None), complete=True)


def _scenes(**settings) -> RecordedScenes:
    return RecordedScenes(describe_scenes(SkySimulatorConfig(image_size=96, **settings), None), complete=True)


@pytest.fixture
def store(tmp_path, monkeypatch) -> ProvStore:
    store = ProvStore(str(tmp_path / "prov"))
    for module in (observation, description):
        monkeypatch.setattr(module, "default_store", lambda: store)
    monkeypatch.setattr(request, "held_out_clusters", lambda _folder: [[60.0, -47.0]])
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
    for module in (observation, description):
        monkeypatch.setattr(module, "default_store", lambda: ProvStore(str(tmp_path / "elsewhere")))
    recorded = read_recorded_observation(path)
    assert recorded == RecordedObservation(_described(config), "held_out", complete=True, psf_kernels={})
    assert recorded is not None
    assert recorded.settings["psf_warp_alpha_max"] == 7.0 and recorded.settings["blank_pixels"] == "q1"
    assert recorded.settings.keys() == {*ConfigSnapshot.from_dataclass(config).fields, "psf_wings"}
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
    assert observation_differences(_described(observation_config("training")),
                                   describe_live_observation(LIVE)) == []


def test_every_differing_setting_is_named():
    records = _described(observation_config(
        "training", psf_warp_alpha_max=20.0, blank_pixels="q1", star_positions="exact"))
    lines = observation_differences(records, describe_live_observation(LIVE))
    assert [line.split(":")[0] for line in lines] == ["psf_warp_alpha_max", "blank_pixels", "star_positions"]
    assert lines[0] == "psf_warp_alpha_max: 20.0 in the records, 5.0 in training"


def test_a_setting_that_the_records_do_not_have_is_off():
    records = _described(observation_config("training"))
    del records["star_positions"]
    assert observation_differences(records, describe_live_observation(LIVE)) == []
    [line] = observation_differences(records, describe_live_observation(replace(LIVE, star_positions="exact")))
    assert line == "star_positions: 'nearest_pixel' in the records, 'exact' in training"


def test_settings_that_do_nothing_are_no_difference():
    live = live_observation(LIVE)
    assert live.blank_pixels
    masked = _described(live) | {"saturation_mask_prob": 0.2}
    assert observation_differences(masked, _described(live)) == []
    without_blanks = live_observation(replace(LIVE, blank_pixels="off", saturation_mask_prob=0.4))
    [line] = observation_differences(_described(without_blanks) | {"saturation_mask_prob": 0.2},
                                     _described(without_blanks))
    assert line.startswith("saturation_mask_prob")
    still = live_observation(replace(LIVE, psf_warp_prob=0.0))
    assert observation_differences(_described(still) | {"psf_warp_alpha_max": 20.0}, _described(still)) == []


def test_more_varied_training_noise_is_no_difference():
    live = live_observation(replace(LIVE, noise_texture_jitter=True))
    records = _described(observation_config("training"))
    assert observation_differences(records, _described(live)) == []
    [line] = observation_differences(records, _described(live), ignore=())
    assert line.startswith("noise_texture_exposures")


# -- the check before a run -- #

def _spec(**settings) -> MemberTrainSpec:
    return MemberTrainSpec(**{"name": "member_01", "seed": 1, "target_steps": 10, "forward_onthefly": True,
                              **settings})


def _records(monkeypatch, recorded: RecordedObservation | None,
             scenes: dict[str, RecordedScenes] | None = None) -> None:
    monkeypatch.setattr(members, "_recorded_observation", lambda _path: recorded)
    monkeypatch.setattr(members, "_recorded_scenes",
                        (scenes or dict.fromkeys(("clean_train", "dirty_validate"), SCENES)).__getitem__)


def test_records_that_match_pass_in_silence(monkeypatch, capsys):
    _records(monkeypatch, AS_TRAINED)
    require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")
    assert capsys.readouterr().out == ""


def test_records_that_say_another_observation_stop_the_run(monkeypatch, capsys):
    settings = _described(observation_config("training", psf_warp_alpha_max=20.0, blank_pixels="q1"))
    _records(monkeypatch, RecordedObservation(settings, "shared", complete=True))
    with pytest.raises(ValueError) as error:
        require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")
    assert "member_01: psf_warp_alpha_max: 20.0 in the records, 5.0 in training" in str(error.value)
    assert "member_01: blank_pixels: 'q1' in the records, 'dr1_light2' in training" in str(error.value)
    require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate", allow_mismatch=True)
    assert "psf_warp_alpha_max: 20.0" in capsys.readouterr().out


def test_older_records_only_warn(monkeypatch, capsys):
    settings = _described(observation_config("training", psf_warp_alpha_max=20.0))
    _records(monkeypatch, RecordedObservation(settings, "shared", complete=False))
    require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")
    assert "psf_warp_alpha_max: 20.0 in the records" in capsys.readouterr().out
    _records(monkeypatch, None)
    require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")
    assert "does not say how it was observed" in capsys.readouterr().out


@pytest.mark.parametrize("name, setting", [
    ("vis_aperture", {"vis_aperture": "star_growth"}),
    ("tng.halflight_radius", {"tng": TNGSettings(halflight_radius="from_center")}),
])
def test_scenes_of_other_settings_than_the_validation_stop_the_run(monkeypatch, capsys, name, setting):
    for training, validation in ((_scenes(**setting), SCENES), (SCENES, _scenes(**setting)),
                                 (_scenes(**setting), RecordedScenes({}, complete=False))):
        _records(monkeypatch, AS_TRAINED, {"clean_train": training, "dirty_validate": validation})
        with pytest.raises(ValueError, match=f"scenes: {name}: .* in the records, .* in clean_train"):
            require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")
    require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate", allow_mismatch=True)
    assert name in capsys.readouterr().out


def test_bright_stars_in_the_field_have_to_be_in_both(monkeypatch, capsys):
    spec = _spec(bright_stars="infield=9")
    _records(monkeypatch, AS_TRAINED)
    with pytest.raises(ValueError, match="member_01: infield_bright_stars: False in the records, True"):
        require_validation_of_the_live_observation([spec], "clean_train", "dirty_validate")
    # The stars of the training scenes come from the member, whatever the settings of clean_train were.
    with_stars = _scenes(infield_bright_stars=True, infield_bright_mag_min=9.0)
    _records(monkeypatch, AS_TRAINED, {"clean_train": SCENES, "dirty_validate": with_stars})
    require_validation_of_the_live_observation([spec], "clean_train", "dirty_validate")
    with pytest.raises(ValueError, match="infield_bright_stars: True in the records, False"):
        require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")
    fainter = _scenes(infield_bright_stars=True, infield_bright_mag_min=10.0)
    _records(monkeypatch, AS_TRAINED, {"clean_train": SCENES, "dirty_validate": fainter})
    with pytest.raises(ValueError, match="infield_bright_mag_min: 10.0 in the records, 9.0"):
        require_validation_of_the_live_observation([spec], "clean_train", "dirty_validate")
    # An older validation set does not say whether it has them.
    _records(monkeypatch, AS_TRAINED, {"clean_train": SCENES, "dirty_validate": RecordedScenes({}, False)})
    capsys.readouterr()
    require_validation_of_the_live_observation([spec], "clean_train", "dirty_validate")
    assert "infield_bright_stars" in capsys.readouterr().out


def test_records_that_nothing_describes_stop_the_run(tmp_path, store, capsys):
    path = _record(tmp_path, _run(tmp_path, observation_config("training")))
    for sidecar in tmp_path.glob("*artifact.json"):
        sidecar.unlink()
    for check in (lambda **allow: require_validation_of_the_live_observation(
                      [_spec()], path, path, **{"allow_mismatch": bool(allow)}),
                  lambda **allow: require_matching_test_sources(
                      [_spec()], [path], **{"allow_undescribed": bool(allow)})):
        with pytest.raises(ValueError, match="no description of it lies next to the file.*--allow-observation"):
            check()
        check(allow=True)
        assert "no description" in capsys.readouterr().out
    with pytest.raises(MissingDescriptionError):
        recorded_test_sources(path)


def test_record_only_training_is_not_compared(monkeypatch):
    monkeypatch.setattr(members, "_recorded_observation", lambda _path: pytest.fail("read"))
    monkeypatch.setattr(members, "_recorded_scenes", lambda _path: pytest.fail("read"))
    monkeypatch.setattr(members, "_test_sources", lambda _path: pytest.fail("read"))
    specs = [SimpleNamespace(forward_onthefly=False)]
    require_validation_of_the_live_observation(specs, "clean_train", "dirty_validate")  # type: ignore[arg-type]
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


# -- the corrections -- #

CORRECTED = {"lr_pixels": "center", "source_noise": "smooth_light", "defect_rates": "measured",
             "psf_warp_center": "core", "psf_negative_pixels": "keep", "psf_wings": "halo_matched",
             "star_positions": "exact"}


@pytest.mark.parametrize("name", OBSERVATION_CORRECTIONS)
def test_every_correction_has_to_be_in_both(monkeypatch, capsys, name):
    spec = _spec(**{name: CORRECTED[name]})
    line = f"member_01: {name}: '{observation.ABSENT_SETTINGS[name]}' in the records, '{CORRECTED[name]}' in training"
    without = {key: value for key, value in AS_TRAINED.settings.items() if key not in OBSERVATION_CORRECTIONS}
    # The corrections are younger than the records that do not describe themselves, so these have none on.
    for recorded in (AS_TRAINED, RecordedObservation(without, "shared", complete=False), None):
        _records(monkeypatch, recorded)
        with pytest.raises(ValueError, match=line):
            require_validation_of_the_live_observation([_spec(), spec], "clean_train", "dirty_validate")
        require_validation_of_the_live_observation([spec], "clean_train", "dirty_validate", allow_mismatch=True)
        assert line in capsys.readouterr().out
    _records(monkeypatch, RecordedObservation(
        describe_live_observation(spec), "shared", complete=True, psf_kernels={}))
    require_validation_of_the_live_observation([spec], "clean_train", "dirty_validate")
    assert capsys.readouterr().out == ""
    with pytest.raises(ValueError, match=f"{name}: '{CORRECTED[name]}' in the records"):
        require_validation_of_the_live_observation([_spec()], "clean_train", "dirty_validate")


def test_a_file_names_the_wings_of_its_kernels(tmp_path, store):
    path = _record(tmp_path, _run(tmp_path, observation_config("training"), psf_wings="halo_matched"))
    recorded = read_recorded_observation(path)
    assert recorded is not None and recorded.complete
    assert recorded.settings["psf_wings"] == "halo_matched"
    assert recorded.settings["psf_negative_pixels"] == "keep"


# -- settings that a file does not have -- #

def test_every_setting_has_a_meaning_where_it_is_absent():
    settings = _described(ObservationSimulatorConfig())
    assert observation.ABSENT_SETTINGS.keys() == settings.keys()
    assert {**observation.ABSENT_SETTINGS, "noise_model": settings["noise_model"]} == settings


def test_an_old_network_and_old_records_mean_the_same_by_a_missing_correction():
    for name in OBSERVATION_CORRECTIONS:
        assert FACTS[name].absent == observation.ABSENT_SETTINGS[name], name


def test_a_new_default_does_not_change_what_old_records_say(monkeypatch):
    records = _described(observation_config("training"))
    del records["star_positions"]
    live = live_observation(replace(LIVE, star_positions="exact"))
    initialize = ObservationSimulatorConfig.__init__
    monkeypatch.setattr(ObservationSimulatorConfig, "__init__", lambda self, **settings: initialize(
        self, **{"star_positions": "exact", **settings}))
    assert ObservationSimulatorConfig().star_positions == "exact"
    [line] = observation_differences(records, _described(live))
    assert line == "star_positions: 'nearest_pixel' in the records, 'exact' in training"
