"""A record set keeps one description of how it was made, and is only continued with the same settings."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.forward.record_sets import description, parallel, request, serial
from euclid_polish.forward.record_sets.files import is_complete
from euclid_polish.forward.record_sets.observation import read_recorded_observation, recorded_test_sources
from euclid_polish.forward.record_sets.parallel import ShardMaker
from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun, SplitRequest
from euclid_polish.image import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.instrument import EUCLID
from euclid_polish.io.holdout import EVERY, HELD_OUT, SHARED, TEST, TRAINING
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.psf_library import psf_path_for_band
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.sky.observation.psf_wings import AS_MEASURED, HALO_MATCHED
from euclid_polish.tng.settings import TNGSettings
from tests._record_sets import InlinePool, small_models

FIELDS = 4


class StoppingPool(InlinePool):
    """Makes the first shard; the run is killed in the second."""

    def submit(self, function, *args):
        if args[0].number > 0:
            raise KeyboardInterrupt
        return super().submit(function, *args)


@pytest.fixture(autouse=True)
def small_workers(tmp_path, monkeypatch):
    """Workers with small models, whatever the settings of the run say."""
    scenes, observation = small_models(star_density_arcmin2=0.0)

    def start_worker(models, records_dir):
        parts: dict[str, ObservationSimulator] = dict.fromkeys((EVERY, TRAINING, TEST), observation)
        parallel._maker = ShardMaker(scenes, parts, records_dir, test_sources=models.test_sources)

    monkeypatch.setattr(parallel, "_maker", None)
    monkeypatch.setattr(parallel, "_start_worker", start_worker)
    monkeypatch.setattr(parallel, "fork_context", lambda: None)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(ModelSetup, "psf_sets", lambda self: {})
    monkeypatch.setattr(ModelSetup, "observation_simulators",
                        lambda self, sets: dict.fromkeys((EVERY, TRAINING, TEST), observation))
    monkeypatch.setattr(request, "held_out_clusters", lambda _folder: [[60.0, -47.0]])
    store = ProvStore(str(tmp_path / "prov"))
    monkeypatch.setattr(request, "make_generation_context",
                        lambda cfg, seed=None: begin_generation_run(store, cfg, seed=seed))
    monkeypatch.setattr(description, "default_store", lambda: ProvStore(str(tmp_path / "elsewhere")))
    return scenes


def _run(folder: Path, *, scenes=None, observation=None, test_sources=SHARED, psf_wings=AS_MEASURED,
         psf_dir=None, **splits) -> RecordRun:
    models = ModelSetup(
        scenes=SkySimulatorConfig(**{"image_size": 96, "galaxy_density_arcmin2": 0.0,
                                     "lens_density_arcmin2": 0.0, "star_density_arcmin2": 0.0,
                                     **(scenes or {})}),
        observation=ObservationSimulatorConfig(**(observation or {})), population=None,
        psf_dir=str(psf_dir or folder), test_sources=test_sources, psf_wings=psf_wings)
    return RecordRun(records_dir=str(folder), splits=SplitRequest({"validate": FIELDS}, **splits),
                     models=models, seed=7, log=lambda _line: None)


def _stop_after_one_shard(run: RecordRun, monkeypatch) -> None:
    with monkeypatch.context() as patched:
        patched.setattr(parallel, "ProcessPoolExecutor", StoppingPool)
        with pytest.raises(KeyboardInterrupt):
            parallel.make_records(run, 2)
    assert list(Path(run.records_dir).glob("clean_validate.part*"))


def _complete(folder: Path) -> bool:
    return is_complete(str(folder), "validate", ("clean", "hr", "dirty", "sources"), FIELDS)


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


#: One change of every kind of setting, and the name under which it is refused.
CHANGES = {
    "vis_aperture": {"scenes": {"vis_aperture": "star_growth"}},
    "tng.halflight_radius": {"scenes": {"tng": TNGSettings(halflight_radius="from_center")}},
    "infield_bright_stars": {"scenes": {"infield_bright_stars": True}},
    "star_positions": {"observation": {"star_positions": "exact"}},
    "psf_warp_alpha_max": {"observation": {"psf_warp_prob": 1.0, "psf_warp_alpha_max": 5.0}},
    "test_sources": {"test_sources": HELD_OUT},
    "lr_pixels": {"observation": {"lr_pixels": "center"}},
    "source_noise": {"observation": {"source_noise": "smooth_light"}},
    "defect_rates": {"observation": {"defect_rates": "measured"}},
    "psf_negative_pixels": {"observation": {"psf_negative_pixels": "keep"}},
    "psf_wings": {"psf_wings": HALO_MATCHED},
}
#: The changes that only the step that observes the scenes notices.
OBSERVED = [name for name, change in CHANGES.items() if {"observation", "psf_wings"} & change.keys()]


# -- the description of a clean split -- #

def _descriptions(folder: Path) -> dict[tuple[str, str], set[str]]:
    found = {}
    for path in folder.glob("*artifact.json"):
        said = json.loads(path.read_text())["descriptors"]
        found[said["kind"], said["subset"]] = set(said)
    return found


def test_a_split_that_is_only_clean_names_no_psf_and_no_observation(tmp_path):
    run = _run(tmp_path, test_sources=HELD_OUT)
    run = replace(run, splits=SplitRequest({"train": FIELDS, "validate": FIELDS}, clean_train_only=True))
    parallel.make_records(run, 2)
    found = _descriptions(tmp_path)
    psf = {"observation", "psf_kernels", "psf_kinds", "held_out_clusters"}
    assert not psf & found["clean", "train"]
    assert {"scenes", "test_sources", "subset"} <= found["clean", "train"]
    for kind in ("clean", "hr", "dirty"):
        assert psf <= found[kind, "validate"]


# -- the description of a continued set -- #

def test_a_continued_set_says_how_it_was_made(tmp_path, monkeypatch):
    run = _run(tmp_path, observation={"star_positions": "exact"}, test_sources=HELD_OUT)
    _stop_after_one_shard(run, monkeypatch)
    parallel.make_records(run, 2)
    assert _complete(tmp_path)
    dirty, clean = (tfrecord_path(str(tmp_path), f"{kind}_validate") for kind in ("dirty", "clean"))
    assert recorded_test_sources(dirty) == recorded_test_sources(clean) == HELD_OUT
    recorded = read_recorded_observation(dirty)
    assert recorded is not None and recorded.complete
    assert recorded.settings["star_positions"] == "exact"
    ids = {str(stamp.id) for image in ImageSet.read(dirty) if (stamp := image.prov_stamp())}
    assert len(ids) == 1 and (tmp_path / f"{ids.pop()}.skytfrecordartifact.json").is_file()


def test_the_description_is_found_when_the_records_carry_another_id(tmp_path):
    parallel.make_records(_run(tmp_path, test_sources=HELD_OUT), 2)
    for number, sidecar in enumerate(tmp_path.glob("*artifact.json")):
        sidecar.rename(tmp_path / f"0000000{number}.skytfrecordartifact.json")
    assert recorded_test_sources(tfrecord_path(str(tmp_path), "hr_validate")) == HELD_OUT


def test_a_set_made_again_leaves_one_description_per_file(tmp_path):
    run = _run(tmp_path)
    parallel.make_records(run, 2)
    parallel.make_records(replace(run, splits=SplitRequest({"validate": FIELDS + 1})), 2)
    assert len(list(tmp_path.glob("*artifact.json"))) == 3


def test_a_stamped_file_without_a_description_is_an_error(tmp_path):
    parallel.make_records(_run(tmp_path), 2)
    for sidecar in tmp_path.glob("*artifact.json"):
        sidecar.unlink()
    path = tfrecord_path(str(tmp_path), "dirty_validate")
    for read in (recorded_test_sources, read_recorded_observation):
        with pytest.raises(description.MissingDescriptionError, match="dirty_validate"):
            read(path)


# -- the settings of a continued run -- #

@pytest.mark.parametrize("name", CHANGES)
@pytest.mark.parametrize("stopped", [True, False], ids=["stopped", "complete"])
def test_a_parallel_run_refuses_records_of_other_settings(tmp_path, monkeypatch, name, stopped):
    if stopped:
        _stop_after_one_shard(_run(tmp_path), monkeypatch)
    else:
        parallel.make_records(_run(tmp_path), 2)
    before = _files(tmp_path)
    with pytest.raises(ValueError, match=f"validate: {name}: .* in the records, .* in this run"):
        parallel.make_records(_run(tmp_path, **CHANGES[name]), 2)
    assert _files(tmp_path) == before
    parallel.make_records(_run(tmp_path, **CHANGES[name], anew=("validate",)), 2)
    assert _complete(tmp_path)


def test_the_same_settings_continue_and_leave_no_extra_file(tmp_path, monkeypatch):
    _stop_after_one_shard(_run(tmp_path, **CHANGES["vis_aperture"]), monkeypatch)
    parallel.make_records(_run(tmp_path, **CHANGES["vis_aperture"]), 2)
    names = sorted(name for name in _files(tmp_path) if not name.endswith("artifact.json"))
    assert names == ["clean_validate.tfrecord", "dirty_validate.tfrecord", "hr_validate.tfrecord",
                     "sources_validate.csv"]


@pytest.mark.parametrize("name", [name for name in CHANGES
                                  if name not in ("infield_bright_stars", "psf_warp_alpha_max")])
def test_parts_and_files_that_say_nothing_have_every_correction_off(tmp_path, monkeypatch, name):
    _stop_after_one_shard(_run(tmp_path), monkeypatch)
    for settings in tmp_path.glob("settings_*.json"):
        settings.unlink()
    with pytest.raises(ValueError, match=name):
        parallel.make_records(_run(tmp_path, **CHANGES[name]), 2)
    parallel.make_records(_run(tmp_path), 2)
    for sidecar in tmp_path.glob("*artifact.json"):
        content = json.loads(sidecar.read_text())
        for key in ("scenes", "observation", "test_sources"):
            content["descriptors"].pop(key, None)
        sidecar.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=name):
        parallel.make_records(_run(tmp_path, **CHANGES[name]), 2)
    parallel.make_records(_run(tmp_path), 2)


@pytest.mark.parametrize("name", CHANGES)
def test_a_serial_run_refuses_records_of_other_settings(tmp_path, small_workers, name):
    run, other = _run(tmp_path), _run(tmp_path, **CHANGES[name])
    serial.generate_scenes(run, small_workers)
    serial.observe_scenes(run)
    assert _complete(tmp_path)
    before = _files(tmp_path)
    message = f"validate: {name}: .* in the records, .* in this run"
    if name not in OBSERVED:
        with pytest.raises(ValueError, match=message):
            serial.generate_scenes(other, small_workers)
    if "scenes" not in CHANGES[name]:
        with pytest.raises(ValueError, match=message):
            serial.observe_scenes(other)
    assert _files(tmp_path) == before
    serial.generate_scenes(run, small_workers)
    serial.observe_scenes(run)
    assert _files(tmp_path) == before


def test_a_run_refuses_another_center_of_the_warp(tmp_path):
    """Without a warp its center changes nothing, so this correction needs one on both sides."""
    warp = {"psf_warp_prob": 1.0, "psf_warp_alpha_max": 5.0}
    parallel.make_records(_run(tmp_path, observation=warp), 2)
    with pytest.raises(ValueError, match="validate: psf_warp_center: 'free' in the records, 'core' in this run"):
        parallel.make_records(_run(tmp_path, observation={**warp, "psf_warp_center": "core"}), 2)


# -- the kernels of a continued run -- #

def _kernel_folder(folder: Path, *, vis_width: float = 1.0) -> Path:
    folder.mkdir()
    rows, columns = np.indices((11, 11)) - 5
    for band in EUCLID.bands:
        width = vis_width if band.name == "VIS" else 1.0
        kernel = np.exp(-0.5 * (rows**2 + columns**2) / width**2)
        path = Path(psf_path_for_band(band, folder))
        PSFSet.from_psfs([PSF((kernel / kernel.sum()).astype(np.float32), EUCLID.hr_scale_arcsec)]).save(
            str(path.parent), path.name)
    return folder


@pytest.mark.parametrize("state", ["stopped", "complete", "one process"])
def test_a_run_refuses_records_of_other_kernels(tmp_path, monkeypatch, small_workers, state):
    records = tmp_path / "records"
    records.mkdir()
    ours, copy, other = (_kernel_folder(tmp_path / name, vis_width=width)
                         for name, width in (("ours", 1.0), ("copy", 1.0), ("other", 1.2)))
    run = _run(records, psf_dir=ours)
    if state == "stopped":
        _stop_after_one_shard(run, monkeypatch)
    elif state == "complete":
        parallel.make_records(run, 2)
    else:
        serial.generate_scenes(run, small_workers)
        serial.observe_scenes(run)
    before = _files(records)

    def again(psf_dir: Path) -> None:
        if state == "one process":
            serial.observe_scenes(_run(records, psf_dir=psf_dir))
        else:
            parallel.make_records(_run(records, psf_dir=psf_dir), 2)

    with pytest.raises(ValueError, match="validate: psf_kernels: VIS .* in the records, VIS .* in this run"):
        again(other)
    assert _files(records) == before
    again(copy)
    assert _complete(records)


def test_a_run_says_that_it_cannot_compare_the_kernels(tmp_path):
    parallel.make_records(_run(tmp_path), 2)
    for sidecar in tmp_path.glob("*artifact.json"):
        content = json.loads(sidecar.read_text())
        content["descriptors"].pop("psf_kernels")
        sidecar.write_text(json.dumps(content))
    lines: list[str] = []
    parallel.make_records(replace(_run(tmp_path), log=lines.append), 2)
    assert any("validate" in line and "do not say with which PSF kernels" in line for line in lines)


@pytest.mark.parametrize("state", ["stopped", "complete", "one process"])
def test_a_run_refuses_records_with_other_clusters_held_out(tmp_path, monkeypatch, small_workers, state):
    run = _run(tmp_path, test_sources=HELD_OUT)
    if state == "stopped":
        _stop_after_one_shard(run, monkeypatch)
    elif state == "complete":
        parallel.make_records(run, 2)
    else:
        serial.generate_scenes(run, small_workers)
        serial.observe_scenes(run)
    before = _files(tmp_path)
    monkeypatch.setattr(request, "held_out_clusters", lambda _folder: [[275.0, 66.0]])
    with pytest.raises(ValueError, match=r"validate: held_out_clusters: \[\[60.0, -47.0\]\] in the records, "
                                         r"\[\[275.0, 66.0\]\] in this run"):
        serial.observe_scenes(run) if state == "one process" else parallel.make_records(run, 2)
    assert _files(tmp_path) == before


def test_observed_records_say_how_their_scenes_were_made(tmp_path, small_workers):
    run = _run(tmp_path, **CHANGES["vis_aperture"])
    serial.generate_scenes(run, small_workers)
    # The step that observes has scene settings of its own, which made nothing.
    serial.observe_scenes(_run(tmp_path))
    for kind in ("clean", "hr", "dirty"):
        recorded = description.read_recorded_scenes(tfrecord_path(str(tmp_path), f"{kind}_validate"))
        assert recorded.complete and recorded.settings["vis_aperture"] == "star_growth"


def test_scene_descriptions_name_no_folder_of_this_machine(tmp_path):
    scenes = SkySimulatorConfig(tng_galaxy_dir=str(tmp_path), tng_properties_csv=str(tmp_path),
                                star_prior_payload={"a": 1})
    described = description.describe_scenes(scenes, {"generation": {}})
    assert str(tmp_path) not in json.dumps(described)
    assert described == description.describe_scenes(SkySimulatorConfig(star_prior_payload={"a": 1}),
                                                    {"generation": {}})
    assert described != description.describe_scenes(SkySimulatorConfig(star_prior_payload={"a": 2}),
                                                    {"generation": {}})
