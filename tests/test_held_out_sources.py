"""Galaxies and PSF clusters that only the test uses: the split itself and every place that draws from it."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.forward.record_sets import parallel, request, serial
from euclid_polish.forward.record_sets.files import sources_path
from euclid_polish.forward.record_sets.observation import recorded_held_out_clusters
from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun, SplitRequest
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.io.holdout import (
    EVERY,
    HELD_OUT,
    PSF_CLUSTER,
    SHARED,
    TEST,
    TNG_GALAXY,
    TRAINING,
    in_part,
    is_held_out,
    part_of_split,
)
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf.cluster_positions import held_out_clusters
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_library import psf_path_for_band
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.rotpool import build_rotation_pool, load_all_band_rotpools
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.generation.tng_donors import TNGDonors
from euclid_polish.sky.observation.observation_simulator import ObservationSimulatorConfig
from euclid_polish.tng import TNGAtlas
from euclid_polish.training import forward_onthefly
from euclid_polish.training.forward_onthefly import member_psf_sets
from euclid_polish_lab.training import members
from tests._record_sets import InlinePool
from tests.test_euclid_galaxy_prior import active_payload
from tests.test_sky_simulator_donor_balance import make_simulator, write_fake_atlas

N_CLUSTERS = 44
HELD_OUT_CLUSTERS = [15, 22, 40]
POSITIONS = [(60.0 + index, -47.0 + 0.5 * index) for index in range(N_CLUSTERS)]
HELD_OUT_POSITIONS = [list(POSITIONS[index]) for index in HELD_OUT_CLUSTERS]


def _psf_set(band_number: int) -> PSFSet:
    """Clusters whose kernels are told apart by their middle value."""
    kernels = []
    for index in range(N_CLUSTERS):
        kernel = np.full((5, 5), 0.01, np.float32)
        kernel[2, 2] = 1.0 + index + 0.1 * band_number
        kernels.append(PSF(data=kernel, pixel_scale=Config.DEFAULT_PIXEL_SCALE))
    return PSFSet.from_psfs(kernels, n_stars=list(range(1, N_CLUSTERS + 1)), centroids=POSITIONS)


def _psf_sets() -> dict[str, PSFSet]:
    return {band.name: _psf_set(number) for number, band in enumerate(Config.BANDS)}


def _write_psf_files(folder: Path, sets: dict[str, PSFSet]) -> None:
    for band in Config.BANDS:
        path = Path(psf_path_for_band(band, folder))
        sets[band.name].save(str(path.parent), path.name)


def _weights_in_file(psf_set: PSFSet) -> set[int]:
    """The clusters of a set, from the star counts, which are their positions in the file from 1."""
    assert psf_set.n_stars is not None
    return {stars - 1 for stars in psf_set.n_stars}


def test_the_split_is_fixed_and_takes_a_tenth():
    assert [i for i in range(N_CLUSTERS) if is_held_out(PSF_CLUSTER, i)] == HELD_OUT_CLUSTERS
    assert [i for i in range(60, 150) if is_held_out(TNG_GALAXY, str(i))] == [67, 94, 107, 114, 147]
    many = [is_held_out(TNG_GALAXY, i) for i in range(20000)]
    assert np.mean(many) == pytest.approx(0.1, abs=0.01)
    assert is_held_out(TNG_GALAXY, 117) == is_held_out(TNG_GALAXY, "117")


def test_the_parts_are_disjoint_and_complete():
    for index in range(200):
        assert in_part(TNG_GALAXY, index, EVERY)
        assert in_part(TNG_GALAXY, index, TEST) != in_part(TNG_GALAXY, index, TRAINING)
    assert [part_of_split(SHARED, split) for split in ("train", "validate", "test")] == [EVERY] * 3
    assert [part_of_split(HELD_OUT, split) for split in ("train", "validate", "test")] == [
        TRAINING, TRAINING, TEST]
    with pytest.raises(ValueError, match="test_sources must be one of"):
        part_of_split("clean", "test")


# -- PSF clusters -- #

def test_a_psf_set_splits_by_cluster():
    clusters = _psf_set(0)
    assert clusters.of_part(EVERY) is clusters
    assert _weights_in_file(clusters.of_part(TEST)) == set(HELD_OUT_CLUSTERS)
    assert _weights_in_file(clusters.of_part(TRAINING)) == set(range(N_CLUSTERS)) - set(HELD_OUT_CLUSTERS)
    with pytest.raises(ValueError, match="none of the 1 PSF cluster"):
        PSFSet.from_psfs(clusters.psfs[:1]).of_part(TEST)


@pytest.fixture(scope="module")
def pools(tmp_path_factory) -> str:
    folder = str(tmp_path_factory.mktemp("pools"))
    build_rotation_pool(_psf_sets(), psf_dir=folder, rotations=1, seed=3, workers=1)
    return folder


def test_live_training_never_draws_a_held_out_cluster(pools):
    everything = load_all_band_rotpools(psf_dir=pools, part=TRAINING)
    assert everything is not None
    for seed in range(4):
        sets, note = member_psf_sets(seed=seed, psf_subset=30, psf_dir=pools, test_sources=HELD_OUT)
        chosen = [_weights_in_file(psf_set) for psf_set in sets.values()]
        assert len(chosen[0]) == 30 and all(clusters == chosen[0] for clusters in chosen)
        assert not chosen[0] & set(HELD_OUT_CLUSTERS)
        assert "without those of the test" in note
    assert all(not _weights_in_file(psf_set) & set(HELD_OUT_CLUSTERS) for psf_set in everything.values())


def test_shared_draws_the_same_clusters_as_a_plain_choice(pools):
    sets, note = member_psf_sets(seed=9, psf_subset=12, psf_dir=pools)
    named, _ = member_psf_sets(seed=9, psf_subset=12, psf_dir=pools, test_sources=SHARED)
    expected = set(np.random.default_rng(9).choice(N_CLUSTERS, size=12, replace=False).tolist())
    for psf_set in (*sets.values(), *named.values()):
        assert _weights_in_file(psf_set) == expected
    assert "test" not in note


def test_training_without_pools_leaves_the_held_out_clusters_out(tmp_path, monkeypatch):
    monkeypatch.setattr(forward_onthefly, "load_all_band_psf_sets", lambda **_: _psf_sets())
    monkeypatch.setattr(forward_onthefly, "psf_fallback_allowed", lambda: True)
    sets, _ = member_psf_sets(seed=1, psf_subset=0, psf_dir=str(tmp_path), test_sources=HELD_OUT)
    assert not _weights_in_file(sets["VIS"]) & set(HELD_OUT_CLUSTERS)


# -- the places of the held-out clusters -- #

@pytest.mark.parametrize("pooled", [True, False])
def test_psf_files_say_where_the_held_out_clusters_lie(tmp_path, pooled):
    _write_psf_files(tmp_path, _psf_sets())
    if pooled:
        build_rotation_pool(_psf_sets(), psf_dir=str(tmp_path), rotations=1, seed=3, workers=1)
    assert held_out_clusters(tmp_path) == held_out_clusters(tmp_path, for_training=True) == HELD_OUT_POSITIONS


def test_files_without_positions_cannot_hold_clusters_out(tmp_path):
    unplaced = {name: PSFSet.from_psfs(kernels.psfs) for name, kernels in _psf_sets().items()}
    build_rotation_pool(unplaced, psf_dir=str(tmp_path), rotations=1, seed=3, workers=1)
    with pytest.raises(ValueError, match="does not say where its PSF clusters lie.*pregenerate_psf_rotations"):
        held_out_clusters(tmp_path, for_training=True)


def test_bands_that_hold_out_other_places_are_an_error(tmp_path):
    sets = _psf_sets()
    sets["H_E"] = PSFSet.from_psfs(sets["H_E"].psfs, centroids=POSITIONS[::-1])
    _write_psf_files(tmp_path, sets)
    with pytest.raises(ValueError, match="the same clusters in every band"):
        held_out_clusters(tmp_path)


def test_training_stops_if_its_kernels_hold_out_other_places(tmp_path, monkeypatch):
    _write_psf_files(tmp_path, _psf_sets())
    monkeypatch.setattr(members, "held_out_clusters", lambda **options: held_out_clusters(tmp_path, **options))
    settings = {"name": "member_01", "seed": 1, "target_steps": 10, "forward_onthefly": True}
    spec = members.MemberTrainSpec(**settings, test_sources=HELD_OUT)
    for recorded, fits in ((HELD_OUT_POSITIONS, True), (HELD_OUT_POSITIONS[:2], False), (None, False)):
        monkeypatch.setattr(members, "recorded_held_out_clusters", lambda _path, said=recorded: said)
        if fits:
            members.require_matching_held_out_clusters([spec], "dirty_validate")
        else:
            with pytest.raises(ValueError, match="member_01: the PSF files of the training keep"):
                members.require_matching_held_out_clusters([spec], "dirty_validate")
            members.require_matching_held_out_clusters([members.MemberTrainSpec(**settings)], "dirty_validate")


# -- galaxies -- #

@pytest.fixture(scope="module")
def atlas(tmp_path_factory) -> dict[str, str]:
    """Six galaxies, 105 to 110; 107 is held out."""
    return write_fake_atlas(tmp_path_factory.mktemp("atlas"), first_id=105)


def _galaxies(paths: dict[str, str], part: str | None) -> set[int]:
    simulator = make_simulator(paths)
    if part is not None:
        simulator.reset_donor_balance(part)
    rng = np.random.default_rng(5)
    drawn: set[int] = set()
    for _ in range(4):
        _, sources = simulator.simulate_field(rng)
        drawn |= {int(row["subhalo_id"]) for row in sources["galaxies"]}
    return drawn


def test_scenes_show_only_the_galaxies_of_their_part(atlas):
    assert _galaxies(atlas, TEST) == {107}
    # The smallest galaxy, 105, seldom fits the drawn size.
    assert _galaxies(atlas, TRAINING) >= {106, 108, 109, 110} and 107 not in _galaxies(atlas, TRAINING)
    assert _galaxies(atlas, EVERY) == _galaxies(atlas, None) >= {106, 107, 108, 109, 110}


def test_lens_galaxies_come_from_the_part_too(atlas):
    donors = TNGDonors(TNGAtlas.open(*atlas.values()), Config.DEFAULT_PIXEL_SCALE)
    rng, same = np.random.default_rng(2), np.random.default_rng(2)
    shared = [int(donors.random_galaxy(rng).subhalo_id) for _ in range(60)]
    assert shared == [105 + int(same.integers(0, 6)) for _ in range(60)]
    donors.reset_balance(TRAINING)
    assert {int(donors.random_galaxy(rng).subhalo_id) for _ in range(60)} == {105, 106, 108, 109, 110}
    donors.reset_balance(TEST)
    assert {int(donors.random_galaxy(rng).subhalo_id) for _ in range(5)} == {107}


def test_a_part_without_a_galaxy_is_an_error(atlas, monkeypatch):
    monkeypatch.setattr("euclid_polish.sky.generation.tng_donors.in_part", lambda *_: False)
    with pytest.raises(ValueError, match="none of the 6 TNG galaxies belongs to the test part"):
        make_simulator(atlas).reset_donor_balance(TEST)


# -- record sets -- #

def _run(folder: Path, atlas: dict[str, str], test_sources: str) -> RecordRun:
    scenes = SkySimulatorConfig(
        image_size=96, galaxy_density_arcmin2=active_payload()["generation"]["surface_density_arcmin2"],
        lens_density_arcmin2=0.0, star_density_arcmin2=0.0, galaxy_off_field_padding_hr_pix=0, **atlas)
    models = ModelSetup(
        scenes=scenes, observation=ObservationSimulatorConfig(blank_pixels=None), population=active_payload(),
        psf_dir=str(folder), require_empirical_psf=False, test_sources=test_sources)
    return RecordRun(records_dir=str(folder), splits=SplitRequest({"train": 3, "validate": 3, "test": 3}),
                     models=models, seed=7, log=lambda _line: None)


def _recorded_galaxies(folder: Path, split: str) -> set[int]:
    with open(sources_path(str(folder), split), newline="") as stream:
        return {int(row["subhalo_id"]) for row in csv.DictReader(stream) if row["type"] == "galaxy"}


@pytest.mark.parametrize("workers", [0, 2], ids=["one_process", "parallel"])
def test_a_record_set_keeps_the_held_out_sources_for_the_test(tmp_path, atlas, monkeypatch, workers):
    used: dict[str, set[int]] = {}
    clusters: dict[int, set[int]] = {}
    build, observe = ModelSetup.observation_simulator, request.ObservationSimulator.process

    def built(self, psf_sets):
        simulator = build(self, psf_sets)
        clusters[id(simulator)] = _weights_in_file(psf_sets["VIS"])
        return simulator

    def watched(self, scene, *args, **kwargs):
        used.setdefault(scene.subset, set()).update(clusters[id(self)])
        return observe(self, scene, *args, **kwargs)

    monkeypatch.setattr(ModelSetup, "psf_sets", lambda self: _psf_sets())
    monkeypatch.setattr(ModelSetup, "observation_simulator", built)
    monkeypatch.setattr(request.ObservationSimulator, "process", watched)
    store = ProvStore(str(tmp_path / "prov"))
    monkeypatch.setattr(request, "make_generation_context",
                        lambda cfg, seed=None: begin_generation_run(store, cfg, seed=seed))
    _write_psf_files(tmp_path, _psf_sets())
    run = _run(tmp_path, atlas, HELD_OUT)
    if workers:
        monkeypatch.setattr(parallel, "ProcessPoolExecutor", InlinePool)
        monkeypatch.setattr(parallel, "fork_context", lambda: None)
        parallel.make_records(run, workers)
    else:
        serial.generate_scenes(run, run.models.scene_simulator(_psf_sets(), run.models.galaxy_prior()))
        serial.observe_scenes(run)
    for split in ("train", "validate", "test"):
        galaxies = _recorded_galaxies(tmp_path, split)
        assert galaxies and {is_held_out(TNG_GALAXY, i) for i in galaxies} == {split == "test"}
        assert (used[split] == set(HELD_OUT_CLUSTERS)) == (split == "test")
        assert split == "test" or not used[split] & set(HELD_OUT_CLUSTERS)
    said = [json.loads(path.read_text())["descriptors"]["test_sources"] for path in tmp_path.glob("*artifact.json")]
    assert len(said) == 9 and set(said) == {HELD_OUT}
    assert recorded_held_out_clusters(tfrecord_path(str(tmp_path), "dirty_test")) == HELD_OUT_POSITIONS
    if not workers:
        with pytest.raises(ValueError, match="test_sources='held_out'.*'shared'"):
            serial.observe_scenes(RecordRun(
                records_dir=run.records_dir, splits=SplitRequest(run.splits.sizes, anew=("test",)),
                models=_run(tmp_path, atlas, SHARED).models, seed=7, log=lambda _line: None))
