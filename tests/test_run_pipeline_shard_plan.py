"""Shard planning and shard purity for the parallel generation pass.

Shards come in whole waves of the worker count and hold at most
``FIELDS_PER_SHARD`` fields, so no worker idles through a tail wave.
Each shard resets the donor balance before its first field, so a shard's
records depend only on (run seed, split, shard id), never on which shards
its worker happened to run before.
"""

from __future__ import annotations

import glob
import itertools
import json
import math
import os
from concurrent.futures import Future

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.forward.record_sets import parallel, request, shards
from euclid_polish.forward.record_sets.shards import (
    KeptFields,
    describe_plan,
    plan_shards,
    shard_bounds,
    shard_count,
)
from euclid_polish.image.tfio import deserialize_image, tfrecord_path
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf.psf_library import load_all_band_psfs
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.sky_simulator import (
    SkySimulator,
    SkySimulatorConfig,
)
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from scripts import run_pipeline as rp
from tests._record_sets import (
    STAMPS,
    InlinePool,
    make_shard,
    observation_simulator,
    shard_maker,
    small_models,
)
from tests.test_sky_simulator_donor_balance import (
    make_simulator,
    write_fake_atlas,
)

TARGET = shards.FIELDS_PER_SHARD


def _old_shard_count(remaining: int, workers: int) -> int:
    """The pre-2026-10 formula: ~256 fields per shard, at least one per worker."""
    return min(remaining, max(workers, math.ceil(remaining / 256)))


def _sizes(remaining: int, n_shards: int) -> list[int]:
    return [end - start for start, end in shard_bounds(remaining, n_shards)]


# ---------------------------------------------------------------------------
# Shard count
# ---------------------------------------------------------------------------

def test_target_fields_per_shard_is_small():
    assert 32 <= TARGET <= 64


@pytest.mark.parametrize("workers", [1, 2, 3, 7, 16, 20, 32, 48])
def test_shards_fill_whole_waves_with_small_shards(workers):
    for remaining in [*range(1, 200), 255, 960, 961, 2000, 6399, 6400, 6401]:
        n_shards = shard_count(remaining, workers)
        sizes = _sizes(remaining, n_shards)

        assert 1 <= n_shards <= remaining
        assert sum(sizes) == remaining and min(sizes) >= 1
        # Every worker runs the same number of shards ...
        assert n_shards == remaining or n_shards % workers == 0
        # ... each holding at most TARGET fields, and never tiny on big splits.
        assert max(sizes) <= TARGET
        if remaining > workers * TARGET:
            assert min(sizes) >= TARGET // 2


def test_train_split_runs_in_whole_waves():
    # 25 shards of 256 on 20 workers used to leave 15 workers idle for a
    # whole tail wave; now every worker runs seven ~46-field shards.
    assert _old_shard_count(6400, 20) == 25
    assert shard_count(6400, 20) == 140
    assert shard_count(6400, 16) == 144
    assert set(_sizes(6400, 140)) == {45, 46}


@pytest.mark.parametrize("workers", [1, 4, 16, 20, 32])
def test_small_splits_keep_one_shard_per_worker(workers):
    """validate/test sized splits keep today's plan (and so their fields)."""
    for remaining in range(1, workers * TARGET + 1):
        assert shard_count(remaining, workers) == min(remaining, workers)
        assert shard_count(remaining, workers) == _old_shard_count(
            remaining, workers,
        )


def test_no_remaining_fields_plans_no_shards():
    assert shard_count(0, 16) == 0
    assert plan_shards("train", 0, 16, kept=KeptFields(), run_seed=1, stamps=None, clean_only=False) == []


# ---------------------------------------------------------------------------
# Task plan (fresh ids, contiguous indices, per-shard seeds)
# ---------------------------------------------------------------------------

def test_resumed_shortfall_takes_fresh_ids_and_contiguous_indices():
    plan = plan_shards("validate", 130, 4, kept=KeptFields(tuple(range(100)), next_shard=7), run_seed=99,
                       stamps=STAMPS, clean_only=True)

    assert len(plan) == shard_count(130, 4) == 4
    assert {shard.split for shard in plan} == {"validate"}
    assert [shard.number for shard in plan] == [7, 8, 9, 10]
    assert plan[0].start == 100
    assert all(shard.start + shard.count == after.start for shard, after in itertools.pairwise(plan))
    assert plan[-1].start + plan[-1].count == 230
    assert [shard.seed for shard in plan] == [(99, 2, number) for number in (7, 8, 9, 10)]
    assert all(shard.stamps is STAMPS and shard.clean_only for shard in plan)


def test_shard_plan_descriptor_records_the_plan():
    plan = plan_shards("train", 200, 4, kept=KeptFields(tuple(range(10)), next_shard=3), run_seed=5,
                       stamps=None, clean_only=False)
    descriptor = describe_plan(plan, workers=4, kept_fields=10)

    assert descriptor == {
        "workers": 4,
        "target_fields_per_shard": TARGET,
        "n_shards": 8,
        "max_fields_per_shard": 25,
        "new_fields": 200,
        "salvaged_fields": 10,
        "first_shard_id": 3,
        "donor_balance": "per_shard",
    }
    json.dumps(descriptor)                              # sidecar-serialisable


# ---------------------------------------------------------------------------
# Shard purity: donor balance resets per shard
# ---------------------------------------------------------------------------

def _records(path: str) -> list[tuple[int, bytes]]:
    out = []
    for raw in tf.data.TFRecordDataset(path):
        image = deserialize_image(raw)
        out.append((int(image.index), np.asarray(image.data).tobytes()))
    return out


def _shard_outputs(records_dir: str, subset: str, sid: int) -> dict:
    tag = f"{subset}.part{sid:04d}"
    sources = tfrecord_path(records_dir, f"sources_{tag}").replace(
        ".tfrecord", ".csv")
    with open(sources) as handle:
        rows = handle.read()
    return {
        kind: _records(tfrecord_path(records_dir, f"{kind}_{tag}"))
        for kind in ("clean", "hr", "dirty")
    } | {"sources": rows}


@pytest.fixture(scope="module")
def atlas_paths(tmp_path_factory):
    return write_fake_atlas(tmp_path_factory.mktemp("shard_atlas"))


def test_shard_is_identical_on_fresh_and_reused_workers(atlas_paths, tmp_path):
    fwd = observation_simulator()
    fresh_dir, reused_dir = str(tmp_path / "fresh"), str(tmp_path / "reused")
    os.makedirs(fresh_dir)
    os.makedirs(reused_dir)

    fresh = make_simulator(atlas_paths, image_size=144)
    make_shard(
        fresh, fwd, fresh_dir, "validate", 40, 3, 5, seed=(11, 2, 5),
    )

    reused = make_simulator(atlas_paths, image_size=144)
    # The worker ran another shard first (as the pool's dynamic dispatch does).
    make_shard(
        reused, fwd, reused_dir, "validate", 0, 6, 4, seed=(11, 2, 4),
    )
    assert reused._donors.use_counts.sum() > 0
    make_shard(
        reused, fwd, reused_dir, "validate", 40, 3, 5, seed=(11, 2, 5),
    )

    expected = _shard_outputs(fresh_dir, "validate", 5)
    actual = _shard_outputs(reused_dir, "validate", 5)
    assert [index for index, _ in actual["clean"]] == [40, 41, 42]
    assert actual["clean"] == expected["clean"]
    assert actual["sources"] == expected["sources"]
    assert actual["hr"] == expected["hr"]
    assert actual["dirty"] == expected["dirty"]
    assert expected["sources"].count("\n") > 3          # galaxies were drawn


# ---------------------------------------------------------------------------
# The parallel step end to end (in-process pool): resume + provenance
# ---------------------------------------------------------------------------

def test_parallel_resume_plans_fresh_shards_and_records_the_plan(
    tmp_path, monkeypatch,
):
    records_dir = str(tmp_path / "records")
    os.makedirs(records_dir)
    sim, fwd = small_models(star_density_arcmin2=0.0)
    # A killed earlier run left shard 0 with two intact fields.
    make_shard(
        sim, fwd, records_dir, "train", 0, 2, 0, seed=(3, 1, 0),
    )

    made = []
    maker = shard_maker(sim, fwd, records_dir)

    class RecordingMaker:
        def make(self, shard):
            made.append(shard)
            maker.make(shard)

    store = ProvStore(str(tmp_path / "prov"))
    # One field per shard: the old formula would plan 2 shards for these 3
    # fields on 2 workers; whole waves of 1-field shards plan 3.
    monkeypatch.setattr(shards, "FIELDS_PER_SHARD", 1)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(parallel, "fork_context", lambda: None)
    monkeypatch.setattr(parallel, "_start_worker", lambda *models: None)
    monkeypatch.setattr(parallel, "_maker", RecordingMaker())
    monkeypatch.setattr(
        request, "make_generation_context",
        lambda cfg, seed=None: begin_generation_run(store, cfg, seed=seed),
    )
    args = rp.parse_args([
        "--records-dir", records_dir, "--seed", "3",
        "--ntrain", "5", "--nvalid", "0", "--ntest", "0",
        "--gen-workers", "2", "--image-size", "96",
        "--galaxy-density-arcmin2", "0", "--lens-density-arcmin2", "0",
        "--star-density-arcmin2", "0",
    ])

    rp.step_generate_and_convolve_parallel(args)

    # The shortfall of 3 fields went to fresh shard ids above the salvaged 0,
    # with field indices continuing after the salvaged ones.
    assert _old_shard_count(3, 2) == 2
    assert [shard.number for shard in made] == [1, 2, 3]
    assert [(shard.start, shard.count) for shard in made] == [(2, 1), (3, 1), (4, 1)]
    merged = _records(tfrecord_path(records_dir, "clean_train"))
    assert [index for index, _ in merged] == [0, 1, 2, 3, 4]
    assert not glob.glob(os.path.join(records_dir, "*_train.part*"))

    plans = []
    for sidecar in glob.glob(
        os.path.join(records_dir, "*.skytfrecordartifact.json"),
    ):
        with open(sidecar) as handle:
            descriptors = json.load(handle)["descriptors"]
        plans.append((descriptors["kind"], descriptors.get("shard_plan")))
    assert sorted(kind for kind, _ in plans) == ["clean", "dirty", "hr"]
    assert {json.dumps(plan, sort_keys=True) for _, plan in plans} == {
        json.dumps({
            "workers": 2,
            "target_fields_per_shard": 1,
            "n_shards": 3,
            "max_fields_per_shard": 1,
            "new_fields": 3,
            "salvaged_fields": 2,
            "first_shard_id": 1,
            "donor_balance": "per_shard",
        }, sort_keys=True),
    }


def test_psf_requirement_flags():
    """Strict unless asked: no flag → None (strict outside the test switch),
    the old --require-empirical-psf still parses, --allow-gaussian-psf opts in."""
    assert rp.parse_args([]).require_empirical_psf is None
    assert rp.parse_args(["--require-empirical-psf"]).require_empirical_psf is True
    assert rp.parse_args(["--allow-gaussian-psf"]).require_empirical_psf is False
