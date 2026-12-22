"""A record set made by many processes: every worker makes scenes and observes them, shard by shard."""

from __future__ import annotations

import contextlib
import multiprocessing
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing.context import BaseContext

import cv2
import numpy as np

from euclid_polish.forward.record_sets.continuation import (
    continue_file_ids,
    finished_splits,
    remove_part_settings,
    write_part_settings,
)
from euclid_polish.forward.record_sets.files import SPLITS, remove_files, sources_path
from euclid_polish.forward.record_sets.provenance import finalize, shard_stamps
from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun
from euclid_polish.forward.record_sets.serial import OBSERVED_KINDS
from euclid_polish.forward.record_sets.shards import (
    FIELDS_PER_SHARD,
    KeptFields,
    Shard,
    describe_plan,
    keep_split,
    merge_shards,
    plan_shards,
)
from euclid_polish.forward.record_sets.starfull import observe_with_stars
from euclid_polish.image.tfio import open_writer
from euclid_polish.io.holdout import SHARED, part_of_split
from euclid_polish.observability.reporter import Reporter
from euclid_polish.sky.generation.gen_provenance import (
    GenerateAndConvolveProvenanceConfig,
    GenerationContext,
)
from euclid_polish.sky.generation.sky_simulator import SkySimulator
from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator

#: Seconds between two progress reports of a worker. All workers append to one file.
_REPORT_INTERVAL_S = 2.0


# --- one worker --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ShardMaker:
    """The models of one process, and the folder its parts go to. ``observations`` has one simulator per part
    of the PSF clusters that a split can draw from, see :meth:`ModelSetup.part`."""

    scenes: SkySimulator
    observations: dict[str, ObservationSimulator]
    records_dir: str
    test_sources: str = SHARED

    @classmethod
    def build(cls, models: ModelSetup, records_dir: str) -> ShardMaker:
        prior = models.galaxy_prior()
        psf_sets = models.psf_sets()
        return cls(scenes=models.scene_simulator(psf_sets, prior),
                   observations=models.observation_simulators(psf_sets), records_dir=records_dir,
                   test_sources=models.test_sources)

    def warm_up(self) -> None:
        """Compile what the workers need, so that forked ones inherit it."""
        self.scenes.warm_up()
        for observation in self.observations.values():
            observation.warm_up()

    def make(self, shard: Shard) -> None:
        """Write the parts of one shard. They do not depend on the shards this process made before."""
        part = part_of_split(self.test_sources, shard.split)
        self.scenes.reset_donor_balance(part)
        rng = np.random.default_rng(shard.seed)
        reporter = Reporter.from_env()
        reporter.set_worker_step(shard.number, 0, shard.count, shard.split)
        reported = time.perf_counter()
        # The stars of a clean-only split are drawn at every visit of the training, so none are recorded.
        n_stars = 0 if shard.clean_only else None
        with (open_writer(f"clean_{shard.name}", records_dir=self.records_dir) as clean,
              self._observation_writers(shard) as observed,
              SourceCatalogWriter(sources_path(self.records_dir, shard.name)) as sources):
            for done, i in enumerate(range(shard.start, shard.start + shard.count), start=1):
                scene, drawn = self.scenes.simulate_field(rng, n_stars=n_stars)
                scene.index, scene.subset = i, shard.split
                if shard.stamps is not None:
                    scene.stamp = shard.stamps.clean_stamp(shard.split)
                clean.write(scene, index=i)
                if observed is not None:
                    lr, hr = observe_with_stars(self.observations[part], scene, drawn.get("stars"), rng)
                    lr.index = hr.index = i
                    lr.subset = hr.subset = shard.split
                    if shard.stamps is not None:
                        hr.stamp = shard.stamps.hr_stamp(shard.split)
                        lr.stamp = shard.stamps.dirty_stamp(shard.split)
                    hr_writer, lr_writer = observed
                    hr_writer.write(hr, index=i)
                    lr_writer.write(lr, index=i)
                sources.add_field(i, drawn)
                now = time.perf_counter()
                if done == shard.count or now - reported >= _REPORT_INTERVAL_S:
                    reporter.set_worker_step(shard.number, done, shard.count, shard.split)
                    reported = now

    @contextlib.contextmanager
    def _observation_writers(self, shard: Shard) -> Iterator[tuple | None]:
        """The writers of the ``hr`` and ``dirty`` parts; ``None`` for a clean-only shard, which has none."""
        if shard.clean_only:
            yield None
            return
        with (open_writer(f"hr_{shard.name}", records_dir=self.records_dir) as hr,
              open_writer(f"dirty_{shard.name}", records_dir=self.records_dir) as lr):
            yield hr, lr


#: The maker of this process. A pool passes its workers no object with every shard, so a worker keeps the
#: models here: a forked one inherits them from its parent, a spawned one builds them when it starts.
_maker: ShardMaker | None = None


def _start_worker(models: ModelSetup, records_dir: str) -> None:
    global _maker
    # There is a worker for every core, so a pool of OpenCV threads in each would only compete for them.
    # Forked workers inherit the setting.
    cv2.setNumThreads(1)
    _maker = ShardMaker.build(models, records_dir)


def _make_shard(shard: Shard) -> None:
    if _maker is None:
        raise RuntimeError("the worker has no models: it was not started by the pool of a record run")
    _maker.make(shard)


def fork_context() -> BaseContext | None:
    """The ``fork`` start method on Linux, else ``None``.

    Building the models takes about a minute (180,000 files of the galaxy atlas are checked on network
    storage), so forked workers share those of the parent. macOS cannot fork safely once its frameworks
    are loaded.
    """
    if sys.platform.startswith("linux") and "fork" in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("fork")
    return None


# --- the run -----------------------------------------------------------------------------------------------

class _Pools:
    """Starts one pool per split; forked workers of all pools share the models, built before the first."""

    def __init__(self, run: RecordRun, workers: int, reporter: Reporter) -> None:
        self._run, self._workers, self._reporter = run, workers, reporter
        self._fork = fork_context()
        self._built = False

    def make(self, shards: list[Shard]) -> None:
        """Make all shards; the first error of a worker is raised here."""
        split = shards[0].split
        if self._fork is not None and not self._built:
            self._reporter.set_stage("build the simulator")
            _start_worker(self._run.models, self._run.records_dir)
            if _maker is not None:
                _maker.warm_up()
            self._built = True
        self._reporter.set_stage(f"generate+forward {split} (×{self._workers})")
        fields = sum(shard.count for shard in shards)
        self._reporter.set_parallel(fields, self._workers, label=split)
        self._run.log(f"  {split}: {fields} pairs across {len(shards)} shards (≤{FIELDS_PER_SHARD} each), "
                      f"{self._workers} workers (run_seed={self._run.seed})")
        with self._pool() as pool:
            for done in as_completed([pool.submit(_make_shard, shard) for shard in shards]):
                done.result()

    def _pool(self) -> ProcessPoolExecutor:
        if self._fork is not None:
            return ProcessPoolExecutor(max_workers=self._workers, mp_context=self._fork)
        return ProcessPoolExecutor(max_workers=self._workers, initializer=_start_worker,
                                   initargs=(self._run.models, self._run.records_dir))


def make_records(run: RecordRun, workers: int) -> None:
    """Write all files of every split of the run with ``workers`` processes.

    The number of workers fixes the shards, and every shard has its own seed, so a replay of the run needs
    the same number. A stopped run is continued: intact fields are kept.

    Raises
    ------
    ValueError
        If the folder holds records of other settings that the run would keep. Nothing is changed then.
    """
    finished = finished_splits(
        run, [split for split in SPLITS if run.splits.selected(split) and run.splits.size(split) > 0],
        lambda split: (*run.splits.record_kinds(split), "sources"), scenes=True, observes=True, resumes=True)
    reporter = Reporter.from_env()
    provenance = run.provenance(GenerateAndConvolveProvenanceConfig(
        generation=run.models.scenes, observation=run.models.observation))
    run.log(f"  run_seed={run.seed}  (replay with --seed {run.seed})")
    run.log_observation()
    run.log_targets()
    run.remove_old_files()
    pools = _Pools(run, workers, reporter)
    for split in SPLITS:
        n = run.splits.size(split)
        if n <= 0:
            continue
        if not run.splits.selected(split):
            run.log(f"  {split}: not selected — leaving existing data untouched")
            continue
        if run.splits.clean_only(split):
            # Files of an earlier run that observed the training scenes must not be taken for this one's.
            remove_files(run.records_dir, split, OBSERVED_KINDS, log=run.log)
        if split in finished:
            run.log(f"  {split}: already complete ({n} records) — skipping")
            continue
        _make_split(run, split, workers, pools, provenance, reporter)


def _make_split(run: RecordRun, split: str, workers: int, pools: _Pools, provenance: GenerationContext | None,
                reporter: Reporter) -> None:
    n, kinds = run.splits.size(split), run.splits.record_kinds(split)
    clean_only = run.splits.clean_only(split)
    kept = KeptFields() if run.splits.is_anew(split) else keep_split(run.records_dir, split, n, kinds)
    if kept.indices:
        run.log(f"  {split}: resuming — salvaged {len(kept.indices)}/{n} pairs from a prior run; "
                f"generating {n - len(kept.indices)} more")
        continue_file_ids(run, split, provenance)
    stamps = shard_stamps(provenance, split)
    write_part_settings(run, split, stamps)
    shards = plan_shards(split, n - len(kept.indices), workers, kept=kept, run_seed=run.seed,
                         stamps=stamps, clean_only=clean_only)
    if provenance is not None:
        provenance.descriptors["shard_plan"] = describe_plan(shards, workers=workers,
                                                             kept_fields=len(kept.indices))
    started = time.perf_counter()
    if shards:
        pools.make(shards)
    reporter.set_stage(f"merging {split} shards")
    merge_shards(run.records_dir, split, kinds)
    finalize(provenance, run.records_dir, split, ("clean",), clean_only=clean_only, log=run.log)
    if not clean_only:
        parents = () if provenance is None else (provenance.file_id("clean", split),)
        finalize(provenance, run.records_dir, split, OBSERVED_KINDS, parents, log=run.log)
    remove_part_settings(run.records_dir, split)
    run.log(f"  {split}: done in {time.perf_counter() - started:.1f} s → "
            f"{'clean only' if clean_only else 'clean + hr + dirty'} {split}")


__all__ = ["ShardMaker", "fork_context", "make_records"]
