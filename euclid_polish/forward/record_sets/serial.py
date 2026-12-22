"""A record set made in one process: first the scenes, then their observations."""

from __future__ import annotations

import os
import time

import tensorflow as tf
from tqdm import tqdm

from euclid_polish.forward.record_sets.continuation import finished_splits
from euclid_polish.forward.record_sets.description import file_descriptors
from euclid_polish.forward.record_sets.files import (
    SPLITS,
    remove_files,
    sources_path,
)
from euclid_polish.forward.record_sets.observation import recorded_test_sources
from euclid_polish.forward.record_sets.provenance import FileStamps, finalize
from euclid_polish.forward.record_sets.request import OBSERVATION_STREAM, SCENE_STREAM, RecordRun, split_rng
from euclid_polish.forward.record_sets.starfull import observe_with_stars, recorded_stars
from euclid_polish.image.tfio import deserialize_image, open_writer, tfrecord_path
from euclid_polish.observability.reporter import Reporter
from euclid_polish.observability.resource_sampler import ResourceSampler
from euclid_polish.provenance.ids import ProvId
from euclid_polish.sky.generation.gen_provenance import GenerationContext
from euclid_polish.sky.generation.sky_simulator import SkySimulator
from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator

#: The files of a split that come from the observation of its scenes.
OBSERVED_KINDS = ("hr", "dirty")


class _Progress:
    """The fields a run has done of all it was asked for, for the console."""

    def __init__(self, stage: str, total: int) -> None:
        self._reporter = Reporter.from_env()
        self._total = total
        self._done = 0
        self._stage = stage

    def start(self, *, sample_resources: bool = False) -> None:
        if sample_resources:
            ResourceSampler(self._reporter).start()
        self._reporter.set_stage(self._stage)

    def add(self, fields: int, label: str) -> None:
        self._done += fields
        self._reporter.set_step(self._done, self._total, label)


def generate_scenes(run: RecordRun, simulator: SkySimulator) -> None:
    """Write ``clean_<split>`` and its source catalog for every split of the run.

    ``simulator`` is that of the run's models; the caller builds it, because it needs the galaxy atlas.
    """
    os.makedirs(run.records_dir, exist_ok=True)
    finished = finished_splits(
        run, [split for split in SPLITS if run.splits.selected(split) and run.splits.size(split) > 0],
        lambda _split: ("clean", "sources"), scenes=True)
    provenance = run.provenance(run.models.scenes, observes=False)
    run.log(f"  run_seed={run.seed}  (replay with --seed {run.seed})")
    run.log_targets()
    run.remove_old_files()
    progress = _Progress("generating clean HR fields", run.splits.total)
    progress.start(sample_resources=True)
    for split in SPLITS:
        n = run.splits.size(split)
        if n <= 0:
            continue
        if not run.splits.selected(split):
            run.log(f"  {split}: not selected — leaving existing data untouched")
        elif split in finished:
            run.log(f"  {split}: clean already complete ({n} records) — skipping")
            progress.add(n, f"{split} already complete")
        else:
            _generate_split(run, split, simulator, provenance, progress)


def _generate_split(run: RecordRun, split: str, simulator: SkySimulator, provenance: GenerationContext | None,
                    progress: _Progress) -> None:
    n = run.splits.size(split)
    # With its own generator and an unused set of donors every split replays, whatever the run does before it.
    rng = split_rng(run.seed, split, SCENE_STREAM)
    simulator.reset_donor_balance(run.models.part(split))
    run.log(f"  {split}: generating {n} images  (run_seed={run.seed})")
    started = time.perf_counter()
    stamps = FileStamps(provenance, split)
    # Live training draws the stars of the train split at every visit, so its scenes record none.
    n_stars = 0 if run.splits.clean_only(split) else None
    # Every scene goes to disk at once: 6400 scenes of 510² pixels and 4 bands are 26 GB.
    with (open_writer(f"clean_{split}", records_dir=run.records_dir) as writer,
          SourceCatalogWriter(sources_path(run.records_dir, split)) as sources):
        for i in tqdm(range(n), desc=f"  {split}", unit="img"):
            scene, drawn = simulator.simulate_field(rng, n_stars=n_stars)
            scene.index, scene.subset = i, split
            scene.stamp = stamps.of("clean")
            writer.write(scene, index=i)
            sources.add_field(i, drawn)
            progress.add(1, f"generate {split} {i + 1}/{n}")
    finalize(provenance, run.records_dir, split, ("clean",), clean_only=run.splits.clean_only(split),
             log=run.log)
    run.log(f"  {split}: done — {writer.count} → {writer.path}  ({time.perf_counter() - started:.1f} s)")


def observe_scenes(run: RecordRun) -> None:
    """Write ``hr_<split>`` and ``dirty_<split>`` from the scenes and their recorded stars on disk."""
    finished = finished_splits(
        run, [split for split in SPLITS if run.splits.selected(split) and not run.splits.clean_only(split)
              and os.path.exists(tfrecord_path(run.records_dir, f"clean_{split}"))],
        lambda _split: OBSERVED_KINDS, observes=True)
    if run.splits.anew or run.splits.force:
        for split in SPLITS:
            if run.splits.is_anew(split):
                # The scenes are the input of this step, so they stay.
                remove_files(run.records_dir, split, OBSERVED_KINDS, log=run.log)
    psf_sets = run.models.psf_sets()
    for band, psf_set in psf_sets.items():
        run.log(f"  PSF[{band}]: {psf_set.n} kernel(s), shape={psf_set.shape}, {psf_set.pixel_scale}\"/pix")
    simulators = run.models.observation_simulators(psf_sets)
    run.log_observation()
    provenance = run.provenance(run.models.observation, makes_scenes=False)
    run.log(f"  run_seed={run.seed}  (replay with --seed {run.seed})")
    scenes = {split: _count_scenes(run.records_dir, split) for split in SPLITS}
    progress = _Progress("forward-modelling HR → LR",
                         sum(n for split, n in scenes.items() if run.splits.selected(split)))
    progress.start()
    for split in SPLITS:
        path = tfrecord_path(run.records_dir, f"clean_{split}")
        if not run.splits.selected(split):
            run.log(f"  {split}: not selected — leaving existing data untouched")
        elif not os.path.exists(path):
            run.log(f"⚠️  {path} not found, skipping {split}")
        elif run.splits.clean_only(split):
            remove_files(run.records_dir, split, OBSERVED_KINDS, log=run.log)
            run.log(f"  {split}: on-the-fly mode — clean only, skipping hr + dirty")
            progress.add(scenes[split], f"{split} clean-only (on-the-fly)")
        elif split in finished:
            run.log(f"  {split}: already complete — skipping")
            progress.add(scenes[split], f"{split} already complete")
        else:
            _check_scene_sources(run, path)
            simulator = simulators[run.models.part(split)]
            _observe_split(run, split, scenes[split], simulator, provenance, progress)


def _count_scenes(records_dir: str, split: str) -> int:
    path = tfrecord_path(records_dir, f"clean_{split}")
    return sum(1 for _ in tf.data.TFRecordDataset(path)) if os.path.exists(path) else 0


def _check_scene_sources(run: RecordRun, path: str) -> None:
    """Raise ValueError if the scenes were made for another choice of the galaxies of the test."""
    made_with = recorded_test_sources(path)
    if made_with != run.models.test_sources:
        raise ValueError(f"{path} was generated with test_sources={made_with!r}, but this run observes with "
                         f"{run.models.test_sources!r}; use the same value or generate the scenes again")


def _scene_file_id(path: str) -> ProvId | None:
    """The id of a record file, which every record of it carries; ``None`` for unstamped or no records."""
    for raw in tf.data.TFRecordDataset(path).take(1):
        stamp = deserialize_image(raw).prov_stamp()
        return None if stamp is None else stamp.id
    return None


def _observe_split(run: RecordRun, split: str, n: int, simulator: ObservationSimulator,
                   provenance: GenerationContext | None, progress: _Progress) -> None:
    path = tfrecord_path(run.records_dir, f"clean_{split}")
    stars = recorded_stars(run.records_dir, split)
    scene_file = _scene_file_id(path)
    parents = () if scene_file is None else (scene_file,)
    stamps = FileStamps(provenance, split, parents)
    rng = split_rng(run.seed, split, OBSERVATION_STREAM)
    run.log(f"  {split}: forward-modelling {n} fields  (run_seed={run.seed})")
    started = time.perf_counter()
    with (open_writer(f"hr_{split}", records_dir=run.records_dir) as hr_writer,
          open_writer(f"dirty_{split}", records_dir=run.records_dir) as lr_writer):
        for i, raw in enumerate(tqdm(tf.data.TFRecordDataset(path), desc=f"  {split}", unit="img", total=n)):
            lr, hr = observe_with_stars(simulator, deserialize_image(raw), stars.get(i), rng)
            # All files of a split pair by the position of the scene.
            lr.index = hr.index = i
            lr.subset = hr.subset = split
            hr.stamp, lr.stamp = stamps.of("hr"), stamps.of("dirty")
            hr_writer.write(hr, index=i)
            lr_writer.write(lr, index=i)
            progress.add(1, f"forward {split} {i + 1}/{n}")
    if provenance is not None:
        # The scenes of this file were made by an earlier run, with the settings that their own file says.
        provenance.descriptors.pop("scenes", None)
        provenance.descriptors |= {name: value for name, value in file_descriptors(path).items()
                                   if name == "scenes"}
    finalize(provenance, run.records_dir, split, OBSERVED_KINDS, parents, log=run.log)
    run.log(f"  {split}: done in {time.perf_counter() - started:.1f} s → "
            f"kept clean + wrote hr + dirty {split}")


__all__ = ["OBSERVED_KINDS", "generate_scenes", "observe_scenes"]
