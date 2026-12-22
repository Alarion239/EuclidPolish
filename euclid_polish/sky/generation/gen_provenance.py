"""Provenance helpers for the synthetic generation pipeline.

A generation run (one ``run_pipeline`` invocation, per subset) mints a
:meth:`Process.generation` record whose config is frozen from the live
``SkySimulatorConfig`` / ``ObservationSimulatorConfig``. Every record it
writes is stamped with its *file-level* artifact id (so all records in
``clean_train.tfrecord`` share one id, addressed individually by their index)
plus the run id. The whole thing is best-effort: :func:`make_generation_context`
returns ``None`` on failure, in which case callers write unstamped records.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.gitinfo import capture_git
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import (
    Artifact,
    ConfigSnapshot,
    Format,
    Process,
    Stamp,
)
from euclid_polish.provenance.store import ProvStore

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig
    from euclid_polish.sky.observation.observation_simulator import (
        ObservationSimulatorConfig,
    )


@dataclass(frozen=True)
class GenerateAndConvolveProvenanceConfig:
    """Frozen inputs for a combined parallel generation/forward pass.

    The combined path produces clean scenes and delivered-grid observations in
    one run, so its provenance captures both configuration domains. The
    observation config carries the ``noise_model`` identity that training
    checks before it uses these records.
    """

    generation: SkySimulatorConfig
    observation: ObservationSimulatorConfig


@dataclass
class GenerationContext:
    """Shared identity for one generation run and the files it writes."""

    store: ProvStore
    run_id: ProvId
    git: dict[str, Any] | None = None
    #: The run's master RNG seed (recorded on the ``Process.generation``). With
    #: the same split sizes and ``--gen-workers`` (which fix the shard plan) it
    #: replays an uninterrupted run's images and source rows. ``None`` if the
    #: run is unseeded.
    seed: int | None = None
    #: Extra descriptors every record file of the run carries (e.g.
    #: ``psf_kinds``: which bands used an empirical ePSF or the Gaussian
    #: fallback), merged under ``kind``/``subset``.
    descriptors: dict[str, Any] = field(default_factory=dict)
    _file_ids: dict[tuple[str, str], ProvId] = field(default_factory=dict)

    def file_id(self, kind: str, subset: str) -> ProvId:
        """The (stable) artifact id for the ``kind``/``subset`` record file."""
        key = (kind, subset)
        fid = self._file_ids.get(key)
        if fid is None:
            fid = self.store.mint()
            self._file_ids[key] = fid
        return fid

    def continue_file(self, kind: str, subset: str, file_id: ProvId) -> None:
        """Take the id of a record file that a stopped run began and this one completes."""
        self._file_ids[(kind, subset)] = file_id

    def stamp(self, kind: str, subset: str, *,
              parents: Sequence[ProvId] = ()) -> Stamp:
        """The stamp every record of this ``kind``/``subset`` carries."""
        return Stamp(
            id=self.file_id(kind, subset),
            produced_by=self.run_id,
            parents=tuple(parents),
            schema_version=3,
            subset=subset,
        )

    def finalize(self, kind: str, subset: str, path: str, *,
                 parents: Sequence[ProvId] = ()) -> Artifact:
        """Persist the file-level sky-TFRecord :class:`Artifact` next to the data."""
        art = Artifact.sky_tfrecord(
            id=self.file_id(kind, subset),
            git=self.git,
            produced_by=self.run_id,
            format=Format.TFRECORD,
            path=path,
            parents=tuple(parents),
            descriptors={**self.descriptors, "kind": kind, "subset": subset},
        )
        self.store.put(art, sidecar_dir=os.path.dirname(path) or None)
        return art


@dataclass(frozen=True)
class ShardStampPlan:
    """Pre-minted ids for one subset of a parallel generation run.

    Picklable and store-free, so the parent mints the ids once and ships the
    plan to each worker process; workers stamp records without touching a store.
    The three record files of a subset share one id each; hr/dirty parent on the
    clean file.
    """

    run_id: ProvId
    clean_id: ProvId
    hr_id: ProvId
    dirty_id: ProvId

    def clean_stamp(self, subset: str) -> Stamp:
        return Stamp(id=self.clean_id, produced_by=self.run_id,
                     schema_version=3, subset=subset)

    def hr_stamp(self, subset: str) -> Stamp:
        return Stamp(id=self.hr_id, produced_by=self.run_id,
                     parents=(self.clean_id,), schema_version=3, subset=subset)

    def dirty_stamp(self, subset: str) -> Stamp:
        return Stamp(id=self.dirty_id, produced_by=self.run_id,
                     parents=(self.clean_id,), schema_version=3, subset=subset)


def begin_generation_run(store: ProvStore, cfg: Any, *,
                         parents: Sequence[ProvId] = (),
                         git: dict[str, Any] | None = None,
                         seed: int | None = None) -> GenerationContext:
    """Mint + persist a generation :class:`Process` and return its context.

    ``seed`` is the run's master RNG seed; it is recorded on the persisted
    ``Process.generation``; with the same split sizes and worker count (the
    shard plan, recorded per artifact) it replays the run's images and source
    rows deterministically.
    """
    run = Process.generation(
        id=store.mint(),
        git=git,
        parents=tuple(parents),
        config=ConfigSnapshot.from_dataclass(cfg),
        status="ok",
        seed=seed,
    )
    store.put(run)
    return GenerationContext(store=store, run_id=run.id, git=git, seed=seed)


def make_generation_context(cfg: Any, *,
                            parents: Sequence[ProvId] = (),
                            seed: int | None = None) -> GenerationContext | None:
    """The context of a run in the project's default store; ``None``, with a warning, if it cannot be written.

    ``seed`` (the run's master RNG seed) is recorded on the ``Process.generation``
    so the run is reproducible from provenance alone.
    """
    try:
        store = default_store()
        return begin_generation_run(store, cfg, parents=parents,
                                    git=capture_git(), seed=seed)
    except (OSError, ValueError) as exc:
        _LOGGER.warning("The records of this run are written without provenance: %r", exc)
        return None
