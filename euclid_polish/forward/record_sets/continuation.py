"""What a run finds of its splits, and whether it was made with the same settings.

Fields of two settings in one file would be a record set that no description fits, so a run that finds records
of other settings stops before it changes a file. While the parts of a split exist, their settings lie next
to them in ``settings_<split>.json``; afterwards the descriptions of the files say them.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable, Iterable
from typing import Any

from euclid_polish.forward.record_sets.description import (
    SCENE_CORRECTIONS,
    MissingDescriptionError,
    describe_scenes,
    file_descriptors,
    scene_differences,
)
from euclid_polish.forward.record_sets.files import is_complete
from euclid_polish.forward.record_sets.observation import observation_differences
from euclid_polish.forward.record_sets.request import RecordRun
from euclid_polish.forward.record_sets.shards import shard_numbers
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.io.holdout import SHARED
from euclid_polish.provenance.ids import ProvId
from euclid_polish.psf.cluster_positions import HELD_OUT_CLUSTERS
from euclid_polish.psf.fingerprint import PSF_KERNELS, kernel_differences
from euclid_polish.sky.generation.gen_provenance import GenerationContext, ShardStampPlan
from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS

_WHERE = "in this run"


def _settings_path(records_dir: str, split: str) -> str:
    return os.path.join(records_dir, f"settings_{split}.json")


def write_part_settings(run: RecordRun, split: str, stamps: ShardStampPlan | None) -> None:
    """Say how the parts of a split are made and which ids they carry, before the first of them exists."""
    models = run.models
    settings: dict[str, Any] = {"test_sources": models.test_sources,
                                "scenes": describe_scenes(models.scenes, models.population)}
    if not run.splits.clean_only(split):
        settings |= {"observation": models.described_observation(), **models.described_kernels()}
    if stamps is not None:
        settings["ids"] = {"clean": str(stamps.clean_id), "hr": str(stamps.hr_id),
                           "dirty": str(stamps.dirty_id)}
    path = _settings_path(run.records_dir, split)
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(settings, stream, indent=2)
    os.replace(path + ".tmp", path)


def continue_file_ids(run: RecordRun, split: str, context: GenerationContext | None) -> None:
    """Give the files of a continued split the ids that its kept parts carry, so that a file has one id."""
    if context is not None:
        for kind, file_id in _part_settings(run.records_dir, split).get("ids", {}).items():
            context.continue_file(kind, split, ProvId(file_id))


def remove_part_settings(records_dir: str, split: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.remove(_settings_path(records_dir, split))


def _part_settings(records_dir: str, split: str) -> dict[str, Any]:
    """The settings of the parts of a split; nothing for parts of a run that did not write them."""
    try:
        with open(_settings_path(records_dir, split), encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def _file_settings(records_dir: str, split: str, *, scenes: bool, observes: bool) -> dict[str, Any]:
    """The settings of the finished files of a split, from the clean file and the dirty one."""
    settings: dict[str, Any] = {}
    for kind, names, wanted in (("clean", ("scenes",), scenes),
                                ("dirty", ("observation", PSF_KERNELS, HELD_OUT_CLUSTERS), observes)):
        if wanted:
            # A file that nothing describes is treated like one that is older than the descriptions.
            with contextlib.suppress(MissingDescriptionError):
                said = file_descriptors(tfrecord_path(records_dir, f"{kind}_{split}"))
                settings |= {key: said[key] for key in (*names, "test_sources") if key in said}
    return settings


def _differences(run: RecordRun, found: dict[str, Any], *, scenes: bool, observes: bool) -> list[str]:
    """What this run would make differently. Where records do not describe themselves, only the settings that
    correct the simulation are compared: they are younger than such records, so the records have none on."""
    models, lines = run.models, []
    if scenes:
        lines += scene_differences(found.get("scenes", {}), describe_scenes(models.scenes, models.population),
                                   None if "scenes" in found else SCENE_CORRECTIONS, where=_WHERE)
    if observes:
        lines += observation_differences(found.get("observation", {}), models.described_observation(),
                                         ignore=(),
                                         names=None if "observation" in found else OBSERVATION_CORRECTIONS,
                                         where=_WHERE)
    sources = found.get("test_sources", SHARED)
    if sources != models.test_sources:
        lines.append(f"test_sources: {sources!r} in the records, {models.test_sources!r} {_WHERE}")
    return lines + (_kernel_lines(found, models.described_kernels()) if observes else [])


def _kernel_lines(found: dict[str, Any], ours: dict[str, Any]) -> list[str]:
    """How the kernels of this run differ. The held-out clusters are compared if both sides hold some out."""
    lines = []
    if PSF_KERNELS in found:
        lines += kernel_differences(found[PSF_KERNELS], ours[PSF_KERNELS], where=_WHERE)
    if HELD_OUT_CLUSTERS in ours and found.get("test_sources", SHARED) != SHARED:
        theirs = found.get(HELD_OUT_CLUSTERS)
        if theirs != ours[HELD_OUT_CLUSTERS]:
            lines.append(f"{HELD_OUT_CLUSTERS}: {theirs or 'not recorded'} in the records, "
                         f"{ours[HELD_OUT_CLUSTERS]} {_WHERE}")
    return lines


def finished_splits(run: RecordRun, splits: Iterable[str], kinds: Callable[[str], tuple[str, ...]], *,
                    scenes: bool = False, observes: bool = False, resumes: bool = False) -> frozenset[str]:
    """The splits that are complete, so that the run leaves them alone. A split made anew is none.

    Parameters
    ----------
    run : RecordRun
    splits : iterable of str
        The splits that the run is to make.
    kinds : callable
        The files that the run makes of a split.
    scenes, observes : bool
        Whether the run makes the scenes, and whether it observes them. Only the settings of these steps are
        compared, and the observation not for a split that stays clean.
    resumes : bool
        Whether the run keeps the parts of a stopped one.

    Raises
    ------
    ValueError
        Naming every setting of this run with which the records it finds were not made.
    """
    finished, lines, refused = [], [], []
    for split in splits:
        if run.splits.is_anew(split):
            continue
        steps = {"scenes": scenes, "observes": observes and not run.splits.clean_only(split)}
        if resumes and shard_numbers(run.records_dir, split):
            found = _part_settings(run.records_dir, split)
        elif is_complete(run.records_dir, split, kinds(split), run.splits.size(split)):
            finished.append(split)
            found = _file_settings(run.records_dir, split, **steps)
        else:
            continue
        if steps["observes"] and PSF_KERNELS not in found:
            run.log(f"  ⚠ {split}: the records do not say with which PSF kernels they were observed, so the "
                    "kernels were not compared with those of this run")
        if differing := _differences(run, found, **steps):
            refused.append(split)
            lines += [f"{split}: {line}" for line in differing]
    if refused:
        raise ValueError("\n    ".join((f"{run.records_dir} holds records of other settings:", *lines))
                         + "\n  use the settings of the records, or make the splits anew: "
                           f"--regenerate-splits {','.join(refused)}")
    return frozenset(finished)


__all__ = ["continue_file_ids", "finished_splits", "remove_part_settings", "write_part_settings"]
