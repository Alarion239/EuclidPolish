"""The shards of a split: how parallel workers divide it, and what a stopped run leaves behind.

Every shard is a range of fields that one worker writes to its own parts (``clean_train.part0003.tfrecord``).
At the end the parts are joined in the order of the shard numbers and deleted. A run that finds parts keeps
their intact records and makes only the missing fields.
"""

from __future__ import annotations

import contextlib
import csv
import glob
import itertools
import math
import os
from dataclasses import dataclass
from typing import Any

import tensorflow as tf

from euclid_polish.forward.record_sets.files import (
    RECORD_KINDS,
    concatenate,
    file_path,
    remove_parts,
    sources_path,
)
from euclid_polish.forward.record_sets.request import shard_seed
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.settings import ContextThreadPool
from euclid_polish.sky.generation.gen_provenance import ShardStampPlan
from euclid_polish.sky.generation.source_catalog import SOURCE_COLS, concat_source_csvs

#: Most fields of one shard. With small shards few workers wait at the end of a split, and a stopped run
#: loses little.
FIELDS_PER_SHARD = 48


@dataclass(frozen=True)
class Shard:
    """The fields ``start`` to ``start + count`` of a split, made by one worker.

    ``seed`` gives the generator of the shard, ``stamps`` the ids of the files its records go to, and
    ``clean_only`` leaves out the observation (and the stars, see :class:`.request.SplitRequest`).
    """

    split: str
    start: int
    count: int
    number: int
    seed: tuple[int, ...]
    stamps: ShardStampPlan | None = None
    clean_only: bool = False

    @property
    def name(self) -> str:
        """The name of the shard's parts."""
        return part_name(self.split, self.number)


@dataclass(frozen=True)
class KeptFields:
    """What a stopped run left of a split: the indices of its intact fields and the next free shard number."""

    indices: tuple[int, ...] = ()
    next_shard: int = 0

    @property
    def next_field(self) -> int:
        return max(self.indices) + 1 if self.indices else 0


def part_name(split: str, number: int) -> str:
    return f"{split}.part{number:04d}"


# --- the plan ----------------------------------------------------------------------------------------------

def shard_bounds(n: int, n_shards: int) -> list[tuple[int, int]]:
    """``(start, end)`` of ``n_shards`` ranges that follow each other and cover ``n`` fields."""
    return [(round(k * n / n_shards), round((k + 1) * n / n_shards)) for k in range(n_shards)]


def shard_count(fields: int, workers: int) -> int:
    """Number of shards for ``fields`` fields, at most one per field.

    It is a multiple of ``workers``, so that all workers stay busy to the end: 25 shards on 20 workers
    would leave 15 of them idle for a whole shard.
    """
    if fields <= 0:
        return 0
    workers = max(1, int(workers))
    return min(fields, workers * math.ceil(fields / (workers * FIELDS_PER_SHARD)))


def plan_shards(split: str, fields: int, workers: int, *, kept: KeptFields, run_seed: int,
                stamps: ShardStampPlan | None, clean_only: bool) -> list[Shard]:
    """The shards that make ``fields`` new fields, numbered after everything that is ``kept``.

    New parts therefore never replace kept ones, and joining the parts by number keeps the fields in order.
    """
    bounds = shard_bounds(fields, shard_count(fields, workers))
    return [
        Shard(split, kept.next_field + start, end - start, number, shard_seed(run_seed, split, number),
              stamps, clean_only)
        for number, (start, end) in enumerate(bounds, kept.next_shard) if end > start]


def describe_plan(shards: list[Shard], *, workers: int, kept_fields: int) -> dict[str, Any]:
    """The plan for the provenance of the record files: a replay of the run must repeat it."""
    counts = [shard.count for shard in shards]
    return {
        "workers": int(workers),
        "target_fields_per_shard": FIELDS_PER_SHARD,
        "n_shards": len(shards),
        "max_fields_per_shard": max(counts, default=0),
        "new_fields": sum(counts),
        "salvaged_fields": int(kept_fields),
        "first_shard_id": shards[0].number if shards else None,
        "donor_balance": "per_shard",
    }


# --- resume ------------------------------------------------------------------------------------------------

def keep_intact_records(path: str) -> int:
    """Cut a record file before its first damaged record, and return how many records it has then.

    A worker that was killed leaves an unfinished last record.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    intact = path + ".salvage"
    n = 0
    with tf.io.TFRecordWriter(intact) as writer, contextlib.suppress(tf.errors.DataLossError):
        for raw in tf.data.TFRecordDataset(path):
            writer.write(bytes(raw.numpy()))
            n += 1
    os.replace(intact, path)
    return n


def keep_first_records(path: str, n: int) -> None:
    """Cut a record file to its first ``n`` records."""
    shorter = path + ".trunc"
    with tf.io.TFRecordWriter(shorter) as writer:
        for raw in tf.data.TFRecordDataset(path).take(n):
            writer.write(bytes(raw.numpy()))
    os.replace(shorter, path)


def field_indices(path: str) -> list[int]:
    """The field index of every record of a file. The pixels are not decoded."""
    feature = {"index": tf.io.FixedLenFeature([], tf.int64)}
    return [int(tf.io.parse_single_example(raw, feature)["index"].numpy())
            for raw in tf.data.TFRecordDataset(path)]


def keep_sources(path: str, fields: set[int]) -> None:
    """Cut a source catalog to the complete rows of ``fields``; a killed worker leaves half a last row."""
    if not os.path.isfile(path):
        return
    with open(path, newline="") as catalog, open(path + ".tmp", "w", newline="") as shorter:
        # A last line without its end can lack a part of its last value, which the number of values hides.
        rows = csv.reader(line for line in catalog if line.endswith("\n"))
        kept = csv.writer(shorter)
        kept.writerows(itertools.islice(rows, 1))
        kept.writerows(row for row in rows if len(row) == len(SOURCE_COLS) and row[0].strip().isdigit()
                       and int(row[0]) in fields)
    os.replace(path + ".tmp", path)


def shard_numbers(records_dir: str, split: str) -> list[int]:
    """The numbers of the shards of a split that have a part on disk, in order."""
    prefix = os.path.join(records_dir, f"clean_{split}.part")
    numbers = (path[len(prefix):].split(".", 1)[0] for path in glob.glob(prefix + "*"))
    return sorted(int(number) for number in numbers if number.isdigit())


def keep_shard(records_dir: str, split: str, number: int, limit: int,
               kinds: tuple[str, ...] = RECORD_KINDS) -> list[int]:
    """Cut the parts of one shard to the fields that all of them hold, at most ``limit``; return the indices.

    The worker writes the files of a field one after the other, so a kill can leave them of different
    length. A shard without an intact field is deleted.
    """
    name = part_name(split, number)
    parts = {kind: tfrecord_path(records_dir, f"{kind}_{name}") for kind in kinds}
    sources = sources_path(records_dir, name)
    counts = {kind: keep_intact_records(path) for kind, path in parts.items()}
    n = min(min(counts.values()), max(0, limit))
    if n <= 0:
        for path in (*parts.values(), sources):
            with contextlib.suppress(OSError):
                os.remove(path)
        return []
    for kind, path in parts.items():
        if counts[kind] > n:
            keep_first_records(path, n)
    indices = field_indices(parts["clean"])
    keep_sources(sources, set(indices))
    return indices


def keep_split(records_dir: str, split: str, limit: int, kinds: tuple[str, ...] = RECORD_KINDS) -> KeptFields:
    """Keep the intact fields of every shard of a split, at most ``limit`` in all."""
    numbers = shard_numbers(records_dir, split)
    kept: list[int] = []
    for number in numbers:
        kept += keep_shard(records_dir, split, number, limit - len(kept), kinds)
    return KeptFields(tuple(kept), numbers[-1] + 1 if numbers else 0)


def merge_shards(records_dir: str, split: str, kinds: tuple[str, ...] = RECORD_KINDS) -> None:
    """Join the parts of a split in the order of the shards, then delete them.

    Every file appears in one step, and the parts go last: a run stopped while it joins finds them again.
    """
    names = [part_name(split, number) for number in shard_numbers(records_dir, split)]

    def merge(kind: str) -> None:
        path = file_path(records_dir, kind, split)
        concatenate([file_path(records_dir, kind, name) for name in names], path + ".tmp")
        os.replace(path + ".tmp", path)

    # The files do not depend on each other, and a training split is 60 GB to copy on network storage.
    with ContextThreadPool(max_workers=len(kinds)) as pool:
        list(pool.map(merge, kinds))
    concat_source_csvs([sources_path(records_dir, name) for name in names], sources_path(records_dir, split))
    remove_parts(records_dir, split)


__all__ = [
    "FIELDS_PER_SHARD", "KeptFields", "Shard", "describe_plan", "field_indices", "keep_first_records",
    "keep_intact_records", "keep_shard", "keep_sources", "keep_split", "merge_shards", "part_name",
    "plan_shards", "shard_bounds", "shard_count", "shard_numbers",
]
