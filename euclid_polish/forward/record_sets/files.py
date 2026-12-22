"""The files of a split of a record set, and whether they are complete."""

from __future__ import annotations

import contextlib
import glob
import json
import os
import shutil
from collections.abc import Callable, Iterable

import tensorflow as tf

from euclid_polish.image.tfio import tfrecord_path

SPLITS = ("train", "validate", "test")
#: The record files of a split: the starless scenes, the target and the input.
RECORD_KINDS = ("clean", "hr", "dirty")
#: The files of a split: its record files and the catalog of what was drawn.
KINDS = (*RECORD_KINDS, "sources")

_COPY_BLOCK_BYTES = 4 * 1024 * 1024


def sources_path(records_dir: str, name: str) -> str:
    """The source catalog of a split, or of one part of it (``train.part0003``)."""
    return tfrecord_path(records_dir, f"sources_{name}").replace(".tfrecord", ".csv")


def file_path(records_dir: str, kind: str, name: str) -> str:
    """The file of one of :data:`KINDS` of a split or of one part of it."""
    if kind == "sources":
        return sources_path(records_dir, name)
    return tfrecord_path(records_dir, f"{kind}_{name}")


def count_records(path: str) -> int | None:
    """Number of records of a TFRecord file; ``None`` when it is missing or ends in the middle of a record."""
    if not os.path.exists(path):
        return None
    try:
        return sum(1 for _ in tf.data.TFRecordDataset(path))
    except tf.errors.DataLossError:
        return None


def is_complete(records_dir: str, split: str, kinds: Iterable[str], n: int) -> bool:
    """Whether every file of ``kinds`` is finished and every record file holds exactly ``n`` records.

    A left part means that a run or its merge was stopped, whatever the final files count: parts are
    deleted last. The rows of the source catalog say nothing, because an empty field has none; the
    catalog is written in one step, so it is complete when it exists.
    """
    if glob.glob(os.path.join(records_dir, f"*_{split}.part*")):
        return False
    for kind in kinds:
        path = file_path(records_dir, kind, split)
        if kind == "sources":
            if n > 0 and not os.path.exists(path):
                return False
        elif count_records(path) != n:
            return False
    return True


def remove_files(records_dir: str, split: str, kinds: tuple[str, ...] = KINDS, *,
                 log: Callable[[str], None]) -> None:
    """Delete the finished files of a split and their provenance.

    A run that makes a split anew does this before it starts. Were the files only overwritten at the end,
    a run stopped in between would leave old files with the right number of records, which the next run
    would take for its own.
    """
    removed = []
    for kind in kinds:
        path = file_path(records_dir, kind, split)
        if os.path.isfile(path):
            os.remove(path)
            removed.append(os.path.basename(path))
    if removed:
        log(f"  {split}: deleted stale final(s) {', '.join(removed)} "
            "(destructive regeneration starts clean)")
    remove_descriptions(records_dir, split, kinds)


def remove_descriptions(records_dir: str, split: str, kinds: Iterable[str]) -> None:
    """Delete the descriptions of the record files of a split."""
    kinds = tuple(kinds)
    for sidecar in glob.glob(os.path.join(records_dir, "*.skytfrecordartifact.json")):
        # A sidecar that cannot be read names no split, so it stays.
        with contextlib.suppress(OSError, ValueError):
            with open(sidecar) as handle:
                described = json.load(handle).get("descriptors", {})
            if described.get("kind") in kinds and described.get("subset") == split:
                os.remove(sidecar)


def remove_parts(records_dir: str, split: str) -> None:
    """Delete the parts of a split. A run with another number of shards would not write over them."""
    for kind in KINDS:
        for path in glob.glob(os.path.join(records_dir, f"{kind}_{split}.part*")):
            with contextlib.suppress(OSError):
                os.remove(path)


def concatenate(parts: Iterable[str], path: str) -> None:
    """Join TFRecord files in the given order; missing parts are skipped.

    A TFRecord file is a sequence of framed records without a header, so joining the bytes joins the records.
    """
    with open(path, "wb") as joined:
        for part in parts:
            if os.path.exists(part):
                with open(part, "rb") as handle:
                    shutil.copyfileobj(handle, joined, length=_COPY_BLOCK_BYTES)


__all__ = [
    "KINDS", "RECORD_KINDS", "SPLITS", "concatenate", "count_records", "file_path", "is_complete",
    "remove_descriptions", "remove_files", "remove_parts", "sources_path",
]
