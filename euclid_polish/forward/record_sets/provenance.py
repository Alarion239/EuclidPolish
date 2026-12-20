"""The identity of the record files of a run: stamps on their records and one description per file.

A run without a usable provenance store (``context`` is ``None``) writes unstamped records.
"""

from __future__ import annotations

from collections.abc import Callable

from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp
from euclid_polish.sky.generation.gen_provenance import GenerationContext, ShardStampPlan


class FileStamps:
    """The stamps of the records of one split: all records of a file share one."""

    def __init__(self, context: GenerationContext | None, split: str,
                 parents: tuple[ProvId, ...] = ()) -> None:
        self._context, self._split, self._parents = context, split, parents

    def of(self, kind: str) -> Stamp | None:
        if self._context is None:
            return None
        return self._context.stamp(kind, self._split, parents=self._parents)


def shard_stamps(context: GenerationContext | None, split: str) -> ShardStampPlan | None:
    """The ids of the files of a split, fixed before its shards go to workers that have no store."""
    if context is None:
        return None
    return ShardStampPlan(run_id=context.run_id, clean_id=context.file_id("clean", split),
                          hr_id=context.file_id("hr", split), dirty_id=context.file_id("dirty", split))


def finalize(context: GenerationContext | None, records_dir: str, split: str, kinds: tuple[str, ...],
             parents: tuple[ProvId, ...] = (), *, log: Callable[[str], None]) -> None:
    """Store the description of finished record files. Without it the records are still whole, so a failure
    to write it is only reported."""
    if context is None:
        return
    try:
        for kind in kinds:
            context.finalize(kind, split, tfrecord_path(records_dir, f"{kind}_{split}"), parents=parents)
    except OSError as error:
        log(f"  ⚠️  {split}: provenance of {' + '.join(kinds)} not written: {error}")


__all__ = ["FileStamps", "finalize", "shard_stamps"]
