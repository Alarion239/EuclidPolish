"""The identity of the record files of a run: stamps on their records and one description per file.

A run without a usable provenance store (``context`` is ``None``) writes unstamped records.
:func:`record_noise_model` and :func:`record_psf_wings` go the other way, from a file to what it was generated
with.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from glob import glob
from typing import Any

from euclid_polish.image.collection import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp
from euclid_polish.sky.generation.gen_provenance import GenerationContext, ShardStampPlan
from euclid_polish.sky.observation.psf_wings import AS_MEASURED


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


def find_noise_model(value: Any) -> str | None:
    """Return the first ``noise_model`` entry anywhere in a nested configuration."""
    if isinstance(value, dict):
        direct = value.get("noise_model")
        if isinstance(direct, str) and direct:
            return direct
        values: Iterable[Any] = value.values()
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return None
    return next((found for nested in values if (found := find_noise_model(nested))), None)


def record_noise_model(path: str) -> str | None:
    """Return the noise model that a record file was generated with.

    The stamp on its first record names the run that wrote it. ``None`` if the file has no stamp, or if the
    local provenance store does not know the run.
    """
    image = next(iter(ImageSet.read(path, num_images=1)))
    stamp = image.prov_stamp()
    if stamp is None or stamp.produced_by is None:
        return None
    process = default_store().get_or_none(stamp.produced_by)
    return find_noise_model(getattr(getattr(process, "config", None), "fields", None))


def record_psf_wings(path: str) -> str:
    """Return the wings of the PSFs that a ``dirty`` record file was observed with.

    The description next to the file says it, or that in the local provenance store. A file that says nothing,
    or that has no record, is older than the choice, so its wings are as measured.
    """
    stamp = next((image.prov_stamp() for image in ImageSet.read(path, num_images=1)), None)
    if stamp is None:
        return AS_MEASURED
    descriptors: dict[str, Any] = {}
    for sidecar in glob(os.path.join(os.path.dirname(os.path.abspath(path)), f"{stamp.id}.*.json")):
        with open(sidecar, encoding="utf-8") as stream:
            descriptors = json.load(stream).get("descriptors") or {}
    descriptors = descriptors or getattr(default_store().get_or_none(stamp.id), "descriptors", None) or {}
    return str(descriptors.get("psf_wings", AS_MEASURED))


__all__ = ["FileStamps", "finalize", "find_noise_model", "record_noise_model", "record_psf_wings",
           "shard_stamps"]
