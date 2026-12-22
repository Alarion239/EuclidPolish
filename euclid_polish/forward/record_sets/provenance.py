"""The identity of the record files of a run: stamps on their records and one description per file.

A run without a usable provenance store (``context`` is ``None``) writes unstamped records.
:func:`record_noise_model` goes the other way, from a file to what it was generated with.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from euclid_polish.forward.record_sets.files import remove_descriptions
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp
from euclid_polish.psf.cluster_positions import HELD_OUT_CLUSTERS
from euclid_polish.psf.fingerprint import PSF_KERNELS
from euclid_polish.sky.generation.gen_provenance import GenerationContext, ShardStampPlan

#: What the description of a split that is only clean leaves out: its scenes show no PSF and are not observed.
_OF_THE_OBSERVATION = ("observation", PSF_KERNELS, HELD_OUT_CLUSTERS, "psf_kinds")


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
             parents: tuple[ProvId, ...] = (), *, clean_only: bool = False,
             log: Callable[[str], None]) -> None:
    """Store the description of finished record files in place of an earlier one. Without it the records are
    still whole, so a failure to write it is only reported. The files of a ``clean_only`` split say nothing
    of a PSF or an observation."""
    remove_descriptions(records_dir, split, kinds)
    if context is None:
        return
    if clean_only:
        context = replace(context, descriptors={name: value for name, value in context.descriptors.items()
                                                if name not in _OF_THE_OBSERVATION})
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


__all__ = ["FileStamps", "finalize", "find_noise_model", "record_noise_model", "shard_stamps"]
