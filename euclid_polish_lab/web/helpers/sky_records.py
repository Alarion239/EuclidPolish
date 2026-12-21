"""The synthetic record splits and their SR cubes, as the console's routes read them.

The records live in :mod:`euclid_polish_lab.image.records` and the cubes made from them in
:mod:`euclid_polish_lab.eval.record_sr`; this module only gathers the two under one name.
"""
from __future__ import annotations

from euclid_polish_lab.eval.record_sr import (
    checkpoint_present,
    clear_sr,
    read_sr_manifest,
    record_sr_cube,
    sky_sr_dir,
    sr_count,
    sr_manifest_path,
    sr_path,
    sr_state,
    write_sr_manifest,
)
from euclid_polish_lab.image.records import (
    RECORD_KINDS,
    SUBSETS,
    artifact_sidecar_name,
    crc32c,
    masked_crc32c,
    present_subsets,
    read_record,
    record_count,
    record_geometry,
    record_source_detail,
    record_sources,
    records_artifact_id,
    records_fingerprint,
    records_generation,
    records_inventory,
    records_present,
    sources_csv_path,
    sources_summary,
    split_geometry,
    tfrecord_offsets,
)

__all__ = [
    "RECORD_KINDS",
    "SUBSETS",
    "artifact_sidecar_name",
    "checkpoint_present",
    "clear_sr",
    "crc32c",
    "masked_crc32c",
    "present_subsets",
    "read_record",
    "read_sr_manifest",
    "record_count",
    "record_geometry",
    "record_source_detail",
    "record_sources",
    "record_sr_cube",
    "records_artifact_id",
    "records_fingerprint",
    "records_generation",
    "records_inventory",
    "records_present",
    "sky_sr_dir",
    "sources_csv_path",
    "sources_summary",
    "split_geometry",
    "sr_count",
    "sr_manifest_path",
    "sr_path",
    "sr_state",
    "tfrecord_offsets",
    "write_sr_manifest",
]
