"""A stopped run that makes a record set is continued: what counts as complete, and what is kept."""

from __future__ import annotations

import csv
import json
import os

import tensorflow as tf

from euclid_polish.forward.record_sets import serial
from euclid_polish.forward.record_sets.files import concatenate, count_records, is_complete, remove_parts
from euclid_polish.forward.record_sets.shards import (
    KeptFields,
    field_indices,
    keep_first_records,
    keep_intact_records,
    keep_shard,
    keep_sources,
    keep_split,
    merge_shards,
    shard_numbers,
)
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.sky.generation.source_catalog import SOURCE_COLS, concat_source_csvs, read_sources
from scripts import run_pipeline as rp
from tests._record_sets import make_shard, small_models


def _write_dummy_tfrecord(path: str, n: int) -> None:
    with tf.io.TFRecordWriter(path) as w:
        for i in range(n):
            w.write(f"rec{i}".encode())


# --------------------------------------------------------------------------
# count_records
# --------------------------------------------------------------------------

def test_count_tfrecords_counts_records(tmp_path):
    p = str(tmp_path / "x.tfrecord")
    _write_dummy_tfrecord(p, 5)
    assert count_records(p) == 5


def test_count_tfrecords_missing_returns_none(tmp_path):
    assert count_records(str(tmp_path / "nope.tfrecord")) is None


def test_count_tfrecords_truncated_returns_none(tmp_path):
    p = str(tmp_path / "trunc.tfrecord")
    _write_dummy_tfrecord(p, 3)
    with open(p, "r+b") as f:          # chop the last 4 bytes → DataLossError
        f.truncate(os.path.getsize(p) - 4)
    assert count_records(p) is None


# --------------------------------------------------------------------------
# is_complete
# --------------------------------------------------------------------------

def _make_subset(tmp_path, subset, n, kinds=("clean", "hr", "dirty")):
    for kind in kinds:
        _write_dummy_tfrecord(tfrecord_path(str(tmp_path), f"{kind}_{subset}"), n)
    sidecar = tfrecord_path(str(tmp_path), f"sources_{subset}").replace(
        ".tfrecord", ".csv")
    open(sidecar, "w").write("field_index,type\n0,galaxy\n")


def test_subset_complete_all_kinds_present(tmp_path):
    _make_subset(tmp_path, "train", 4)
    assert is_complete(
        str(tmp_path), "train", ("clean", "hr", "dirty", "sources"), 4) is True


def test_subset_incomplete_when_kind_short(tmp_path):
    _make_subset(tmp_path, "train", 4)
    _write_dummy_tfrecord(tfrecord_path(str(tmp_path), "hr_train"), 3)  # short
    assert is_complete(
        str(tmp_path), "train", ("clean", "hr", "dirty", "sources"), 4) is False


def test_subset_incomplete_when_count_mismatch(tmp_path):
    _make_subset(tmp_path, "train", 4)
    assert is_complete(            # asked for 8, only 4 on disk
        str(tmp_path), "train", ("clean", "hr", "dirty", "sources"), 8) is False


def test_a_split_without_fields_needs_no_source_catalog(tmp_path):
    assert is_complete(str(tmp_path), "train", ("sources",), 0)
    assert not is_complete(str(tmp_path), "train", ("sources",), 4)


def test_subset_incomplete_when_sidecar_missing(tmp_path):
    _make_subset(tmp_path, "train", 4)
    os.remove(tfrecord_path(str(tmp_path), "sources_train").replace(
        ".tfrecord", ".csv"))
    assert is_complete(
        str(tmp_path), "train", ("clean", "hr", "dirty", "sources"), 4) is False


# --------------------------------------------------------------------------
# remove_parts
# --------------------------------------------------------------------------

def test_cleanup_parts_removes_only_subset_parts(tmp_path):
    rdir = str(tmp_path)
    # Orphan parts from a dead train run, plus a final file and a validate part.
    for name in ("clean_train.part0000.tfrecord", "hr_train.part0003.tfrecord",
                 "dirty_train.part0001.tfrecord", "sources_train.part0000.csv"):
        open(os.path.join(rdir, name), "w").close()
    open(os.path.join(rdir, "clean_train.tfrecord"), "w").close()      # final
    open(os.path.join(rdir, "clean_validate.part0000.tfrecord"), "w").close()

    remove_parts(rdir, "train")

    left = sorted(os.listdir(rdir))
    assert "clean_train.tfrecord" in left                  # final kept
    assert "clean_validate.part0000.tfrecord" in left      # other subset kept
    assert not any(".part" in n and "train" in n for n in left)  # train parts gone


# --------------------------------------------------------------------------
# Integration: real records via the worker core
# --------------------------------------------------------------------------

def _build_complete_subset(rdir, subset, n):
    """Generate one shard covering [0, n) and merge it to final files —
    exactly the on-disk state of a completed subset (parts deleted: a
    successful merge removes them last, and lingering parts now mark the
    subset incomplete)."""
    sim, fwd = small_models(star_density_arcmin2=0.0)
    make_shard(sim, fwd, rdir, subset, 0, n, 0, seed=(1, 1, 0))
    for kind in ("clean", "hr", "dirty"):
        concatenate(
            [tfrecord_path(rdir, f"{kind}_{subset}.part0000")],
            tfrecord_path(rdir, f"{kind}_{subset}"))
    concat_source_csvs(
        [tfrecord_path(rdir, f"sources_{subset}.part0000").replace(
            ".tfrecord", ".csv")],
        tfrecord_path(rdir, f"sources_{subset}").replace(".tfrecord", ".csv"))
    remove_parts(rdir, subset)


def test_completed_subset_detected_and_truncation_busts_it(tmp_path):
    rdir = str(tmp_path)
    _build_complete_subset(rdir, "train", 4)
    kinds = ("clean", "hr", "dirty", "sources")
    assert is_complete(rdir, "train", kinds, 4) is True
    assert is_complete(rdir, "validate", kinds, 4) is False  # not built

    # A clean TFRecord truncated by a mid-merge kill must NOT read as complete.
    clean = tfrecord_path(rdir, "clean_train")
    with open(clean, "r+b") as f:
        f.truncate(os.path.getsize(clean) - 8)
    assert is_complete(rdir, "train", kinds, 4) is False


# --------------------------------------------------------------------------
# Integration: step_convolve resume + --force
# --------------------------------------------------------------------------

def _convolve(records_dir, *flags):
    rp.step_convolve(rp.parse_args([
        "--records-dir", records_dir, "--psf-dir", "/nonexistent_dir_for_test", "--allow-gaussian-psf",
        "--galaxy-density-arcmin2", "0", "--ntrain", "4", "--nvalid", "0", "--ntest", "0",
        "--blank-pixels", "off", "--psf-warp-prob", "0", *flags]))


def test_step_convolve_resumes_then_force_regenerates(tmp_path, monkeypatch):
    rdir = str(tmp_path)
    # Build a complete clean_train (4 records) — the input convolve reads.
    sim, fwd = small_models(star_density_arcmin2=0.0)
    make_shard(sim, fwd, rdir, "train", 0, 4, 0, seed=(1, 1, 0))
    concatenate([tfrecord_path(rdir, "clean_train.part0000")],
                         tfrecord_path(rdir, "clean_train"))
    # Drop ALL parts (a completed generation has none — lingering parts mark
    # the subset incomplete) so the first convolve produces hr/dirty finals.
    remove_parts(rdir, "train")

    opened = []
    real = serial.open_writer

    def spy(name, **kw):
        opened.append(name)
        return real(name, **kw)

    monkeypatch.setattr(serial, "open_writer", spy)

    # First run: hr_train + dirty_train get written.
    _convolve(rdir)
    assert "hr_train" in opened and "dirty_train" in opened

    # Second run: train is complete now → no writers opened (skipped).
    opened.clear()
    _convolve(rdir)
    assert opened == []

    # --force: writers reopen even though train is complete.
    opened.clear()
    _convolve(rdir, "--force")
    assert "hr_train" in opened and "dirty_train" in opened


# --------------------------------------------------------------------------
# Shard-level resume helpers: salvage intact records from a killed run
# --------------------------------------------------------------------------

def test_salvage_tfrecord_drops_truncated_tail(tmp_path):
    p = str(tmp_path / "clean_train.part0000.tfrecord")
    _write_dummy_tfrecord(p, 4)
    with open(p, "r+b") as f:                 # chop into the 4th record
        f.truncate(os.path.getsize(p) - 6)
    assert keep_intact_records(p) == 3       # bad tail dropped
    assert count_records(p) == 3        # file is valid again


def test_salvage_tfrecord_intact_keeps_all(tmp_path):
    p = str(tmp_path / "clean_train.part0000.tfrecord")
    _write_dummy_tfrecord(p, 5)
    assert keep_intact_records(p) == 5
    assert count_records(p) == 5


def test_salvage_tfrecord_missing_or_empty_returns_zero(tmp_path):
    assert keep_intact_records(str(tmp_path / "nope.tfrecord")) == 0
    empty = str(tmp_path / "empty.tfrecord")
    open(empty, "wb").close()
    assert keep_intact_records(empty) == 0


def test_truncate_tfrecord_keeps_first_k(tmp_path):
    p = str(tmp_path / "x.tfrecord")
    _write_dummy_tfrecord(p, 6)
    keep_first_records(p, 2)
    assert count_records(p) == 2


def test_filter_sources_part_keeps_valid_rows_in_set(tmp_path):
    p = str(tmp_path / "sources_train.part0000.csv")
    values = dict.fromkeys(SOURCE_COLS, "")
    values.update({
        "field_index": "0", "type": "galaxy", "render": "sersic",
        "x_pix": "1.0", "y_pix": "2.0", "flux_vis_e": "3.0", "z": "0.5",
    })
    full = ",".join(values[column] for column in SOURCE_COLS)
    rows = [
        ",".join(SOURCE_COLS),                 # header
        full,                                     # field 0 — keep
        full.replace("0,galaxy", "1,lens", 1),    # field 1 — drop (not in set)
        full.replace("0,galaxy", "2,galaxy", 1),  # field 2 — keep
        "2,galaxy,sersic,1.0",                    # truncated final row — drop
    ]
    open(p, "w", newline="").write("\r\n".join(rows) + "\r\n")
    keep_sources(p, {0, 2})
    out = open(p, newline="").read()
    kept = [ln for ln in out.splitlines() if ln and not ln.startswith("field_index")]
    assert len(kept) == 2                         # field-1 row + partial row gone
    assert all(ln.split(",")[0] in ("0", "2") for ln in kept)
    assert "1,lens" not in out                    # filtered out


def test_filter_sources_part_keeps_rows_with_quoted_commas(tmp_path):
    """The render trace of a galaxy is JSON, so its rows hold more commas than columns."""
    path = str(tmp_path / "sources_train.part0000.csv")
    trace = json.dumps({"band": "VIS", "steps": [1, 2, 3], "note": 'a "quoted" word, and more'})

    def row(field: int) -> dict[str, str]:
        return {**dict.fromkeys(SOURCE_COLS, ""), "field_index": str(field), "type": "galaxy",
                "tng_render_trace": trace, SOURCE_COLS[-1]: "1.25"}

    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, SOURCE_COLS)
        writer.writeheader()
        writer.writerows(row(field) for field in (0, 1, 2, 2))
    with open(path, newline="") as stream:
        whole = stream.read()
    lines = whole.splitlines(keepends=True)
    # A cut in the last value leaves every column there, one in the trace leaves an open quote.
    for lost in (len("5\r\n"), len(lines[-1]) // 2):
        with open(path, "w", newline="") as stream:
            stream.write(whole[:-lost])
        keep_sources(path, {0, 2})
        with open(path, newline="") as stream:
            assert stream.read() == lines[0] + lines[1] + lines[3]


def test_existing_part_sids_finds_clean_parts(tmp_path):
    rdir = str(tmp_path)
    for sid in (0, 3, 1):
        open(tfrecord_path(rdir, f"clean_train.part{sid:04d}"), "w").close()
    open(tfrecord_path(rdir, "clean_validate.part0000"), "w").close()  # other subset
    assert shard_numbers(rdir, "train") == [0, 1, 3]


# --------------------------------------------------------------------------
# Integration: salvage a half-written shard, then resume + merge to complete
# --------------------------------------------------------------------------

def _kill_part_tail(path, nbytes):
    """Simulate a SIGKILL mid-record by chopping bytes off a part file."""
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - nbytes)


def test_salvage_shard_aligns_views_and_filters_sources(tmp_path):
    rdir = str(tmp_path)
    sim, fwd = small_models(star_density_arcmin2=0.0)
    # One shard of 3 fields (indices 0,1,2). Simulate a kill that left dirty
    # one record short of clean/hr.
    make_shard(sim, fwd, rdir, "train", 0, 3, 0, seed=(1, 1, 0))
    _kill_part_tail(tfrecord_path(rdir, "dirty_train.part0000"), 6)

    assert keep_shard(rdir, "train", 0, limit=99) == [0, 1]                  # aligned down to dirty
    for kind in ("clean", "hr", "dirty"):
        assert count_records(
            tfrecord_path(rdir, f"{kind}_train.part0000")) == 2
    # Sources sidecar keeps only rows for the surviving fields {0, 1}.
    src = tfrecord_path(rdir, "sources_train.part0000").replace(
        ".tfrecord", ".csv")
    for r in read_sources(src):
        assert r in (0, 1)


def test_salvage_shard_cap_caps_kept_records(tmp_path):
    rdir = str(tmp_path)
    sim, fwd = small_models(star_density_arcmin2=0.0)
    make_shard(sim, fwd, rdir, "train", 0, 4, 0, seed=(1, 1, 0))
    assert keep_shard(rdir, "train", 0, limit=1) == [0]
    assert count_records(tfrecord_path(rdir, "clean_train.part0000")) == 1


def test_salvage_subset_then_resume_and_merge_to_complete(tmp_path):
    rdir = str(tmp_path)
    sim, fwd = small_models(star_density_arcmin2=0.0)
    n = 4
    # Killed-run state: shard 0 done over [0,2); shard 1 over [2,4) but its
    # dirty view lost its last record to a mid-write kill.
    make_shard(sim, fwd, rdir, "train", 0, 2, 0, seed=(1, 1, 0))
    make_shard(sim, fwd, rdir, "train", 2, 2, 1, seed=(1, 1, 1))
    _kill_part_tail(tfrecord_path(rdir, "dirty_train.part0001"), 6)

    kept = keep_split(rdir, "train", n)
    # 2 of shard 0 and 1 of shard 1; new shards are numbered after the kept ones.
    assert kept == KeptFields((0, 1, 2), next_shard=2)

    # The missing pair comes from a new shard, with an index after all kept ones.
    make_shard(sim, fwd, rdir, "train", kept.next_field, n - len(kept.indices), kept.next_shard,
               seed=(1, 1, kept.next_shard))
    merge_shards(rdir, "train")

    kinds = ("clean", "hr", "dirty", "sources")
    assert is_complete(rdir, "train", kinds, n) is True
    for kind in ("clean", "hr", "dirty"):
        assert count_records(tfrecord_path(rdir, f"{kind}_train")) == n
    # Stored indices are unique across the merge (no salvaged/new collision).
    merged_idx = field_indices(tfrecord_path(rdir, "clean_train"))
    assert len(merged_idx) == n and len(set(merged_idx)) == n
    # Parts are cleaned up once the merge succeeds.
    assert shard_numbers(rdir, "train") == []


def test_force_path_discards_salvageable_parts(tmp_path):
    """--force wipes prior parts rather than resuming them."""
    rdir = str(tmp_path)
    sim, fwd = small_models(star_density_arcmin2=0.0)
    make_shard(sim, fwd, rdir, "train", 0, 2, 0, seed=(1, 1, 0))
    assert shard_numbers(rdir, "train") == [0]
    remove_parts(rdir, "train")       # what the --force branch calls
    assert shard_numbers(rdir, "train") == []
