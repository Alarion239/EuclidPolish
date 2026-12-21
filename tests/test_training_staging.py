"""Copying the records of a run to the local disk of its node."""

from __future__ import annotations

import os

import pytest

from euclid_polish_lab.training.staging import stage_records


@pytest.fixture(name="records")
def _records(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    folder = tmp_path / "records"
    folder.mkdir()
    for name in ("clean_train", "hr_validate"):
        (folder / f"{name}.tfrecord").write_text(name)
    return folder


def test_all_records_are_copied(records, tmp_path):
    local = stage_records(str(records), ["clean_train", "hr_validate"], on_log=lambda line: None)
    assert os.path.dirname(local) == str(tmp_path / "scratch")
    assert sorted(os.listdir(local)) == ["clean_train.tfrecord", "hr_validate.tfrecord"]


def test_a_missing_record_is_named_and_nothing_is_copied(records, tmp_path):
    """Training would otherwise fail in the copy, under a path that nobody gave."""
    with pytest.raises(FileNotFoundError, match=r"records/dirty_validate\.tfrecord"):
        stage_records(str(records), ["clean_train", "dirty_validate"])
    assert not os.listdir(tmp_path / "scratch")


def test_a_failed_copy_leaves_the_original_folder(records, tmp_path, monkeypatch):
    def full(source: str, target: str) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr("euclid_polish_lab.training.staging.shutil.copy2", full)
    lines: list[str] = []
    assert stage_records(str(records), ["clean_train"], on_log=lines.append) == str(records)
    assert "no space left" in lines[0] and not os.listdir(tmp_path / "scratch")
