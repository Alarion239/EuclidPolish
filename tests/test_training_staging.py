"""Copying the records of a run to the local disk of its node."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from euclid_polish_lab.training.staging import SPARE_BYTES, exit_on_sigterm, stage_records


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

    monkeypatch.setattr("euclid_polish_lab.training.staging._copy", full)
    lines: list[str] = []
    assert stage_records(str(records), ["clean_train"], on_log=lines.append) == str(records)
    assert "no space left" in lines[0] and not os.listdir(tmp_path / "scratch")


def test_a_copy_that_would_fill_the_disk_is_not_started(records, tmp_path, monkeypatch):
    """Other jobs of the node share the disk, and TensorFlow writes small files of its own there."""
    monkeypatch.setattr("euclid_polish_lab.training.staging.shutil.disk_usage",
                        lambda path: SimpleNamespace(free=SPARE_BYTES))
    monkeypatch.setattr("euclid_polish_lab.training.staging._copy",
                        lambda source, target: pytest.fail("copied onto a nearly full disk"))
    lines: list[str] = []
    assert stage_records(str(records), ["clean_train"], on_log=lines.append) == str(records)
    assert "GB free" in lines[0] and not os.listdir(tmp_path / "scratch")


def test_a_copy_stops_when_another_run_fills_the_disk(records, tmp_path, monkeypatch):
    """Runs that start together all see an empty disk; eight copies of 27 GB once filled a node of 174 GB."""
    free = iter([100 * SPARE_BYTES])
    monkeypatch.setattr("euclid_polish_lab.training.staging.shutil.disk_usage",
                        lambda path: SimpleNamespace(free=next(free, SPARE_BYTES - 1)))
    lines: list[str] = []
    assert stage_records(str(records), ["clean_train"], on_log=lines.append) == str(records)
    assert "other runs" in lines[0] and not os.listdir(tmp_path / "scratch")


def test_an_interrupted_copy_is_removed(records, tmp_path, monkeypatch):
    def stopped(source: str, target: str) -> None:
        raise SystemExit(143)

    monkeypatch.setattr("euclid_polish_lab.training.staging._copy", stopped)
    with pytest.raises(SystemExit):
        stage_records(str(records), ["clean_train"])
    assert not os.listdir(tmp_path / "scratch")


_STOPPED_RUN = """
import shutil, sys, time
from euclid_polish_lab.training.staging import exit_on_sigterm, stage_records
with exit_on_sigterm():
    local = stage_records(sys.argv[1], ["clean_train"], on_log=lambda line: None)
    try:
        print("ready", flush=True)
        time.sleep(60)
    finally:
        shutil.rmtree(local)
"""


def test_a_run_stopped_by_the_scheduler_removes_its_copy(records, tmp_path):
    """SLURM sends SIGTERM, which ends Python without any clean-up unless something handles it."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")])}
    with subprocess.Popen([sys.executable, "-c", _STOPPED_RUN, str(records)], env=env,
                          stdout=subprocess.PIPE, text=True) as run:
        assert run.stdout is not None and run.stdout.readline() == "ready\n"
        assert os.listdir(tmp_path / "scratch")
        time.sleep(0.2)
        run.send_signal(signal.SIGTERM)
        assert run.wait(timeout=20) == 128 + signal.SIGTERM
    assert not os.listdir(tmp_path / "scratch")


def test_the_handler_is_put_back():
    before = signal.getsignal(signal.SIGTERM)
    with exit_on_sigterm():
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before
