"""A saved study of an ensemble and an SSH session whose remote is a local directory.

``tests/saved_ensemble_study/`` holds one complete study as the store wrote it: three members, their
mean and a gate over three test fields, with four attached fields (``study/`` is the study directory,
``fields/`` the holylabs copy of the fields). Its images are 16×16 HR pixels.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish_lab.io import disk

LABELS = ["01·psnr", "02·psnr", "03·psnr"]
SAVED = Path(__file__).parent / "saved_ensemble_study"
STUDY_ID = str(json.loads((SAVED / "study" / "study.json").read_text("utf-8"))["id"])
REPO = "/n/holylabs/lab/me/EuclidPolish"
REMOTE_FIELDS = f"{REPO}/study_fields/{STUDY_ID}"


def place_study(tmp_path: Path, monkeypatch) -> FakeRemote:
    """Copy the saved study into a fresh store under ``tmp_path``; returns the remote with its fields."""
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(disk, "free_bytes", lambda _path: 10 ** 15)
    shutil.copytree(SAVED / "study", tmp_path / "tracking" / "studies" / STUDY_ID)
    remote = FakeRemote(tmp_path / "remote")
    shutil.copytree(SAVED / "fields", remote.local(REMOTE_FIELDS))
    return remote


def field_record(fid: str) -> dict[str, Any]:
    """The manifest's record of one attached field."""
    manifest = json.loads((SAVED / "study" / "study.json").read_text("utf-8"))
    return next(f for f in manifest["fields"] if f["fid"] == fid)


def saved_product(fid: str, name: str) -> np.ndarray:
    """One image of an attached field, read from the holylabs copy."""
    with np.load(SAVED / "fields" / fid / f"{name}.npz") as handle:
        return handle["data"]


class FakeRemote:
    """An SSH double whose "remote" is a local directory: ``rsync_push`` /
    ``rsync_pull`` copy files, ``run`` understands ``mkdir -p``,
    ``sha256sum``, ``rm -rf``. ``corrupt`` names files whose remote copy gets
    flipped bytes (a failed transfer)."""

    def __init__(self, root: Path, *, connected: bool = True, corrupt=()) -> None:
        self.root = Path(root)
        self.connected = connected
        self.corrupt = set(corrupt)
        self.commands: list[str] = []
        self.pushed: list[str] = []
        self.staged_counts: list[int] = []
        self.pulled: list[str] = []
        #: When set, every pull waits for it (holds a fetch job running).
        self.pull_gate: threading.Event | None = None

    def is_connected(self) -> bool:
        return self.connected

    def local(self, remote_path: str) -> Path:
        return self.root / str(remote_path).lstrip("/")

    def run(self, cmd: str, timeout: int = 60):
        self.commands.append(cmd)
        argv = shlex.split(cmd)
        if argv[:2] == ["mkdir", "-p"]:
            self.local(argv[2]).mkdir(parents=True, exist_ok=True)
            return (0, "", "")
        if argv[0] == "sha256sum":
            path = self.local(argv[1])
            if not path.is_file():
                return (1, "", f"sha256sum: {argv[1]}: No such file")
            out = subprocess.run(["shasum", "-a", "256", str(path)], capture_output=True,
                                 text=True, check=True).stdout.split()[0]
            return (0, f"{out}  {argv[1]}\n", "")
        if argv[:2] == ["rm", "-rf"]:
            shutil.rmtree(self.local(argv[2]), ignore_errors=True)
            return (0, "", "")
        return (0, "", "")

    def rsync_push(self, local_path: str, remote_dir: str, extra_args=None, timeout=900):
        target = self.local(remote_dir)
        target.mkdir(parents=True, exist_ok=True)
        # How many files the local side held when this push ran (a field
        # upload must stage exactly one product at a time).
        self.staged_counts.append(sum(1 for p in Path(local_path).rglob("*") if p.is_file()))
        for path in Path(local_path).rglob("*"):
            if path.is_file():
                dest = target / path.relative_to(local_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                self.pushed.append(str(dest.relative_to(self.root)))
                if path.name in self.corrupt:
                    with open(dest, "r+b") as handle:
                        handle.seek(0)
                        handle.write(b"\x00\x01\x02\x03")
        return (0, "", "")

    def rsync_pull(self, remote_path: str, local_dir: str, extra_args=None, timeout=600):
        if self.pull_gate is not None:
            self.pull_gate.wait(10)
        source = self.local(remote_path.rstrip("/"))
        os.makedirs(local_dir, exist_ok=True)
        self.pulled.append(remote_path)
        if not source.exists():
            return (23, "", "rsync: No such file or directory")
        if source.is_file():
            shutil.copy2(source, Path(local_dir) / source.name)
            return (0, "", "")
        for path in source.rglob("*"):
            if path.is_file():
                dest = Path(local_dir) / path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        return (0, "", "")
