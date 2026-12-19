"""The commit stored in provenance is EuclidPolish's own, never that of a project that contains it."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from euclid_polish.provenance.gitinfo import capture_git


def _git(root: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(root), *identity, *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def _write_package(folder: Path) -> Path:
    (folder / "euclid_polish").mkdir(parents=True)
    (folder / "euclid_polish" / "__init__.py").write_text("")
    return folder


@pytest.fixture
def host(tmp_path: Path) -> Path:
    """Somebody else's repository with one commit."""
    root = tmp_path / "host"
    root.mkdir()
    (root / "analysis.py").write_text("x = 1\n")
    _git(root, "init", "-q")
    _git(root, "add", "analysis.py")
    _git(root, "commit", "-q", "-m", "host")
    return root


def test_checkout_run_in_place_reports_its_commit(tmp_path):
    checkout = _write_package(tmp_path / "EuclidPolish")
    _git(checkout, "init", "-q")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "ours")

    info = capture_git(str(checkout))

    assert info is not None
    assert info["hash"] == _git(checkout, "rev-parse", "HEAD")
    assert info["hash"].startswith(info["short"])
    assert info["dirty"] is False
    (checkout / "euclid_polish" / "__init__.py").write_text("changed = True\n")
    changed = capture_git(str(checkout))
    assert changed is not None and changed["dirty"] is True


def test_package_installed_inside_another_repository_has_no_commit(host):
    site_packages = _write_package(host / ".venv" / "lib" / "site-packages")
    assert _git(site_packages, "rev-parse", "HEAD")     # git itself does find the host
    assert capture_git(str(site_packages)) is None


def test_copy_committed_into_another_repository_has_no_commit(host):
    vendored = _write_package(host / "third_party")
    _git(host, "add", "-A")
    _git(host, "commit", "-q", "-m", "vendor")
    assert capture_git(str(vendored)) is None


def test_repository_without_the_package_has_no_commit(host):
    assert capture_git(str(host)) is None
