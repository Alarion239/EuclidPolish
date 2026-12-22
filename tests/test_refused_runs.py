"""``scripts/train_ensemble.py`` refuses a run that cannot work before it copies anything, with one line and
status 2, and leaves no member folder behind."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.forward.record_sets import description, observation, provenance
from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.store import ProvStore
from euclid_polish_lab.training import members
from scripts import train_ensemble
from tests.test_training_fits_its_records import STARS, _write_pool, made, records  # noqa: F401  (fixtures)

EQUIVARIANCE = ("--learn-output-knee", "--asinh-knees", "1,100", "--loss", "l2", "--real-equivariance", "0.3",
                "--hr-crop-size", "64")


@pytest.fixture
def pool(made, tmp_path, monkeypatch) -> str:  # noqa: F811
    return _write_pool(made[1], tmp_path / "pool", monkeypatch)


@pytest.fixture
def run(records, pool, tmp_path, monkeypatch):  # noqa: F811
    """A function that runs the script on the records and the pool; the training itself does nothing."""
    monkeypatch.setattr(train_ensemble, "stage_records", lambda folder, names, on_log: folder)
    monkeypatch.setattr(train_ensemble, "train_members", lambda *args, **options: [])

    def go(*argv: str) -> int:
        monkeypatch.setattr("sys.argv", [
            "train_ensemble.py", "--base-dir", str(tmp_path / "ens"), "--records-dir", str(records),
            "--psf-dir", pool, "--star-prior-json", json.dumps(STARS), "--steps", "10",
            "--forward-onthefly", "1", "--test-sources", "held_out", *argv])
        return train_ensemble.main()

    return go


def _folders(tmp_path: Path) -> list[str]:
    return sorted(os.listdir(tmp_path / "ens"))


def _refused(capsys) -> str:
    [line] = [line for line in capsys.readouterr().out.splitlines() if line.startswith("✗")]
    return line


@pytest.fixture
def tiles(tmp_path) -> Path:
    path = tmp_path / "tiles.npy"
    np.save(path, np.zeros((40, 40, 40, 4), np.float32))
    return path


def test_a_refused_run_leaves_no_folder_and_the_corrected_one_gets_its_name(run, tmp_path, capsys):
    names = ("--count", "2", "--member-names", "member_07,member_08")
    assert run(*names, "--lr-pixels", "center") == 2
    assert "lr_pixels: 'sum' in the records, 'center' in training" in capsys.readouterr().out
    assert _folders(tmp_path) == []
    assert run(*names) == 0
    assert _folders(tmp_path) == ["member_07", "member_08"]


def test_a_refused_fork_leaves_its_source_alone(run, tmp_path, monkeypatch):
    source = tmp_path / "ens" / "member_03"
    source.mkdir(parents=True)
    (source / "checkpoint").write_text("x")
    assert run("--mode", "fork", "--fork-from", "member_03", "--lr-pixels", "center") == 2
    assert _folders(tmp_path) == ["member_03"]


def test_a_folder_with_something_in_it_stays(tmp_path):
    spec = members.MemberTrainSpec(name="member_00", seed=1, target_steps=1)
    (tmp_path / "member_00").mkdir()
    (tmp_path / "member_00" / "notes").write_text("x")
    members.release_new_members([spec], tmp_path)
    assert (tmp_path / "member_00" / "notes").is_file()


def test_pools_with_other_wings_are_refused_and_the_message_names_the_flag(run, tmp_path, capsys):
    assert run("--count", "1", "--psf-wings", "halo_matched") == 2
    said = _refused(capsys)
    assert "have the wings 'as_measured', but the run asks for 'halo_matched'" in said and "--psf-dir" in said
    assert _folders(tmp_path) == []


def test_clipped_and_missing_pools_are_refused(run, tmp_path, monkeypatch, capsys):
    assert run("--count", "1", "--psf-negative-pixels", "keep") == 2
    said = _refused(capsys)
    assert "were clipped" in said and "--psf-dir" in said
    monkeypatch.delenv("EUCLID_POLISH_ALLOW_PSF_FALLBACK", raising=False)
    assert run("--count", "1", "--psf-dir", str(tmp_path / "nothing")) == 2
    said = _refused(capsys)
    assert f"no rotation pool for {len(EUCLID.bands)} band(s)" in said and "--psf-dir" in said


def test_missing_or_unfitting_real_cutouts_are_refused(run, tiles, tmp_path, capsys):
    real = ("--count", "1", *EQUIVARIANCE, "--real-equivariance-tiles")
    assert run(*real, str(tmp_path / "none.npy")) == 2
    assert "member_00: real-equivariance tiles not found" in _refused(capsys)
    assert run(*real, str(tiles)) == 0                      # without positions the run only says so
    capsys.readouterr()
    positions = tiles.with_suffix(".json")
    for content, reason in ((json.dumps({"tiles": [{"ra": 1.0, "dec": 2.0}]}), "describes 1 tiles, but .* holds 40"),
                            (json.dumps([1, 2]), "does not give the positions"),
                            (json.dumps({"tiles": [{"ra": 1.0}]}), "does not give the positions.*'dec'"),
                            ("{", "does not give the positions")):
        positions.write_text(content)
        assert run(*real, str(tiles)) == 2
        assert re.search(reason, _refused(capsys))
    positions.unlink()
    assert run(*real, str(tiles), "--hr-crop-size", "96") == 2
    assert "at most the tile side 40, got 48" in _refused(capsys)
    assert _folders(tmp_path) == ["member_00"]              # that of the one run that was accepted


# -- records without the store of the run that made them -- #

@pytest.fixture
def elsewhere(tmp_path, monkeypatch, run):
    """The records on a machine whose provenance store does not know them."""
    store = ProvStore(str(tmp_path / "other_store"))
    for module in (observation, description, provenance):
        monkeypatch.setattr(module, "default_store", lambda: store)


def test_copied_records_without_their_descriptions_ask_for_them(elsewhere, run, records, capsys):  # noqa: F811
    for path in records.glob("*.skytfrecordartifact.json"):
        path.unlink()
    assert run("--count", "1") == 2
    said = _refused(capsys)
    assert "copy the *.skytfrecordartifact.json files" in said and "noise model" not in said


def test_copied_records_with_their_descriptions_can_be_trained_on(elsewhere, run, capsys):
    """The description next to a file names its noise model, so the store is not needed."""
    assert run("--count", "1") == 0


# -- a run that was killed before its last save -- #

def test_continuing_a_finished_run_makes_the_end_that_is_missing(run, tmp_path, monkeypatch, capsys):
    (tmp_path / "ens" / "member_05").mkdir(parents=True)
    asked = []
    monkeypatch.setattr(members, "continued_from", lambda folder: 10)
    monkeypatch.setattr(members, "complete_the_end", lambda folder, steps: asked.append((folder, steps)) or True)
    assert run("--mode", "continue", "--members", "member_05", "--target-steps", "10") == 0
    assert asked == [(str(tmp_path / "ens" / "member_05"), 10)]
    said = capsys.readouterr().out
    assert "final/ did not hold the end of the run" in said and "nothing to train" in said
