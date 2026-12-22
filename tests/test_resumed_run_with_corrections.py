"""A EuclidPOLISH run with every correction, the full loss and real tiles, killed and gone on from ``last/``."""

from __future__ import annotations

import json
import os
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.forward.record_sets import serial
from euclid_polish.model import Model
from euclid_polish.psf.psf_library import PSF_FALLBACK_ENV
from euclid_polish.training import run_setup
from euclid_polish.training.checkpoints import last_state_step
from euclid_polish.training.origin import read_origin
from euclid_polish.training.settings import FACTS
from euclid_polish_lab.ensemble import train_members
from scripts import train_ensemble
from tests.test_all_corrections_together import (  # noqa: F401  (fixtures)
    SHARED_SWITCHES,
    _stellar_prior_payload,
    flags,
    psf_dir,
    record_run,
    store,
)

pytestmark = pytest.mark.tensorflow

STEPS, EVERY, KILLED_AT = 6, 2, 5
#: The corrections that a training turns on, the one of the loss included.
CORRECTIONS = {**SHARED_SWITCHES, "scored_knees": "one_below_floor"}
#: EuclidPOLISH, small enough for a CPU, with both penalties. It selects by the full loss, as every new run.
NETWORK = {
    "num_res_blocks": "1", "asinh_knees": "0.01,1,100", "output_knee": "10", "loss": "l2", "loss_floor": "1",
    "isotropy_penalty": "0.5", "isotropy_scales": "32:2:4:1,32:4:16:1", "real_equivariance": "0.3",
    "real_equivariance_batch": "1", "real_equivariance_ramp": "0.2,0.4", "real_equivariance_mask": "2,2",
}
#: What describes the job and not the member, so a job that goes on names it again.
JOB = {"forward_onthefly": "1", "psf_subset": "4", "crops_per_field": "2", "hr_crop_size": "64", "batch_size": "2"}


SETTINGS = tuple(item.name for item in fields(run_setup.TrainSettings) if item.name in FACTS)


class Killed(BaseException):
    """Stands for the end of the job's time."""


@pytest.fixture
def setup(tmp_path, monkeypatch, psf_dir, store):  # noqa: F811
    """Records with every correction, real tiles, and a function that runs ``scripts/train_ensemble.py``."""
    monkeypatch.setenv(PSF_FALLBACK_ENV, "1")               # the clusters themselves, without rotation pools
    monkeypatch.setattr(train_ensemble, "stage_records", lambda folder, names, on_log: folder)
    base = tmp_path / "ensemble"
    tiles = tmp_path / "tiles.npy"
    np.save(tiles, np.random.default_rng(3).normal(0, 5, (40, 40, 40, 4)).astype(np.float32))
    seen: list[run_setup.TrainSettings] = []
    build = Model._build_trainer

    def build_trainer(self, settings, *args):
        seen.append(settings)
        return build(self, settings, *args)

    monkeypatch.setattr(Model, "_build_trainer", build_trainer)
    write = run_setup.write_run_files

    def write_twice(folder, *args, origin=None, **options):
        """Also write what ``Model.train`` records of the same run when its caller names no origin."""
        write(folder, *args, origin=origin, **options)
        if origin is not None:
            write(str(tmp_path / "library"), *args, origin=None, **options)

    monkeypatch.setattr(run_setup, "write_run_files", write_twice)

    def records(name: str, **changes: str) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        run = record_run(folder, psf_dir, **changes)
        serial.generate_scenes(run, run.models.scene_simulator(run.models.psf_sets(), None))
        serial.observe_scenes(run)
        return folder

    def job(records_dir: Path, *argv: str, kill_at: int | None = None) -> int:
        on_step = train_ensemble._Progress.on_step

        def step(self, step: int, total: int) -> None:
            on_step(self, step, total)
            if step == kill_at:
                raise Killed

        monkeypatch.setattr("sys.argv", [
            "train_ensemble.py", "--base-dir", str(base), "--records-dir", str(records_dir), "--psf-dir", psf_dir,
            "--star-prior-json", json.dumps(_stellar_prior_payload()), "--base-seed", "3", *flags(JOB), *argv])
        with monkeypatch.context() as patched:
            patched.setattr(train_ensemble._Progress, "on_step", step)
            patched.setattr(train_ensemble, "train_members",
                            lambda *args, **options: train_members(*args, **options, step_callback_every=1))
            return train_ensemble.main()

    return SimpleNamespace(records=records, job=job, seen=seen, base=base, tiles=tiles, library=tmp_path / "library")


def _used(settings: run_setup.TrainSettings) -> dict:
    """The settings with the value that an unset one stands for, which is what a file records."""
    return {name: settings.effective(name) for name in SETTINGS} | {
        name: getattr(settings, name) for name in ("resume_track", "star_prior_payload")}


def test_a_killed_run_goes_on_with_its_settings_and_compares_its_records(setup, capsys):
    corrected = setup.records("corrected")
    with pytest.raises(Killed):
        setup.job(corrected, "--count", "1", "--steps", str(STEPS), "--evaluate-every", str(EVERY),
                  "--learn-output-knee", "--real-equivariance-tiles", str(setup.tiles),
                  *flags({**NETWORK, **CORRECTIONS}), kill_at=KILLED_AT)
    [name] = os.listdir(setup.base)
    member = setup.base / name
    origin = read_origin(member)
    assert last_state_step(str(member)) == 4
    # Everything that the parts of this run record, in one file.
    assert {key: origin[key] for key in CORRECTIONS} == CORRECTIONS
    assert origin["one_shot"] is True and origin["checkpoint_metric"] == "full_loss"
    assert len(origin["psf_kernels"]) == 4
    assert (origin["real_equivariance_n_tiles"], origin["real_equivariance_n_held_out"],
            origin["real_equivariance_n_training"], origin["real_equivariance_overlap_checked"]) == (40, 2, 38, False)

    library = read_origin(setup.library)
    assert list(library) == list(origin)                      # the same keys in the same order
    assert {**library, "created_at": None} == {**origin, "created_at": None}

    # The job that goes on does not name the corrections, as the form of the console does not.
    go_on = ("--mode", "continue", "--members", name, "--target-steps", str(STEPS))
    uncorrected = setup.records("uncorrected", lr_pixels="sum")
    capsys.readouterr()
    assert setup.job(uncorrected, *go_on) == 2
    refused = capsys.readouterr().out
    assert "lr_pixels: 'sum' in the records, 'center' in training" in refused
    assert last_state_step(str(member)) == 4 and len(setup.seen) == 1

    assert setup.job(corrected, *go_on) == 0
    said = capsys.readouterr().out
    assert "no longer one-shot" not in said and "changing recorded" not in said
    first, second = setup.seen
    assert _used(first) == _used(second)
    assert all(_used(second)[name] == value for name, value in CORRECTIONS.items())
    assert read_origin(member) == origin
    assert last_state_step(str(member)) == STEPS
    steps = [int(line.split(",")[0]) for line in (member / "training_log.csv").read_text().splitlines()[1:]]
    assert steps[-1] == STEPS and steps.count(4) <= 2         # not from step 0 again
