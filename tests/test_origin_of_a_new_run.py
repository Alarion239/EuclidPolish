"""The ``origin.json`` that a new run writes, and that every version of the reader reads.

``tests/fixtures/new_run/origin.json`` is the file of a run with the settings of :data:`RECIPE`. The reader of
21 December 2026 and older ones (main 7000efbb, before runs recorded their schedule) read it as that recipe,
so a member trained today can be continued or forked by an older checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

from euclid_polish.training.recipe import TrainingRecipe
from tests.golden.added import without_added

FILE = Path(__file__).parent / "fixtures" / "new_run" / "origin.json"
#: The time and the checkout that ``write_origin`` fills in.
STAMP = {"created_at": "2026-12-21T00:00:00+00:00", "commit": "0000000"}
#: EuclidPOLISH with a schedule, validations, a plateau guard and an execution that are not the defaults.
RECIPE = TrainingRecipe.euclid_polish(real_equivariance_tiles="data/real/tiles.npy").replace(
    seed=7, evaluate_every=5000, milestones=(100_000, 900_000), lr_peak=1e-3, lr_final=1e-5,
    lr_warmup_steps=500, plateau_lr_enabled=True, plateau_lr_metric="psnr_stretched", plateau_lr_recovery=False,
    deterministic=True, steps_per_call=10, device_prefetch=False)


def test_a_new_run_writes_the_file():
    written = without_added(json.loads(json.dumps(RECIPE.to_origin()))) | STAMP
    stored = json.loads(FILE.read_text(encoding="utf-8"))
    assert written == stored
    assert list(written) == list(stored)


def test_the_file_reads_as_the_settings_of_its_run():
    # The file is older than these two settings and reads as what its run did.
    assert (TrainingRecipe.from_origin(json.loads(FILE.read_text(encoding="utf-8")))
            == RECIPE.replace(real_equivariance_every=1, real_equivariance_target="turned"))
