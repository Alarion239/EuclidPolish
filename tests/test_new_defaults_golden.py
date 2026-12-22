"""The PSF warp and the blackout of a run that names neither are those of the reference."""

from __future__ import annotations

import json

from tests.golden.make_new_defaults_golden import REFERENCE, describe


def test_the_warp_and_the_blackout_of_a_run_that_names_neither():
    assert describe() == json.loads(REFERENCE.read_text(encoding="utf-8"))
