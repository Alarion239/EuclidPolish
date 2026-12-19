"""The comparison behind the golden tests sees real changes and forgives rounding."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from tests.golden import store
from tests.golden.store import Golden, Reference


def _outcome(seed: int = 0, extra_draws: int = 0) -> Golden:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 10.0, (48, 64, 4)).astype(np.float32)
    noise[20:24, 25:29] = 0.0
    rng.random(extra_draws)
    return Golden({"lr": noise}, rng.bit_generator.state, table=(("star", 1.25), ("galaxy", 3e7)),
                  text="rows")


@pytest.fixture
def reference(tmp_path, monkeypatch) -> Reference:
    """A reference of :func:`_outcome`, written as by this environment."""
    entries, pixels = store._run({"case": _outcome})
    monkeypatch.setattr(store, "FOLDER", tmp_path)
    (tmp_path / "toy.json").write_text(json.dumps({"environment": store.environment(), "cases": entries}))
    np.savez(tmp_path / "toy.npz", **pixels)
    return Reference("toy")


def _with_lr(change: Callable[[np.ndarray], np.ndarray]) -> Golden:
    golden = _outcome()
    return replace(golden, arrays={"lr": change(golden.arrays["lr"].copy()).astype(np.float32)})


@pytest.mark.parametrize("exact", [True, False])
def test_the_same_outcome_agrees(reference, exact):
    assert reference.differences("case", _outcome(), exact=exact) == []


@pytest.mark.parametrize("exact", [True, False])
def test_an_extra_draw_is_seen_everywhere(reference, exact):
    (difference,) = reference.differences("case", _outcome(extra_draws=1), exact=exact)
    assert "generator state" in difference


def test_rounding_counts_only_where_the_reference_was_written(reference):
    rounded = _with_lr(lambda lr: lr * (1.0 + 3e-7))
    assert reference.is_exact_here
    assert "within the rounding tolerance" in reference.differences("case", rounded)[0]
    assert reference.differences("case", rounded, exact=False) == []


def test_one_flipped_mask_pixel_is_rounding_elsewhere(reference):
    def flip(lr: np.ndarray) -> np.ndarray:
        lr[20, 25, 0] = 500.0
        return lr

    assert reference.differences("case", _with_lr(flip), exact=False) == []


@pytest.mark.parametrize("change", [
    pytest.param(lambda lr: lr * 1.001, id="scale"),
    pytest.param(lambda lr: lr[::-1], id="flip"),
    pytest.param(lambda lr: np.roll(lr, 1, axis=1), id="shift"),
    pytest.param(lambda lr: lr[..., ::-1], id="band order"),
    pytest.param(lambda lr: lr[:-1], id="shape"),
])
def test_real_changes_are_seen_elsewhere(reference, change):
    assert reference.differences("case", _with_lr(change), exact=False)


def test_a_changed_source_row_is_named(reference):
    moved = replace(_outcome(), table=(("star", 1.2501), ("galaxy", 3e7)))
    (difference,) = reference.differences("case", moved, exact=False)
    assert "row 0, column 1" in difference
