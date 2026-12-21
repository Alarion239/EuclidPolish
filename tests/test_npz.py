"""The arrays of an ``.npz`` file are exactly the arrays that were given."""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pytest

import euclid_polish
from euclid_polish.io.npz import write_npz


@pytest.mark.parametrize("compressed", [False, True])
def test_only_the_given_arrays_are_written(monkeypatch, compressed):
    """Before numpy 2.2 ``np.savez`` stores ``allow_pickle=...`` as one more array."""
    passed = {}
    writer = "savez_compressed" if compressed else "savez"
    real = getattr(np, writer)
    monkeypatch.setattr(np, writer, lambda file, **names: (passed.update(names), real(file, **names)))
    buffer = io.BytesIO()
    write_npz(buffer, {"weights": np.arange(3.0)}, compressed=compressed)
    assert set(passed) == {"weights"}
    buffer.seek(0)
    with np.load(buffer) as data:
        assert data.files == ["weights"]
        np.testing.assert_array_equal(data["weights"], np.arange(3.0))


def test_no_module_passes_allow_pickle_to_savez():
    repo = Path(euclid_polish.__file__).parents[1]
    call = re.compile(r"np\.savez(_compressed)?\([^)]*allow_pickle\s*=")
    assert [str(path.relative_to(repo)) for package in ("euclid_polish", "euclid_polish_lab")
            for path in (repo / package).rglob("*.py")
            if "node_modules" not in path.parts and call.search(path.read_text(encoding="utf-8"))] == []
