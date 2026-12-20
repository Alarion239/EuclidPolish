"""The arrays of an ``.npz`` file are exactly the arrays that were given."""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np

import euclid_polish
from euclid_polish.io.npz import write_npz


def test_only_the_given_arrays_are_written(monkeypatch):
    """Before numpy 2.2 ``np.savez`` stores ``allow_pickle=...`` as one more array."""
    passed = {}
    real = np.savez
    monkeypatch.setattr(np, "savez", lambda file, **names: (passed.update(names), real(file, **names)))
    buffer = io.BytesIO()
    write_npz(buffer, {"weights": np.arange(3.0)})
    assert set(passed) == {"weights"}
    buffer.seek(0)
    with np.load(buffer) as data:
        assert data.files == ["weights"]
        np.testing.assert_array_equal(data["weights"], np.arange(3.0))


def test_no_module_passes_allow_pickle_to_savez():
    package = Path(euclid_polish.__file__).parent
    call = re.compile(r"np\.savez(_compressed)?\([^)]*allow_pickle\s*=")
    assert [str(path.relative_to(package)) for path in package.rglob("*.py")
            if call.search(path.read_text(encoding="utf-8"))] == []
