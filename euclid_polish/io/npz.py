"""Writing ``.npz`` files that every supported numpy reads back as they were."""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import BinaryIO

import numpy as np


def write_npz(file: str | os.PathLike[str] | BinaryIO, arrays: Mapping[str, np.ndarray], *,
              compressed: bool = False) -> None:
    """Write named arrays, and nothing else, to ``file``.

    ``np.savez`` and ``np.savez_compressed`` got their ``allow_pickle`` option in numpy 2.2.
    Older versions take it for one more array and store it, so no caller may pass it.
    """
    save = np.savez_compressed if compressed else np.savez
    save(file, **arrays)  # pyright: ignore[reportArgumentType]  # an array can not be named allow_pickle
