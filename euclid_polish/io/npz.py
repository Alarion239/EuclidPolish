"""Writing ``.npz`` files that every supported numpy reads back as they were."""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import BinaryIO

import numpy as np


def write_npz(file: str | os.PathLike[str] | BinaryIO, arrays: Mapping[str, np.ndarray]) -> None:
    """Write named arrays, and nothing else, to ``file``.

    ``np.savez`` got its ``allow_pickle`` option in numpy 2.2. Older versions take it for one more
    array and store it, so no caller may pass it.
    """
    np.savez(file, **arrays)  # pyright: ignore[reportArgumentType]  # an array can not be named allow_pickle
