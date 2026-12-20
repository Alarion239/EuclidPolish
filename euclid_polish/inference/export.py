"""The portable model folder: ``polish.json`` and ``weights.npz``.

``weights.npz`` holds the network weights only, by stable name. ``polish.json`` is the
:class:`~euclid_polish.inference.spec.ModelSpec` plus a ``weights`` entry with the file name and its SHA-256
checksum, which also serves as the identity of the model.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from euclid_polish.inference.spec import SPEC_FILENAME, ModelSpec, read_json_object
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.io.npz import write_npz

WEIGHTS_FILENAME = "weights.npz"
#: TensorFlow's index of a checkpoint folder.
_TF_INDEX = "checkpoint"


def is_portable(folder: str | Path) -> bool:
    """Return whether ``folder`` holds an exported model."""
    path = Path(folder) / SPEC_FILENAME
    return path.is_file() and "weights" in read_json_object(path)


def write_portable(folder: str | Path, spec: ModelSpec, weights: Mapping[str, np.ndarray]) -> Path:
    """Write a model into ``folder``, which is created if needed, and return the folder.

    Raises
    ------
    FileExistsError
        If ``folder`` holds a TensorFlow checkpoint: the exported weights would be loaded in its place.
    """
    folder = Path(folder)
    if (folder / _TF_INDEX).exists():
        raise FileExistsError(f"{folder} holds a training checkpoint; export to another folder")
    folder.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    write_npz(buffer, weights)
    data = buffer.getvalue()
    entry = {"file": WEIGHTS_FILENAME, "sha256": hashlib.sha256(data).hexdigest()}
    (folder / WEIGHTS_FILENAME).write_bytes(data)
    (folder / SPEC_FILENAME).write_text(json.dumps({**spec.to_dict(), "weights": entry}, indent=2) + "\n")
    return folder


def read_portable(folder: str | Path) -> tuple[ModelSpec, dict[str, np.ndarray]]:
    """Read a folder written by :func:`write_portable`.

    Raises
    ------
    FileNotFoundError
        If the weights file is missing.
    ValueError
        If the weights do not match the checksum in ``polish.json``.
    """
    folder = Path(folder)
    description = read_json_object(folder / SPEC_FILENAME)
    entry = description["weights"]
    path = folder / entry["file"]
    if not path.is_file():
        raise FileNotFoundError(f"{folder / SPEC_FILENAME} names the weights file {entry['file']!r}, "
                                "which is not in the folder")
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != entry["sha256"]:
        raise DamagedFileError(f"{path} is damaged or belongs to another model: SHA-256 {found}, "
                               f"{SPEC_FILENAME} expects {entry['sha256']}")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return ModelSpec.from_dict(description), {name: arrays[name] for name in arrays.files}
