"""Tiny random networks saved as training checkpoints, one per output contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from euclid_polish.training.models.wdsr import wdsr

KNEES = (0.1, 10.0, 100.0)
BLOCKS = 2
LEARNED = {"learned_output_knee": 10.0, "learned_knee_bounds": (0.01, 1.0e4)}

#: Contract name -> (arguments of ``wdsr``, contents of ``origin.json``).
CONTRACTS: dict[str, tuple[dict, dict | None]] = {
    "default knee": ({"nchan_in": 4, "nchan_out": 4}, {"asinh_knee": None}),
    "custom knee": ({"nchan_in": 4, "nchan_out": 4}, {"asinh_knee": 30.0}),
    "fixed output knee": ({"nchan_in": 12, "nchan_out": 4, "input_knees": 3},
                          {"asinh_knees": KNEES, "output_knee": 10.0}),
    "learned output knee": ({"nchan_in": 12, "nchan_out": 4, "input_knees": 3, **LEARNED},
                            {"asinh_knees": KNEES, "learned_output_knee": {"init_e": 10.0}}),
    "heads": ({"nchan_in": 12, "nchan_out": 12}, {"asinh_knees": KNEES}),
    "one band": ({"nchan_in": 1, "nchan_out": 1}, None),
    "four bands to VIS": ({"nchan_in": 4, "nchan_out": 1}, None),
}


#: Files of the checkpoints saved so far: building a network takes much longer than writing it again.
_SAVED: dict[str, dict[str, bytes]] = {}


def save_checkpoint(folder: Path, seed: int = 1, **network) -> None:
    """Save a random network of :func:`wdsr` as ``folder/ckpt-1``."""
    folder.mkdir(parents=True, exist_ok=True)
    key = repr((seed, sorted(network.items())))
    if key not in _SAVED:
        tf.keras.utils.set_random_seed(seed)
        net = wdsr(**{"scale": 2, "num_res_blocks": BLOCKS, "eager_weight_norm_init": True, **network})
        tf.train.Checkpoint(model=net).save(str(folder / "ckpt"))
        _SAVED[key] = {path.name: path.read_bytes() for path in folder.iterdir()
                       if path.name.startswith(("checkpoint", "ckpt"))}
    for name, data in _SAVED[key].items():
        (folder / name).write_bytes(data)


def save_member(folder: Path, contract: str, seed: int = 1) -> Path:
    """Save a checkpoint of ``contract`` with its ``origin.json``."""
    network, origin = CONTRACTS[contract]
    save_checkpoint(folder, seed, **network)
    if origin is not None:
        (folder / "origin.json").write_text(json.dumps(origin))
    return folder


def field(height: int, width: int, bands: int = 4, seed: int = 0) -> np.ndarray:
    """Noise with a few bright sources, electrons, shape (height, width, bands)."""
    rng = np.random.default_rng(seed)
    cube = rng.normal(0.0, 20.0, (height, width, bands)).astype(np.float32)
    for _ in range(5):
        cube[rng.integers(height), rng.integers(width)] += np.float32(10 ** rng.uniform(2, 5))
    return cube
