"""Write ``combiner.json``: seeded fits of the RBF member gates on small synthetic fields.

Run ``python -m tests.golden.make_combiner_golden`` from the repository only for an intended change of the fit.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.eval.combiner import fit_combiner, fit_combiner_minibatched

REFERENCE = Path(__file__).with_name("combiner.json")
LABELS = ["m0", "m1", "m2"]
FROZEN = "raw_incremental_frozen_minmeanmax_rbf"
STREAM = {"n_kernels": 24, "seed": 4, "batch_rows": 64, "normalizer_rows": 800, "candidate_rows": 300,
          "increment_size": 8}


def pixel_rows(n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """``(N, 3, 4)`` members and ``(N, 4)`` truth [e-]; the first member has an artifact on faint pixels."""
    rng = np.random.default_rng(7)
    truth = rng.exponential(200.0, (n, 4)).astype(np.float32)
    members = np.repeat(truth[:, None, :], 3, axis=1) + rng.normal(0.0, 8.0, (n, 3, 4)).astype(np.float32)
    members[(truth[:, 0] < 70.0) & (rng.random(n) < 0.45), 0, :] += 400.0
    return members, truth


def fields() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Five ``(3, 12, 14, 4)`` member stacks with their ``(12, 14, 4)`` truth [e-]."""
    rng = np.random.default_rng(17)
    out = {}
    for index in range(5):
        truth = rng.exponential(60.0, (12, 14, 4)).astype(np.float32)
        members = np.repeat(truth[None], 3, axis=0) + rng.normal(0.0, 15.0, (3, 12, 14, 4)).astype(np.float32)
        members[0] += 50.0
        members[1, :6] *= 1.4
        out[index] = (members, truth)
    return out


def fit_stream(stack: dict[int, tuple[np.ndarray, np.ndarray]], **options: Any):
    """The minibatched fit over ``stack`` with the small settings of :data:`STREAM`."""
    return fit_combiner_minibatched(lambda indices: ((i, *stack[i]) for i in indices), list(stack), LABELS,
                                    **{**STREAM, **options})


CASES: dict[str, Callable[[], Any]] = {
    "in_memory": lambda: fit_combiner(pixel_rows(), LABELS, n_kernels=40, seed=3),
    "stream_joint": lambda: fit_stream(fields()),
    "stream_joint_keeps_the_best_stage": lambda: fit_stream(fields(), learning_rate=0.3, epochs=2, n_kernels=40),
    "stream_supplied_psnr": lambda: fit_stream(
        fields(), member_validation_psnr=np.asarray([10.0, 30.0, 20.0]), initial_best_weight=0.6),
    "stream_one_field": lambda: fit_stream({0: fields()[0]}),
    "stream_frozen": lambda: fit_stream(fields(), model_kind=FROZEN),
    "stream_frozen_rolls_back_a_block": lambda: fit_stream(
        fields(), model_kind=FROZEN, learning_rate=0.6, epochs=2, n_kernels=40),
}


def summary(combiner: Any) -> dict[str, Any]:
    """What a fit decided (``steps``) and the numbers it ended with (``values``)."""
    members, _ = pixel_rows(12)
    meta = combiner.fit_meta
    return {
        "steps": {
            "kind": combiner.kind, "n_kernels": combiner.n_kernels,
            "increment_ids": np.asarray(combiner.increment_ids).tolist(),
            "abort_reason": meta["center_abort_reason"],
            "n_centers": [row["n_centers"] for row in meta["center_history"]],
            "selected": [row["selected_by_validation"] for row in meta["center_history"]],
            "fields": [meta.get("training_field_indices"), meta.get("validation_field_indices")],
            "meta_keys": sorted(meta), "history_keys": sorted(meta["center_history"][0]),
        },
        "values": {
            "val_l1": combiner.val_l1,
            "initial_val_l1": meta["initial_val_l1"],
            "history_val_l1": [row["val_l1"] for row in meta["center_history"]],
            "weights": combiner.weights_from_electrons(members).tolist(),
            "prediction_e": combiner.predict_pixels(members).tolist(),
        },
    }


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps({name: summary(fit()) for name, fit in CASES.items()}, indent=1) + "\n")
