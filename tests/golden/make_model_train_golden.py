"""Golden cases of ``Model.train``: its printed lines, its ``Trainer`` and its data.

A stand-in trainer records what ``Model.train`` hands over, so no case trains. The console reads the
printed lines, and resumed runs rely on the order in which the seed is used.

Rewrite the reference with ``python -m tests.golden.make_model_train_golden``, and only when a change is
intended.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.tfio import tfrecord_path, write_images
from euclid_polish.model import Model
from euclid_polish.training import forward_onthefly
from euclid_polish.training.full_loss import FullLoss
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.plateau import PlateauGuard
from tests.golden.make_forward_golden import psf_sets, scene, star_prior
from tests.golden.old_defaults import OLD_DEFAULTS

REFERENCE = Path(__file__).with_name("model_train.json")

KNEES = (0.1, 1.0, 10.0, 100.0)
LEARNED = {"asinh_knees": KNEES, "output_knee": 0.1, "learn_output_knee": True}
LIVE = {"forward_onthefly": True, "hr_crop_size": 64, "crops_per_field": 2, **OLD_DEFAULTS}
#: Channel counts of the arrays the recorded losses and stretches are probed with.
BANDS = 4
_DIGITS = 5


class RecordingTrainer:
    """Stands in for ``Trainer`` and keeps its arguments."""

    last: dict[str, Any] = {}

    def __init__(self, model: Any, **kwargs: Any) -> None:
        RecordingTrainer.last = {"model": model, "init": _one_by_one(**kwargs)}

    def train(self, train_dataset: Any, valid_dataset: Any, **kwargs: Any) -> None:
        self.last.update(train_dataset=train_dataset, valid_dataset=valid_dataset, train=kwargs)


def _one_by_one(*, penalties: Penalties, plateau: PlateauGuard | None, min_learning_rate: float,
                **kwargs: Any) -> dict[str, Any]:
    """The arguments of the trainer as the reference has them: every part of the penalties by itself."""
    parts = {name: getattr(penalties, name) for name in
             ("isotropy", "isotropy_weight", "equivariance", "equivariance_weight", "equivariance_ramp")}
    return {**kwargs, **parts, "plateau_lr_enabled": plateau is not None, "plateau_lr_min_lr": min_learning_rate}


def write_fields(folder: Path) -> tuple[str, str, str]:
    """Write three training and two validation fields; return ``(lr, hr, real tiles)`` paths."""
    rng = np.random.default_rng(0)
    for split, count in (("train", 3), ("validate", 2)):
        clean = [scene(130, bright_core=False) * np.float32(1 + i) for i in range(count)]
        lr = [field.reshape(65, 2, 65, 2, BANDS).sum(axis=(1, 3)) + rng.normal(0, 5, (65, 65, BANDS))
              for field in clean]
        names = Config.LR_INPUT_BAND_NAMES
        write_images([Image(field.astype(np.float32), 0.10, names, False) for field in lr],
                     f"dirty_{split}", records_dir=str(folder))
        for kind, factor in (("clean", 1.0), ("hr", 1.01)):
            write_images([Image(field * np.float32(factor), 0.05, names, True) for field in clean],
                         f"{kind}_{split}", records_dir=str(folder))
    tiles = folder / "tiles.npy"
    np.save(tiles, rng.normal(0, 5, (2, 40, 40, BANDS)).astype(np.float32))
    return tfrecord_path(str(folder), "dirty_train"), tfrecord_path(str(folder), "clean_train"), str(tiles)


def _digits(values: Any) -> list[float]:
    return [float(f"{float(value):.{_DIGITS}g}") for value in np.ravel(values)]


def _summary(array: Any) -> dict[str, Any]:
    array = np.asarray(array, np.float64)
    return {"shape": list(array.shape), "abs_mean": _digits(np.abs(array).mean(axis=(0, 1, 2))),
            "first": _digits(array[0, 0, 0])}


def _probe(channels: int) -> tuple[tf.Tensor, tf.Tensor]:
    rng = np.random.default_rng(1)
    target = rng.uniform(0.0, 5.0, (2, 8, 8, channels)).astype(np.float32)
    return tf.constant(target + rng.normal(0, 0.1, target.shape).astype(np.float32)), tf.constant(target)


def _describe(name: str, value: Any, network: Any) -> Any:
    """A plain JSON form of one ``Trainer`` argument."""
    if name == "loss":
        n_out = int(network.output_shape[-1])
        n_in = int(network.input_shape[-1])
        sr, hr = _probe(n_out)
        # A network that returns one image is scored against the target at every knee.
        target = hr if n_out == n_in else tf.concat([hr] * (n_in // n_out), axis=-1)
        return _digits(value(sr, target))
    if name == "batch_stretch" and value is not None:
        return [_summary(part) for part in value(*_probe(BANDS))]
    if name == "learning_rate":
        return _digits([value(tf.constant(step, tf.int64)) for step in (0, 1, 10, 50, 100)])
    if hasattr(value, "describe"):
        facts = {key: getattr(value, key) for key in ("knee_e", "decay", "tolerance", "rebin", "source")
                 if hasattr(value, key)}
        return {"class": type(value).__name__, "describe": value.describe(), **facts}
    if isinstance(value, FullLoss):
        return type(value).__name__
    return asdict(value) if is_dataclass(value) and not isinstance(value, type) else value


def record(folder: Path, model: dict[str, Any], train: dict[str, Any]) -> dict[str, Any]:
    """Run ``Model(**model).train(**train)`` up to the trainer and describe everything it hands over."""
    folder.mkdir(parents=True)
    lr, hr, tiles = write_fields(folder)
    if train.get("real_equivariance"):
        train = {**train, "real_equivariance_tiles": tiles}
    if train.get("forward_onthefly"):
        train = {**train, "star_prior_payload": star_prior()}
    dataset_map = tf.data.Dataset.map

    def ordered_map(self, function, num_parallel_calls=None, **kwargs):     # parallel draws have no fixed order
        return dataset_map(self, function, **kwargs)

    printed = io.StringIO()
    with mock.patch("euclid_polish.model.Trainer", RecordingTrainer), \
            mock.patch.object(tf.data.Dataset, "map", ordered_map), \
            mock.patch.object(forward_onthefly, "load_all_band_rotpools", lambda **_: psf_sets()):
        network = Model(str(folder / "ckpt"), num_res_blocks=1, seed=7, **model)
        with contextlib.redirect_stdout(printed):
            network.train(lr, hr, **{"steps": 100, "batch_size": 2, **train})
        seen = dict(RecordingTrainer.last)
        # Depends on how many times the global seed was used so far.
        next_draw = _digits(tf.random.uniform([]))
        batch = next(iter(seen["train_dataset"]))
        valid = list(seen["valid_dataset"])
    net = seen["model"]
    outcome = {
        "printed": printed.getvalue().splitlines(),
        "network": {"input": int(net.input_shape[-1]), "output": int(net.output_shape[-1]),
                    "weights": _digits(sum(np.abs(w).sum() for w in net.get_weights())),
                    "policies": sorted({str(getattr(layer, "layer", layer).dtype_policy.name)
                                        for layer in net.layers})},
        "trainer": {name: _describe(name, value, net) for name, value in seen["init"].items()},
        "train_call": seen["train"],
        "next_draw": next_draw,
        "train_batch": [_summary(part) for part in batch],
        "valid": [_summary(part) for pair in valid for part in pair],
    }
    text = json.dumps(outcome, default=list).replace(str(folder), "<folder>")
    return json.loads(text)


CASES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "records": ({}, {}),
    "records_l2_one_knee": (
        {"asinh_knee": 10.0, "icnr": True},
        {"loss_norm": "l2", "plateau_lr_enabled": True, "mixed_precision": True, "target_fwhm_arcsec": 0.0,
         "evaluate_every": 50, "resume_track": "psnr", "steps_per_call": 1, "device_prefetch": False}),
    "records_euclid_polish": (
        LEARNED, {"knee_loss": "balanced", "loss_norm": "l2", "loss_floor": 1.0, "plateau_lr_enabled": True,
                  "lr_peak": 5e-4, "lr_warmup_steps": 10}),
    "live": ({}, {**LIVE, "psf_subset": 2, "nisp_artefacts": "off"}),
    "live_euclid_polish": (
        LEARNED,
        {**LIVE, "knee_loss": "balanced", "loss_norm": "l2", "loss_floor": 0.25, "noise_texture_jitter": True,
         "galaxy_blur_prob": 0.5, "galaxy_blur_fwhm_max": 0.3, "galaxy_flux_scale_prob": 0.3,
         "smooth_light_prob": 0.2, "nisp_artefacts": "real", "bright_stars": "on", "isotropy_penalty": 0.1,
         "isotropy_scales": ((32, 3, 12), (64, 2, 3, 0.003)), "real_equivariance": 0.3,
         "real_equivariance_batch": 1, "mixed_precision": True, "jit_compile": True, "milestones": (50,),
         "evaluate_every": 25, "checkpoint_metric": "psnr"}),
    "live_euclid_polish_without_floor": (
        LEARNED,
        {**LIVE, "knee_loss": "balanced", "loss_norm": "l2", "isotropy_penalty": 0.2, "isotropy_knee": 0.5,
         "isotropy_tolerance": 0.0, "isotropy_scales": ((64, 3, 21),), "nisp_artefacts": "mask",
         "blank_pixels": None, "real_equivariance": 1.0, "real_equivariance_ramp": (0.0, 0.5),
         "real_equivariance_mask": (0, 0), "jit_compile": True, "checkpoint_metric": "psnr"}),
}


def run(case: str, folder: Path) -> dict[str, Any]:
    """Run one case in an empty folder."""
    return record(folder / case, *CASES[case])


def main(runner: Callable[[str, Path], dict[str, Any]] = run) -> None:
    """Rewrite the reference file."""
    with tempfile.TemporaryDirectory() as folder:
        cases = {case: runner(case, Path(folder)) for case in CASES}
    REFERENCE.write_text(json.dumps(cases, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} cases to {REFERENCE}")


if __name__ == "__main__":
    main()
