"""Golden cases of real training: the weights after a few optimizer steps of POLISH and of EuclidPOLISH.

Each case trains a small network on CPU, from TFRecords written to an empty folder, with the settings of
``TrainingRecipe.polish`` or ``TrainingRecipe.euclid_polish``. Both cases use 2 residual blocks, batch 2,
seed 11 and 10 steps, so that a case takes seconds. EuclidPOLISH also differs from its named recipe in what
replaces data/ and in its compiled step: the live forward model (``forward_onthefly``) draws from the two
fixture PSFs of tests/golden (``psf_subset=2``) and the fixture star prior, the real-sky equivariance penalty
reads synthetic noise tiles, the HR crop is 128 px, and XLA and bfloat16 are off. The reference keeps
the numbers of every printed validation line, the last step, every trainable variable (name, shape, and the
sum, the sum of squares and the sum of absolute values of its weights and of their change during the run) and
the next draw of every global generator. A changed default, loss term, penalty, schedule or data order changes
them.

Rewrite the reference with ``python -m tests.golden.make_train_weights_golden``, and only when a change of
the trained weights is intended.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import random
import re
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import numba
import numpy as np
import scipy
import tensorflow as tf
import tf_keras

from euclid_polish.config import Config
from euclid_polish.model import Model
from euclid_polish.training import forward_onthefly
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import setting_default
from euclid_polish.training.trainer import Trainer
from tests.golden.make_forward_golden import psf_sets, star_prior
from tests.golden.make_model_train_golden import write_fields
from tests.golden.old_defaults import OLD_DEFAULTS

REFERENCE = Path(__file__).with_name("train_weights.json")

#: Optimizer steps of a case. The named recipes validate every tenth of a run, here after every step.
STEPS = 10
#: What every case makes smaller than its named recipe.
SMALL = {"num_res_blocks": 2, "batch_size": 2, "seed": 11}
#: Side of the real-sky tiles, LR pixels: larger than the LR crops of the live case.
REAL_TILE_SIDE = 72
#: The numbers of a validation line, as printed; the console reads the same line.
_STATUS = re.compile(r"Step (?P<step>\d+)/(?P<of>\d+): loss = (?P<loss>\S+), "
                     r"PSNR\(str/raw\) = (?P<psnr_stretched>\S+)/(?P<psnr_raw>\S+) dB, "
                     r"\|g\| avg/max = (?P<gnorm_avg>\S+)/(?P<gnorm_max>\S+) \(")
#: The simulated observation, the scenes and the start of the knee of the recorded run: the defaults, and the
#: older ones of the PSF warp and the blackout. The recipe of EuclidPOLISH has others, but this case pins the
#: training of the network, not that recipe.
_AS_RECORDED = OLD_DEFAULTS | {name: setting_default(name) for name in (
    "output_knee", "blank_pixels", "noise_texture_jitter", "galaxy_blur_prob", "galaxy_flux_scale_prob",
    "smooth_light_prob")}
_PENALTIES = re.compile(r"(?P<penalty>isotropy|equivariance) penalty (?P<value>[^ ,]+)")


def polish(folder: Path) -> TrainingRecipe:
    """POLISH on stored LR and HR records."""
    return TrainingRecipe.polish(STEPS).replace(**SMALL)


def euclid_polish(folder: Path) -> TrainingRecipe:
    """EuclidPOLISH with the live forward model and both penalties, on crops as large as its isotropy windows.

    The PSF warp and the blackout keep the values of the recorded run, not today's defaults. XLA and bfloat16
    are off: XLA takes half a minute to compile each step on a CPU, and bfloat16 rounding
    would turn the last-bit differences between processors into differences of the weights.
    """
    tiles = folder / "real_tiles.npy"
    rng = np.random.default_rng(5)
    np.save(tiles, rng.normal(0, 5, (3, REAL_TILE_SIDE, REAL_TILE_SIDE, 4)).astype(np.float32))
    return TrainingRecipe.euclid_polish(STEPS, real_equivariance_tiles=str(tiles)).replace(
        **SMALL, **_AS_RECORDED, forward_onthefly=True, hr_crop_size=128, psf_subset=2, xla=False, bf16=False,
        checkpoint_metric="psnr")                       # the full loss would hold out one of the three tiles


CASES: dict[str, Callable[[Path], TrainingRecipe]] = {"polish": polish, "euclid_polish": euclid_polish}


class _KeptTrainer(Trainer):
    """The trainer of ``Model.train``, kept with the weights it starts from."""

    last: _KeptTrainer | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.initial = [variable.numpy().copy() for variable in self.model.trainable_variables]
        _KeptTrainer.last = self


@contextlib.contextmanager
def fixed_order() -> Iterator[None]:
    """Run every ``Dataset.map`` in order, keep the trainer, and give the live forward model the fixture PSFs.

    Parallel maps draw from the stateful generators in the order their threads arrive.
    """
    dataset_map = tf.data.Dataset.map

    def ordered_map(self: tf.data.Dataset, function: Callable[..., Any], num_parallel_calls: int | None = None,
                    **kwargs: Any) -> tf.data.Dataset:
        return dataset_map(self, function, **kwargs)

    with mock.patch.object(tf.data.Dataset, "map", ordered_map), \
            mock.patch.object(forward_onthefly, "load_all_band_rotpools", lambda **_: psf_sets()), \
            mock.patch("euclid_polish.model.Trainer", _KeptTrainer):
        yield


def train(case: str, folder: Path) -> tuple[list[str], _KeptTrainer, int | None]:
    """Train one case in the empty ``folder``.

    Returns
    -------
    lines : list of str
        What the run printed.
    trainer : _KeptTrainer
        The trainer, with the network after the last step.
    stopped_at : int or None
        What ``Model.train`` returned.
    """
    folder.mkdir(parents=True)
    lr, hr, _ = write_fields(folder)
    recipe = CASES[case](folder)
    printed = io.StringIO()
    # Layer names count up in a process; a new session numbers them as a new process does.
    tf_keras.backend.clear_session()
    with fixed_order(), contextlib.redirect_stdout(printed):
        model = Model(str(folder / "ckpt"), **recipe.model_kwargs())
        stopped_at = model.train(
            lr, hr, recipe=recipe,
            star_prior_payload=star_prior() if recipe.observation.forward_onthefly else None)
    trainer, _KeptTrainer.last = _KeptTrainer.last, None
    assert trainer is not None
    return printed.getvalue().splitlines(), trainer, stopped_at


def _sums(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, np.float64)
    return {f"{prefix}sum": float(values.sum()), f"{prefix}sum_of_squares": float((values ** 2).sum()),
            f"{prefix}sum_of_abs": float(np.abs(values).sum())}


def variables(trainer: _KeptTrainer) -> list[dict[str, Any]]:
    """Name, shape and sums of every trainable variable, and of its change since the trainer was built."""
    return [{"name": variable.name, "shape": list(variable.shape), **_sums("", variable.numpy()),
             **_sums("change_", variable.numpy() - start)}
            for variable, start in zip(trainer.model.trainable_variables, trainer.initial, strict=True)]


def validations(lines: list[str]) -> list[dict[str, str]]:
    """The numbers of every printed validation line, as printed."""
    found = []
    for line in lines:
        status = _STATUS.search(line)
        if status:
            penalties = {f"{m['penalty']}_penalty": m["value"] for m in _PENALTIES.finditer(line)}
            found.append({**status.groupdict(), **penalties})
    return found


def next_draws() -> dict[str, float]:
    """The next number of every global generator that training seeds."""
    return {"python": random.random(), "numpy": float(np.random.random()),
            "tensorflow": float(tf.random.uniform([]))}


def run(case: str, folder: Path) -> dict[str, Any]:
    """Train one case in a new subfolder of ``folder`` and describe the result."""
    lines, trainer, stopped_at = train(case, folder / case)
    return {"validations": validations(lines), "stopped_at": stopped_at,
            "final_step": int(trainer.checkpoint.step.numpy()), "variables": variables(trainer),
            "next_draws": next_draws()}


def environment() -> dict[str, Any]:
    """What decides the last bits of the result: the machine, its thread pools, the libraries and numba."""
    return {"system": platform.system(), "machine": platform.machine(),
            # Eigen splits its sums over TensorFlow's thread pools, as large as the CPU count unless set.
            "cpus": os.cpu_count(),
            "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads(),
            "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads(),
            "tf_num_intraop_threads": os.environ.get("TF_NUM_INTRAOP_THREADS"),
            "tf_num_interop_threads": os.environ.get("TF_NUM_INTEROP_THREADS"),
            "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
            # numba sets its config attributes at run time, which its stubs do not know.
            "numba_jit": not numba.config.DISABLE_JIT,  # pyright: ignore[reportAttributeAccessIssue]
            "tensorflow": tf.__version__,
            "tf_keras": tf_keras.__version__}


def main() -> None:
    """Rewrite the reference file."""
    # A run on records keeps its provenance record in the default store; keep it out of the checkout.
    with tempfile.TemporaryDirectory() as folder, \
            mock.patch.object(Config, "PROV_DIR", str(Path(folder) / "_prov")):
        cases = {case: run(case, Path(folder)) for case in CASES}
    REFERENCE.write_text(json.dumps({"environment": environment(), **cases}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(cases)} cases to {REFERENCE}")


if __name__ == "__main__":
    main()
