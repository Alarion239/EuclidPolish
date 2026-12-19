"""Storage and comparison of golden outputs.

A golden case is a function without arguments that returns a :class:`Golden`. A
reference file pair holds every case of one suite:

``<suite>.json``
    The environment that wrote it and, per case, the shape, the SHA-256 and a
    few statistics of every array, the SHA-256 of the generator state after the
    call and the source table.
``<suite>.npz``
    A small cut-out and a coarse map of block means of every array.

In the environment that wrote the reference, the array hashes must match
exactly. Elsewhere, rounding differs between processors and library versions, so
the cut-outs, the maps and the statistics are compared within a tolerance. The
generator state must match everywhere: it depends only on the order and the number
of the draws.

numba compiles ``float32 * float64`` to float64, while the same loop run by
Python (``NUMBA_DISABLE_JIT=1``, as in CI) stays in float32. The two modes
therefore differ in the last bits, and the reference holds the hashes of both.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numba
import numpy as np

FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = FOLDER.parents[1]

#: Side in pixels of a stored cut-out, and the blocks per side of a coarse map.
CUT_SIDE = 12
MAP_BLOCKS = 8
#: Agreement asked of another platform. float32 rounding in the convolution and
#: the PSF warp reaches a few 1e-6 of a value, or a few 1e-4 electrons beside a
#: bright source.
RTOL = 2e-5
ATOL_E = 2e-3
#: Share of the compared values allowed outside the tolerance. A mask cut by a
#: threshold can gain or lose a whole pixel to a rounding error, while a changed
#: draw moves nearly every pixel of the noise.
OUTLIER_SHARE = 0.01
#: Significant digits of the stored statistics and tables; enough for :data:`RTOL`.
STORED_DIGITS = 7


@dataclass(frozen=True)
class Golden:
    """Outcome of one case.

    Parameters
    ----------
    arrays : mapping of str to ndarray, shape (..., H, W, C), electrons
        Named output images.
    rng_state : dict
        ``bit_generator.state`` of the caller's generator after the call.
    table : tuple of str and float tuples
        Source rows, compared cell by cell.
    text : str
        Full text output, compared by hash in the environment that wrote it.
    """

    arrays: Mapping[str, np.ndarray]
    rng_state: dict[str, Any]
    table: tuple[tuple[str | float, ...], ...] = field(default=())
    text: str = ""


Cases = Mapping[str, Callable[[], Golden]]


def environment() -> dict[str, str]:
    """Platform and library versions that decide the last bits of the output."""
    return {
        "platform": f"{platform.system()}-{platform.machine()}",
        **{name: version(name) for name in ("numpy", "scipy", "numba")},
    }


def jit_mode() -> str:
    """``"jit"``, or ``"nojit"`` when ``NUMBA_DISABLE_JIT`` is set."""
    return "nojit" if numba.config.DISABLE_JIT else "jit"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def state_hash(rng_state: dict[str, Any]) -> str:
    """SHA-256 of a generator state."""
    return _sha(json.dumps(rng_state, sort_keys=True).encode("ascii"))


def array_hash(array: np.ndarray) -> str:
    """SHA-256 of the type, the shape and the bytes of ``array``."""
    array = np.ascontiguousarray(array)
    return _sha(f"{array.dtype.str}{array.shape}".encode("ascii") + array.tobytes())


def _cut(array: np.ndarray) -> np.ndarray:
    y, x = (3 * side // 8 for side in array.shape[-3:-1])
    return array[..., y:y + CUT_SIDE, x:x + CUT_SIDE, :]


def _block_means(array: np.ndarray) -> np.ndarray:
    rows, columns = (np.arange(MAP_BLOCKS + 1) * side // MAP_BLOCKS
                     for side in array.shape[-3:-1])
    out = np.empty((*array.shape[:-3], MAP_BLOCKS, MAP_BLOCKS, array.shape[-1]), np.float32)
    for i in range(MAP_BLOCKS):
        for j in range(MAP_BLOCKS):
            block = array[..., rows[i]:rows[i + 1], columns[j]:columns[j + 1], :]
            out[..., i, j, :] = block.mean(axis=(-3, -2), dtype=np.float64)
    return out


def _statistics(array: np.ndarray) -> dict[str, list[float]]:
    """Per-band numbers that a single flipped pixel barely moves."""
    def digits(values: np.ndarray) -> list[float]:
        return [float(f"{value:.{STORED_DIGITS}g}") for value in values]

    flat = array.reshape(-1, array.shape[-1]).astype(np.float64)
    low, middle, high = np.percentile(flat, (5.0, 50.0, 95.0), axis=0)
    return {"p05": digits(low), "median": digits(middle), "p95": digits(high),
            "blank_share": digits(np.mean(flat == 0.0, axis=0))}


def _rounded(table: tuple[tuple[str | float, ...], ...]) -> list[list[str | float]]:
    return [[cell if isinstance(cell, str) else float(f"{cell:.{STORED_DIGITS}g}")
             for cell in row] for row in table]


def _hashes(golden: Golden) -> dict[str, str]:
    out = {name: array_hash(array) for name, array in golden.arrays.items()}
    if golden.text:
        out["text"] = _sha(golden.text.encode("utf-8"))
    return out


def _outside(actual: np.ndarray, expected: np.ndarray) -> float:
    """Share of the values outside the tolerance (1 when the shapes differ)."""
    if actual.shape != expected.shape:
        return 1.0
    return float(np.mean(~np.isclose(actual, expected, rtol=RTOL, atol=ATOL_E, equal_nan=True)))


def _table_differences(actual: list, expected: list) -> list[str]:
    if [len(row) for row in actual] != [len(row) for row in expected]:
        return [f"source table has {len(actual)} rows, the reference has {len(expected)}"]
    out = []
    for i, (row, reference) in enumerate(zip(actual, expected, strict=True)):
        for j, (cell, wanted) in enumerate(zip(row, reference, strict=True)):
            same = (cell == wanted if isinstance(cell, str) or isinstance(wanted, str)
                    else math.isclose(cell, wanted, rel_tol=RTOL, abs_tol=1e-9))
            if not same:
                out.append(f"source table row {i}, column {j}: {cell!r} instead of {wanted!r}")
    return out


class Reference:
    """The stored reference of one suite.

    Parameters
    ----------
    suite : str
        File stem in this folder.
    """

    def __init__(self, suite: str) -> None:
        self.suite = suite
        self._json = json.loads((FOLDER / f"{suite}.json").read_text())
        with np.load(FOLDER / f"{suite}.npz") as stored:
            self._pixels = {name: stored[name] for name in stored.files}

    @property
    def case_names(self) -> set[str]:
        return set(self._json["cases"])

    @property
    def is_exact_here(self) -> bool:
        """Whether this environment wrote the reference, so hashes must match."""
        return self._json["environment"] == environment()

    def differences(self, case: str, golden: Golden, *, exact: bool | None = None) -> list[str]:
        """What differs between ``golden`` and the stored ``case``.

        Parameters
        ----------
        case : str
            Case name.
        golden : Golden
            Outcome of running the case now.
        exact : bool, optional
            Compare the array hashes; by default only in the environment that
            wrote the reference.

        Returns
        -------
        list of str
            One line per difference; empty when the outcome agrees.
        """
        entry = self._json["cases"][case]
        exact = self.is_exact_here if exact is None else exact
        out = []
        if state_hash(golden.rng_state) != entry["rng_state_sha256"]:
            out.append("generator state: the order or the number of the draws changed")
        if set(golden.arrays) != set(entry["arrays"]):
            return [*out, f"arrays {sorted(golden.arrays)} instead of {sorted(entry['arrays'])}"]
        close = self._tolerant_differences(case, golden, entry)
        if exact:
            wanted = entry["sha256"][jit_mode()]
            changed = [name for name, sha in _hashes(golden).items() if sha != wanted.get(name)]
            if changed and not close:
                out.append(f"bytes of {changed} changed, within the rounding tolerance")
            elif changed:
                out.append(f"bytes of {changed} changed")
        return out + close

    def _tolerant_differences(self, case: str, golden: Golden, entry: dict) -> list[str]:
        out = []
        for name, array in golden.arrays.items():
            stored = entry["arrays"][name]
            if [array.dtype.str, *array.shape] != [stored["dtype"], *stored["shape"]]:
                out.append(f"{name}: {array.dtype.str} {array.shape} instead of "
                           f"{stored['dtype']} {tuple(stored['shape'])}")
                continue
            for part, values in (("cut-out", _cut(array)), ("block means", _block_means(array))):
                share = _outside(values, self._pixels[f"{case}/{name}/{part}"])
                if share > OUTLIER_SHARE:
                    out.append(f"{name}: {share:.1%} of the {part} differ")
            wanted = {key: np.asarray(values) for key, values in stored["statistics"].items()}
            # One flipped pixel moves a percentile by one rank.
            width = OUTLIER_SHARE * (wanted["p95"] - wanted["p05"]) + ATOL_E
            for key, values in _statistics(array).items():
                limit = OUTLIER_SHARE if key == "blank_share" else width
                if np.any(np.abs(np.asarray(values) - wanted[key]) > limit):
                    out.append(f"{name}: {key} {values} instead of {wanted[key].tolist()}")
        return out + _table_differences(_rounded(golden.table), entry["table"])


def _run(cases: Cases) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    entries: dict[str, Any] = {}
    pixels: dict[str, np.ndarray] = {}
    for case, run in cases.items():
        golden = run()
        entries[case] = {
            "rng_state_sha256": state_hash(golden.rng_state),
            "sha256": {jit_mode(): _hashes(golden)},
            "arrays": {
                name: {"dtype": array.dtype.str, "shape": list(array.shape),
                       "statistics": _statistics(array)}
                for name, array in golden.arrays.items()},
            "table": _rounded(golden.table),
        }
        for name, array in golden.arrays.items():
            pixels[f"{case}/{name}/cut-out"] = _cut(array)
            pixels[f"{case}/{name}/block means"] = _block_means(array)
    return entries, pixels


def main(suite: str, cases: Cases, module: str) -> None:
    """Command line of a ``make_*_golden`` script: rewrite the reference files.

    Runs the cases in two child processes, with and without numba compilation,
    because numba reads the switch once at import.
    """
    parser = argparse.ArgumentParser(description=f"Rewrite tests/golden/{suite}.json and .npz.")
    parser.add_argument("--hashes-to", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.hashes_to is not None:
        entries, pixels = _run(cases)
        args.hashes_to.write_text(json.dumps(entries))
        if jit_mode() == "jit":
            np.savez_compressed(args.hashes_to.with_suffix(".npz"), **pixels)
        return
    with tempfile.TemporaryDirectory() as folder:
        runs = {}
        for mode, flag in (("jit", "0"), ("nojit", "1")):
            path = Path(folder) / f"{mode}.json"
            subprocess.run([sys.executable, "-m", module, "--hashes-to", str(path)], check=True,
                           cwd=PROJECT_ROOT, env={**os.environ, "NUMBA_DISABLE_JIT": flag})
            runs[mode] = json.loads(path.read_text())
        for case, entry in runs["jit"].items():
            other = runs["nojit"][case]
            if other["rng_state_sha256"] != entry["rng_state_sha256"]:
                raise RuntimeError(f"{case}: the draws depend on numba compilation")
            entry["sha256"].update(other["sha256"])
        (FOLDER / f"{suite}.npz").write_bytes((Path(folder) / "jit.npz").read_bytes())
    document = {"environment": environment(), "cases": runs["jit"]}
    (FOLDER / f"{suite}.json").write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(runs['jit'])} cases to {FOLDER / suite}.json and .npz")
