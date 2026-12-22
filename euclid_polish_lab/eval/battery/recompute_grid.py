"""Recompute the grid rows of stored battery runs from their per-window scores.

    python -m euclid_polish_lab.eval.battery.recompute_grid output/battery --out /some/other/folder

For each run folder (one with a ``battery.json``, at the given path or directly
below it) this writes ``<out>/<run>/battery.json``, a byte copy of the stored
report, and beside it ``<out>/<run>/grid_rows.json`` with the rows computed as
:mod:`.grid` computes them now, next to the values the stored report gives. The
run folder is only read, and nothing that exists is written over; no model or
image is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence

import numpy as np

from euclid_polish_lab.eval.battery import grid
from euclid_polish_lab.eval.battery.common import write_json

REPORT = "battery.json"
OUTPUT = "grid_rows.json"
REFERENCES = ("jwst_real", "lr_real", "lr_syn", "truth_syn", "white_real", "white_syn")
ROW_KEYS = ("real3", "syn3", "syn6", "real_out3", "syn_out3")


class NotStored(Exception):
    """A run that does not hold the per-window scores."""


def run_folders(path: str) -> list[str]:
    """``path`` when it is a run folder, else the run folders directly below it."""
    if os.path.isfile(os.path.join(path, REPORT)):
        return [path]
    below = (os.path.join(path, name) for name in sorted(os.listdir(path)))
    return [folder for folder in below if os.path.isfile(os.path.join(folder, REPORT))]


def _arrays(folder: str, *parts: str) -> dict[str, np.ndarray]:
    path = os.path.join(folder, *parts)
    if not os.path.isfile(path):
        raise NotStored(os.path.join(*parts))
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def recompute(folder: str) -> dict:
    """``{"grid": the corrected tables, "stored": the report's own rows, "names"}``
    of one run; :class:`NotStored` names the first missing file."""
    report = _json(os.path.join(folder, REPORT))
    models = report["meta"]["models"]
    prep_path = os.path.join("shared", "grid_prep.json")
    if not os.path.isfile(os.path.join(folder, prep_path)):
        raise NotStored(prep_path)
    meta = _json(os.path.join(folder, prep_path))
    arrays = _arrays(folder, "shared", "grid_prep.npz")
    catalogue = _arrays(folder, "shared", "grid_catalogue.npz")
    refs = {name: _arrays(folder, "shared", f"grid_ref_{name}.npz") for name in REFERENCES}
    stats = {}
    for info in models:
        a = _arrays(folder, "models", info["slug"], "grid.npz")
        stats[info["spec"]] = {dom: {k[len(dom) + 1:]: v for k, v in a.items() if k.startswith(dom + "_")}
                               for dom in ("real", "syn")}
    tables = grid.summarize(meta, arrays, catalogue, refs, stats, [info["spec"] for info in models])
    old = report.get("grid") or {}
    stored = {**(old.get("models") or {}), **(old.get("references") or {})}
    return {"source": os.path.basename(os.path.abspath(folder)), "created": report["meta"].get("created"),
            "names": {info["spec"]: info["name"] for info in models}, "grid": tables,
            "stored": {name: {k: row[k] for k in ROW_KEYS if k in row} for name, row in stored.items()}}


def _cells(row: dict) -> str:
    return "  ".join(f"{k} {100 * row[k]:5.1f}%" for k in ROW_KEYS if row.get(k) is not None)


def describe(result: dict) -> str:
    """The corrected rows of one run beside the stored ones."""
    lines = [f"{result['source']} ({result['created']})"]
    tables = result["grid"]
    for fault in tables["refused"]:
        lines.append(f"  withheld: {fault}")
    for name, row in {**tables["models"], **tables["references"]}.items():
        lines.append(f"  {result['names'].get(name, name):>12}  {_cells(row)}")
        lines.append(f"  {'was':>12}  {_cells(result['stored'].get(name, {}))}")
    return "\n".join(lines)


def taken_targets(folders: Sequence[str], out: str) -> list[str]:
    """The folders below ``out`` that already hold a report or its rows, a run that is read included."""
    targets = (os.path.join(out, os.path.basename(os.path.abspath(folder))) for folder in folders)
    return [target for target in targets
            if any(os.path.lexists(os.path.join(target, name)) for name in (REPORT, OUTPUT))]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", help="a battery run folder, or a folder of run folders")
    p.add_argument("--out", required=True, help="where the copies and the corrected rows go")
    args = p.parse_args(argv)
    source, out = os.path.realpath(args.path), os.path.realpath(args.out)
    if os.path.commonpath([source, out]) == source:
        p.error("--out must be outside the folder that is read")
    folders = run_folders(args.path)
    taken = taken_targets(folders, out)
    if taken:
        p.error(f"--out already holds reports, and none is written over: {', '.join(taken)}")
    for folder in folders:
        name = os.path.basename(os.path.abspath(folder))
        if not _json(os.path.join(folder, REPORT)).get("grid"):
            print(f"{name}: no grid rows in its report")
            continue
        try:
            result = recompute(folder)
        except NotStored as missing:
            print(f"{name}: not recomputed, {missing} is not stored here")
            continue
        target = os.path.join(out, name)
        os.makedirs(target, exist_ok=True)
        shutil.copyfile(os.path.join(folder, REPORT), os.path.join(target, REPORT))
        write_json(os.path.join(target, OUTPUT), result)
        print(describe(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
