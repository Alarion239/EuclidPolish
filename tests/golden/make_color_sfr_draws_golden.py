"""Golden draws of the color and star-formation sampler for the model versions that archived calibrations use.

Version 1 removes the noise of every band on its own, version 2 of the three ratios together. The models are made
by hand, a few small trees over 48 rows, so that the reference does not depend on scikit-learn.

Rewrite the reference with ``python -m tests.golden.make_color_sfr_draws_golden``, and only when a change is
intended.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors._codec import array_sha256, encode_array
from euclid_polish.sky.generation.priors.conditional_color_sfr import ConditionalColorSFRSampler
from tests.golden.store import environment, state_hash

REFERENCE = Path(__file__).with_name("color_sfr_draws.json")
ROWS = 48
#: The rows come in six groups of eight, from bright to faint.
_GROUP = np.repeat(np.arange(6), 8)
#: (magnitude, radius in arcseconds) of the draws; each is drawn from the forest and from both classes.
_QUERIES = ((19.0, 0.8), (21.5, 0.2), (23.0, 0.5), (24.5, 0.1), (24.5, 0.9), (27.0, 0.3))
_REPEATS = 2
#: The version of the model and the name of its forest.
CASES = {f"version {version}, {forest}": (version, forest)
         for version in (1, 2) for forest in ("two trees", "a leaf without SFR")}


def _tree(leaf_of_row: np.ndarray, **nodes: list) -> dict[str, Any]:
    """An encoded tree whose nodes are given and whose rows are sorted by leaf."""
    starts = np.concatenate(([0], np.cumsum(np.bincount(leaf_of_row, minlength=len(nodes["feature"])))))
    arrays = {**nodes, "row_order": np.argsort(leaf_of_row, kind="stable"), "node_row_start": starts}
    return {"node_count": len(nodes["feature"]),
            **{f"{name}_zlib_base64": encode_array(np.asarray(values), "<f8" if name == "threshold" else "<i4")
               for name, values in arrays.items()}}


def _forests() -> dict[str, list[dict[str, Any]]]:
    by_magnitude = _tree(  # VIS < 22, 22 to 24, > 24: groups 0-1, 2-3, 4-5
        np.array([1, 1, 3, 3, 4, 4])[_GROUP],
        feature=[0, -2, 0, -2, -2], threshold=[22.0, -2.0, 24.0, -2.0, -2.0],
        children_left=[1, -1, 3, -1, -1], children_right=[2, -1, 4, -1, -1])
    by_radius_too = _tree(  # VIS < 24: groups 0-3; else small (group 4) or large (group 5)
        np.array([1, 1, 1, 1, 3, 4])[_GROUP],
        feature=[0, -2, 1, -2, -2], threshold=[24.0, -2.0, -0.5, -2.0, -2.0],
        children_left=[1, -1, 3, -1, -1], children_right=[2, -1, 4, -1, -1])
    faint_apart = _tree(  # VIS < 26: groups 0-4; else group 5
        np.array([1, 1, 1, 1, 1, 2])[_GROUP],
        feature=[0, -2, -2], threshold=[26.0, -2.0, -2.0],
        children_left=[1, -1, -1], children_right=[2, -1, -1])
    return {"two trees": [by_magnitude, by_radius_too], "a leaf without SFR": [faint_apart]}


def model(version: int, forest: str) -> dict[str, Any]:
    """A model of 48 rows. Group 5 has no star-formation rate, and group 4 no quenched galaxy."""
    rng = np.random.default_rng(12)
    ratio = (1.5 + 0.2 * _GROUP)[:, None] * np.array([1.0, 1.2, 1.4]) + 0.3 * rng.standard_normal((ROWS, 3))
    valid = (_GROUP < 5) & (np.arange(ROWS) % 4 != 1)
    quenched = (np.arange(ROWS) % 4 == 2) & (_GROUP < 4)
    rank = np.where(valid, (np.arange(ROWS) + 0.5) / ROWS, np.nan)
    columns = {
        "ratio": (ratio, "<f4"),
        "ratio_var": ((0.05 * (1 + _GROUP))[:, None] ** 2 * rng.uniform(0.5, 1.5, (ROWS, 3)), "<f4"),
        "log_sfr": (np.where(valid, np.linspace(-2.0, 1.0, ROWS), np.nan), "<f4"),
        "weight": (rng.uniform(0.6, 1.0, ROWS), "<f4"),
        "sfr_rank": (rank, "<f4"),
        "sfr_valid": (valid, "|u1"),
        "sfr_class": (np.where(valid, np.where(quenched, 0, 1), 255), "|u1"),
    }
    if version >= 2:
        columns["vis_snr"] = (40.0 / (1 + _GROUP), "<f4")
    rows = {}
    for name, (values, dtype) in columns.items():
        rows[f"{name}_zlib_base64"] = encode_array(values, dtype)
        rows[f"{name}_sha256"] = array_sha256(values, dtype)
    return {
        "version": version, "kind": "conditional_color_sfr_forest", "row_count": ROWS, "catalog_version": 7,
        "calibration_fingerprint": "0" * 64, "selection": "made by hand",
        "re_imputation": {"pivot_mag": 23.0, "intercept_log10_arcsec": -0.4, "slope_log10_arcsec_per_mag": -0.08},
        "rows": rows, "trees": _forests()[forest]}


def run_case(version: int, forest: str) -> dict[str, Any]:
    """Every draw in order, and the state of the generator after the last."""
    sampler = ConditionalColorSFRSampler(model(version, forest))
    rng = np.random.default_rng(2024)
    draws = []
    for magnitude, radius in _QUERIES * _REPEATS:
        draws.append(sampler.sample(magnitude, radius, rng))
        draws.extend(sampler.sample_class_conditioned(magnitude, name, rng) for name in ("quenched", "star_forming"))
    return json.loads(json.dumps(
        {"draws": [asdict(draw) for draw in draws], "rng_state_sha256": state_hash(rng.bit_generator.state)}))


def main() -> None:
    """Write the reference file."""
    cases = {name: run_case(*case) for name, case in CASES.items()}
    document = {"environment": environment(), "cases": cases}
    REFERENCE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
