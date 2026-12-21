"""Cross-validated hyperparameter search for the color+SFR forest.

The forest is a conditional-DISTRIBUTION model: a draw resamples real Q1 rows
from the query's leaf neighborhood. So a configuration is scored by how well
that neighborhood predicts a held-out galaxy's measured outputs, with the
continuous ranked probability score (CRPS) of the weighted empirical
distribution, a proper scoring rule. Lower is better.

Protocol (K-fold, paired across configurations):
- rows are split into K folds with a fixed seed; each configuration is grown
  on K−1 folds, and its leaves are populated with the TRAINING rows only (as
  production populates them with every catalog row), so a held-out row
  never predicts itself and never shaped a split;
- for each held-out row the QRF weights over training rows are the average
  over trees of w_j / W_leaf (as ``ConditionalColorSFRSampler`` gathers them);
- outputs scored: asinh(ratio/0.1) for Y, J, H (the split-target space) and
  log SFR censored at −5 (SFR-valid held-out rows only, predicted from the
  neighborhood's SFR-valid rows, as the sampler's borrow policy does);
- skill = 1 − CRPS / CRPS(unconditional training distribution), per output;
  the headline score is the mean skill over the four outputs, weighted by
  galaxy weight, with fold-paired differences for error bars.

Scores are on the MEASURED (noisy) outputs, before the sampler's per-draw
deconvolution: measurement noise is the same for every configuration, so it
shifts every CRPS equally and does not change the ranking.

Usage:
    python scripts/tune_color_sfr_forest.py --out output/color_sfr_tuning/results.json
Re-running with the same --out skips configurations already scored.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.sky.generation.priors.euclid_galaxy_prior import ConditionalRadiusLaw
from euclid_polish_lab.population.color_sfr_rows import read_color_sfr_rows
from euclid_polish_lab.population.color_sfr_tuning import ForestConfig, HeldOutGalaxies
from euclid_polish_lab.population.conditional_color_sfr_fit import COLOR_SFR_SPLIT_CENSOR_LOGSFR

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/population_comparison/euclid_population.csv"
ACTIVE = ROOT / "data/population_comparison/calibrations/joint_galaxy_population_active.json"
OUTPUT_NAMES = ("asinh_y", "asinh_j", "asinh_h", "log_sfr")
NO_CENSOR = -1e9
BASE = ForestConfig(censor=COLOR_SFR_SPLIT_CENSOR_LOGSFR, min_leaf=25.0, max_features=1.0, trees=50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "output/color_sfr_tuning/results.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test-per-fold", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--stage", choices=("grid", "trees", "censor", "all"), default="all")
    parser.add_argument("--min-leaves", default="5,10,25,50,100,200",
                        help="comma-separated minimum leaf weights for the grid")
    parser.add_argument("--max-features", default="1.0,0.67,0.34",
                        help="comma-separated feature fractions for the grid")
    return parser.parse_args()


def grid(args: argparse.Namespace, *, censor: float) -> Iterator[ForestConfig]:
    """Every leaf weight with every fraction of the inputs."""
    for features in args.max_features.split(","):
        for leaf in args.min_leaves.split(","):
            yield replace(BASE, censor=censor, min_leaf=float(leaf), max_features=float(features))


def best_of_grid(scored: dict[str, Any]) -> ForestConfig:
    """The configuration with the usual censor and number of trees that has the highest mean skill."""
    candidates = [
        entry for entry in scored.values()
        if entry["config"]["censor"] == BASE.censor and entry["config"]["trees"] == BASE.trees]
    best = max(candidates, key=lambda entry: np.mean([np.mean(fold["skill"]) for fold in entry["folds"]]))
    return ForestConfig(**best["config"])


def configurations(args: argparse.Namespace, scored: dict[str, Any]) -> Iterator[ForestConfig]:
    """The configurations of the chosen stages; the second stage starts from the best of the first."""
    if args.stage in ("grid", "all"):
        yield replace(BASE, censor=NO_CENSOR)          # without the lower limit on the SFR
        yield from grid(args, censor=BASE.censor)
    if args.stage in ("trees", "all"):
        best = best_of_grid(scored)
        for trees in (25, 100, 200):
            yield replace(best, trees=trees)
    if args.stage in ("censor", "all"):
        # Does the SFR censor matter at the chosen leaf size? (At 25 it is a wash.)
        yield from grid(args, censor=NO_CENSOR)


def score(galaxies: HeldOutGalaxies, config: ForestConfig) -> dict[str, Any]:
    """Score a configuration on every fold."""
    folds = []
    for fold in range(len(galaxies.test_rows)):
        result = galaxies.score(config, fold)
        folds.append(result)
        print(f"{config.name} fold {fold}: skill {np.round(result['skill'], 4)} "
              f"fit {result['fit_seconds']:.0f}s", flush=True)
    return {"config": config.as_dict(), "folds": folds}


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    law = ConditionalRadiusLaw.from_payload(json.loads(ACTIVE.read_text())["radius_law"])
    rows = read_color_sfr_rows(CATALOG, radius_law=law)
    galaxies = HeldOutGalaxies.draw(
        rows, fold_count=args.folds, test_per_fold=args.test_per_fold, seed=args.seed)
    results = json.loads(args.out.read_text()) if args.out.exists() else {
        "protocol": {"folds": args.folds, "test_per_fold": args.test_per_fold, "seed": args.seed,
                     "rows": rows.weight.size, "outputs": OUTPUT_NAMES},
        "configs": {},
    }
    scored = results["configs"]
    for config in configurations(args, scored):
        if config.name not in scored:
            scored[config.name] = score(galaxies, config)
            args.out.write_text(json.dumps(results, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
