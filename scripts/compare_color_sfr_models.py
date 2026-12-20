"""Cross-validated comparison: colour+SFR forest vs joint XD Gaussian mixture.

Both models are judged on what GENERATION would draw, pushed through each
held-out Q1 row's own measurement noise (a posterior-predictive check), and
compared with that row's measured values:

- forest: the production sampler's draw (pick a neighbourhood row by QRF
  weight, per-band analytic deconvolution, SFR own-or-borrowed), grown with
  the tuned settings (leaf 200, 2 of 3 inputs, SFR split censor);
- mixture: :mod:`euclid_polish.population.color_sfr_mixture`, conditioned on
  the row's magnitude and (when resolved) size.

Metrics per held-out row, averaged by galaxy weight, as skill against the
unconditional training distribution (higher is better):
- CRPS of asinh(ratio/0.1) for Y, J, H and of log SFR (censored −5);
- energy score of the four outputs jointly (SFR-valid rows), dimensions
  scaled by their robust spread — the joint metric the marginal CRPS misses;
plus Spearman correlation matrices and quenched fractions by magnitude/size.

Usage: python scripts/compare_color_sfr_models.py [--folds 5 --test-per-fold 2000 --components 2,3,4]
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from euclid_polish.population.color_sfr_comparison import (
    FOREST,
    HeldOutComparison,
    MeasuredGalaxies,
    mixture_name,
    summarize_comparison,
)
from euclid_polish.population.euclid_galaxy_prior import ConditionalRadiusLaw

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/population_comparison/euclid_population.csv"
ACTIVE = ROOT / "data/population_comparison/calibrations/joint_galaxy_population_active.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--test-per-fold", type=int, default=2000)
    ap.add_argument("--components", default="2,3,4")
    ap.add_argument("--out", type=Path, default=ROOT / "output/color_sfr_mixture/comparison.json")
    ap.add_argument("--summarise-only", action="store_true",
                    help="rebuild the summary from the saved .records.npz")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    components = [int(count) for count in args.components.split(",")]
    law = ConditionalRadiusLaw.from_payload(json.loads(ACTIVE.read_text())["radius_law"])
    galaxies = MeasuredGalaxies.read(CATALOG, law)

    records_path = args.out.with_suffix(".records.npz")
    if not args.summarise_only:
        records = HeldOutComparison(galaxies, components).run(
            folds=args.folds, test_per_fold=args.test_per_fold, report=partial(print, flush=True))
        np.savez_compressed(records_path, **records)  # pyright: ignore[reportArgumentType]  # no column is named allow_pickle
    with np.load(records_path) as saved:
        summary = summarize_comparison(
            dict(saved), galaxies.rows, [FOREST, *map(mixture_name, components)], args.folds)
    args.out.write_text(json.dumps(summary, indent=1))
    for part in ("skill", "paired_vs_forest"):
        print(json.dumps({name: np.round(entry["mean"], 4).tolist()
                          for name, entry in summary[part].items()}))
    print("done", flush=True)


if __name__ == "__main__":
    main()
