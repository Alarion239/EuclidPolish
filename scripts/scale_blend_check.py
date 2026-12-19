"""Bright-core holes with and without the inference-side flux scaling
(:mod:`euclid_polish.eval.scale_blend`), on the battery's holes tiles
(13 NEXUS galaxies + the poster, :mod:`euclid_polish.eval.battery.holes`).

    python scripts/scale_blend_check.py milestone:member_280@200000 milestone:member_282@200000 \\
        --scales 10,30,100 --out output/scale_blend/280-282.json

Per model and scale: the hole % per band and tile (``real_metrics``), the
holes test's headline (mean over bands and tiles) and the poster alone, plus
the flux ratio, so a blend that only fills holes by brightening is visible.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from euclid_polish.eval.battery import holes  # noqa: E402
from euclid_polish.eval.battery.common import (  # noqa: E402
    ModelRunner,
    experiment_tiles,
    real_tile_input,
    resolve,
    write_json,
)
from euclid_polish.eval.scale_blend import scale_blend  # noqa: E402
from euclid_polish.web.helpers import real_metrics  # noqa: E402
from euclid_polish.web.helpers.experiments import _compact  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--scales", default="10,30,100")
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="nexus,poster",
                    help="which holes records to run (nexus, poster)")
    args = ap.parse_args()
    scales = [float(s) for s in args.scales.split(",") if s]
    wanted = {r.strip() for r in args.records.split(",") if r.strip()}
    tiles = {name: experiment_tiles(rec) for name, rec in holes.RECORDS.items() if name in wanted}
    runner = ModelRunner()
    out: dict = {"scales": scales, "models": {}}
    for spec in args.specs:
        info = resolve(spec)
        print(f"• {info.name}", flush=True)
        res: dict = {}
        for name, refs in tiles.items():
            items: dict = {"plain": []} | {f"s{s:g}": [] for s in scales}
            per_tile: dict = {}
            for ref in refs:
                lr, lr_input = real_tile_input(ref)
                plain = runner.sr(info, lr_input)
                runs = {"plain": plain}
                for s in scales:
                    blended = scale_blend(lambda x, info=info: runner.sr(info, x), lr_input, s, plain=plain)
                    runs[f"s{s:g}"] = blended[0]
                per_tile[ref] = {}
                for key, sr in runs.items():
                    m = real_metrics.tile_metrics(lr, sr)
                    items[key].append(m)
                    per_tile[ref][key] = _compact(m)
                print(f"  {ref}: " + " ".join(
                    f"{k} {per_tile[ref][k]['summary'].get('hole_pct_mean', float('nan')):.2f}%"
                    for k in runs), flush=True)
            res[name] = {"tiles": per_tile,
                         "summary": {k: real_metrics.aggregate(v) for k, v in items.items()}}
        out["models"][info.spec] = res
        runner.release()
        write_json(args.out, out)
    for spec, res in out["models"].items():
        for name, block in res.items():
            row = " ".join(f"{k} {v['summary'].get('hole_pct_mean', float('nan')):.2f}%"
                           for k, v in block["summary"].items())
            print(f"{spec} {name}: {row}")
    print(json.dumps({"written": args.out}))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
