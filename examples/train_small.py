"""Train a small network on simulated scenes. It needs no data files.

Scenes of analytic galaxies and stars are observed anew at every visit, with Gaussian PSFs and the photon and
read noise of the Euclid bands, and the network trains on crops of 96 fine pixels. The default 2000 steps take
under two minutes on a 10-core laptop CPU; their whole CPU time is about 11 minutes, so a smaller laptop takes
longer. The network is for learning how the pieces fit together, not for real images: its scenes are not
calibrated.

    python examples/train_small.py --out polish_small
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import euclid_polish as ep


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("polish_small"), help="folder of the run")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--resume", action="store_true", help="continue the run in --out")
    parser.add_argument("--tiny", action="store_true", help="a few seconds, to see that everything works")
    args = parser.parse_args(argv)

    forward = ep.ForwardModel(ep.PSFModel.gaussian(), noise=ep.noise.PoissonGaussianNoise())
    recipe = ep.TrainingRecipe.small(steps=args.steps).replace(seed=0)
    data = ep.SimulatedPairs(ep.SersicScenes(size=256), forward, validation=8, hr_crop=96)
    if args.tiny:
        recipe = recipe.replace(steps=2, evaluate_every=1, lr_warmup_steps=0, num_res_blocks=1)
        data = ep.SimulatedPairs(ep.SersicScenes(size=64), forward, validation=1, hr_crop=32)

    model = ep.train(data, args.out, recipe=recipe, resume=args.resume)
    print(f"{model}\nin {args.out}; load it with ep.load_model({str(args.out)!r})")


if __name__ == "__main__":
    main()
