"""Super-resolve Euclid cutouts with a trained model, or a simulated field if you have no cutouts.

Without a model folder it uses ``polish_small``, the folder that ``train_small.py`` writes.

    python examples/super_resolve.py path/to/model --files VIS=vis.fits Y_E=y.fits J_E=j.fits H_E=h.fits
    python examples/super_resolve.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import euclid_polish as ep


def simulated_field(size: int) -> ep.Image:
    """A field of analytic galaxies and stars, as the training of ``train_small.py`` sees them."""
    forward = ep.ForwardModel(ep.PSFModel.gaussian(), noise=ep.noise.PoissonGaussianNoise())
    scene, stars = ep.SersicScenes(size=size).draw_with_stars(rng=12345)
    return forward.observe(scene, stars=stars, rng=12345).lr


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("model", type=Path, nargs="?", default=Path("polish_small"), help="model folder")
    parser.add_argument("--files", nargs="+", metavar="BAND=PATH", help="archive cutouts in ADU/s")
    parser.add_argument("--size", type=int, default=512, help="side of the simulated field, HR pixels")
    parser.add_argument("--out", type=Path, default=Path("sr.fits"))
    args = parser.parse_args(argv)
    if not args.model.is_dir():
        parser.error(f"there is no model folder {args.model}; run train_small.py first, or name a folder")

    model = ep.load_model(args.model)
    if args.files:
        image = ep.read_euclid_cutouts(dict(item.split("=", 1) for item in args.files))
    else:
        image = simulated_field(args.size)
    sr = model(image)
    sr.save_fits(args.out)

    print(f"{model}\n{image}\n{sr}\nwritten to {args.out}")
    for band in model.spec.bands_out:
        before, after = (float(x.data[..., x.band_names.index(band)].sum()) for x in (image, sr))
        print(f"{band}: {before:.4g} e- in, {after:.4g} e- out")


if __name__ == "__main__":
    main()
