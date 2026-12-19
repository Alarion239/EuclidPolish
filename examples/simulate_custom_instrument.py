"""Simulate a two-band ground-based camera with a seeing that changes from scene to scene.

The PSF is a function that draws one seeing per scene and returns a Moffat profile for every band. Scenes,
noise and artifacts follow the instrument.

    python examples/simulate_custom_instrument.py --out camera
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import euclid_polish as ep

LR_SCALE, HR_SCALE = 0.2, 0.1  # arcsec per pixel: delivered, and of the sky model

CAMERA = ep.Instrument(
    "MyCam",
    bands=tuple(
        ep.Band.simple(name, LR_SCALE, psf_fwhm_arcsec=0.7, zeropoint_ab=zeropoint, exposure_time_s=300.0,
                       n_exposures=6, sky_mag_ab_arcsec2=sky, read_noise_e=5.0)
        for name, zeropoint, sky in (("r", 28.1, 21.0), ("i", 27.9, 20.0))),
    lr_scale_arcsec=LR_SCALE, hr_scale_arcsec=HR_SCALE)


def moffat_seeing(rng: np.random.Generator) -> dict[str, ep.PSF]:
    """Draw the seeing of one scene. The i band is 5% sharper than the r band."""
    seeing, beta = rng.normal(0.7, 0.05), 3.0  # FWHM in arcsec, Moffat index

    def moffat(fwhm: float) -> ep.PSF:
        core = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
        return ep.PSF.from_function(lambda x, y: (1 + (x**2 + y**2) / core**2) ** -beta, HR_SCALE, size=61)

    return {"r": moffat(seeing), "i": moffat(0.95 * seeing)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("camera"), help="folder of the two FITS files")
    parser.add_argument("--size", type=int, default=512, help="side of the scene, high-resolution pixels")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    forward = ep.ForwardModel(moffat_seeing, noise=ep.noise.PoissonGaussianNoise(),
                              artifacts=[ep.artifacts.CosmicRays(rate=1e-4)], instrument=CAMERA)
    scene = ep.SersicScenes(size=args.size, instrument=CAMERA).draw(rng=args.seed)
    observation = forward.observe(scene, rng=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    observation.lr.save_fits(args.out / "lr.fits")
    observation.truth.save_fits(args.out / "truth.fits")
    print(f"{observation.lr}\n{observation.truth}\nwritten to {args.out}")


if __name__ == "__main__":
    main()
