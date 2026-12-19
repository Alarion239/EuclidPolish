"""Add your own artifact, a satellite trail, to the Euclid forward model and to a model of your own.

An artifact has two steps. ``draw`` makes the random choices of one scene, ``apply`` paints them on the
low-resolution image. ``prob`` is the share of scenes that get it; the model takes care of that.

    python examples/custom_artifact.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

import euclid_polish as ep


@dataclass(frozen=True)
class SatelliteTrail(ep.artifacts.Artifact):
    """A straight trail of light, as bright as ``level_sigma`` times the noise of each band."""

    level_sigma: float = 5.0
    width_pix: float = 2.0  # standard deviation across the trail
    prob: float = 1.0

    def draw(self, context: ep.artifacts.SceneContext, rng: np.random.Generator) -> np.ndarray:
        """Draw angle and offset; return the light of the trail, shape (H, W, C), electrons."""
        height, width, _ = context.lr.shape
        angle, offset = rng.uniform(0, np.pi), rng.uniform(-0.3, 0.3) * min(height, width)
        y, x = np.indices((height, width), dtype=np.float32)
        distance = (x - width / 2) * np.sin(angle) - (y - height / 2) * np.cos(angle) - offset
        profile = np.exp(-0.5 * (distance / self.width_pix) ** 2)
        return profile[..., None] * self.level_sigma * context.noise_sigma_e

    def apply(self, lr: np.ndarray, drawn: np.ndarray) -> np.ndarray:
        """Add the light."""
        return lr + drawn


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--size", type=int, default=256, help="side of the scene, high-resolution pixels")
    args = parser.parse_args(argv)
    trail = SatelliteTrail()
    psf = ep.PSFModel.gaussian()  # the measured Euclid PSFs are not distributed
    plain, with_trail = ep.EuclidForwardModel(psf), ep.EuclidForwardModel(psf, extra_artifacts=[trail])
    scene, stars = ep.SersicScenes(size=args.size).draw_with_stars(rng=0)
    # Everything else is drawn as before, so the difference of the two images is the trail alone.
    images = [model.observe(scene, stars=stars, rng=1).lr.data for model in (plain, with_trail)]
    for band, peak in zip(ep.EUCLID.band_names, (images[1] - images[0]).max(axis=(0, 1)), strict=True):
        print(f"{band}: trail of up to {peak:.0f} e-/pixel")
    noise = ep.noise.GaussianNoise(sigma_e=30.0)
    print(ep.ForwardModel(psf, noise, artifacts=[trail]).observe(scene, stars=stars, rng=1).lr)


if __name__ == "__main__":
    main()
