"""Field-scale LR variations absent from compact empirical PSF stamps.

The empirical ePSFs describe ordinary point sources well, but two effects live
on scales larger than a training cutout:

* very bright stars thousands of pixels outside a field can leave a long,
  nearly straight diffraction wing across most or all of the cutout;
* overlapping pointings can have visibly different background-noise levels.

Both helpers here are deterministic for a supplied NumPy generator.  They
operate on the delivered 0.10-arcsec LR grid and never modify the clean HR
target.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DistantStarWing:
    """One field-spanning wing cast by a star far outside the LR cutout."""

    angle_rad: float
    offset_lr_pix: float
    source_side: int
    amplitude_sigma: float
    width_lr_pix: float
    fade_length_lr_pix: float


def draw_distant_star_wings(
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    probability: float,
    amplitude_sigma_min: float,
    amplitude_sigma_max: float,
    width_min_lr_pix: float,
    width_max_lr_pix: float,
    fade_length_min_lr_pix: float,
    fade_length_max_lr_pix: float,
) -> tuple[DistantStarWing, ...]:
    """Possibly draw one wing whose parent star lies far beyond the cutout."""
    if rng.random() >= float(probability):
        return ()
    height, width = (int(shape[0]), int(shape[1]))
    angle = float(rng.uniform(0.0, np.pi))
    half_extent = 0.5 * (
        abs(np.sin(angle)) * width + abs(np.cos(angle)) * height
    )
    return (DistantStarWing(
        angle_rad=angle,
        offset_lr_pix=float(rng.uniform(-0.9, 0.9) * half_extent),
        source_side=1 if rng.random() < 0.5 else -1,
        amplitude_sigma=float(rng.uniform(
            amplitude_sigma_min, amplitude_sigma_max,
        )),
        width_lr_pix=float(rng.uniform(
            width_min_lr_pix, width_max_lr_pix,
        )),
        fade_length_lr_pix=float(rng.uniform(
            fade_length_min_lr_pix, fade_length_max_lr_pix,
        )),
    ),)


def add_distant_star_wings(
    image_e: np.ndarray,
    wings: tuple[DistantStarWing, ...],
    *,
    local_sigma_e: float,
) -> np.ndarray:
    """Add off-field-star wings to one delivered LR band.

    Across each wing the profile is Gaussian. Along it, an exponential taper
    approximates the measured portion of a much larger off-field PSF wing:
    brightest at the boundary facing the parent star, then fading through the
    cutout. The parent itself is never rendered.
    """
    if not wings or local_sigma_e <= 0.0:
        return image_e
    out = np.asarray(image_e, dtype=np.float32).copy()
    height, width = out.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0

    for wing in wings:
        sin_a = float(np.sin(wing.angle_rad))
        cos_a = float(np.cos(wing.angle_rad))
        dx = xx - cx
        dy = yy - cy
        across = -sin_a * dx + cos_a * dy - wing.offset_lr_pix
        along = cos_a * dx + sin_a * dy
        cross_profile = np.exp(
            -0.5 * (across / wing.width_lr_pix) ** 2
        )
        half_along_extent = 0.5 * (
            abs(cos_a) * (width - 1) + abs(sin_a) * (height - 1)
        )
        distance_from_source_edge = np.maximum(
            half_along_extent - wing.source_side * along, 0.0,
        )
        long_profile = np.exp(
            -distance_from_source_edge / wing.fade_length_lr_pix
        )
        out += np.float32(local_sigma_e * wing.amplitude_sigma) * (
            cross_profile * long_profile
        ).astype(np.float32)
    return out


def draw_noise_scale_map(
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    global_scale_min: float,
    global_scale_max: float,
    region_probability: float,
    region_fraction_min: float,
    region_fraction_max: float,
    region_step_min: float,
    region_step_max: float,
    global_scale: float | None = None,
) -> np.ndarray:
    """Draw a field-wide noise scale plus an oversized rotated rectangle.

    The rectangle is much longer than the cutout and therefore appears as one
    pointing/intersection region with a straight rotated boundary.  Rejection
    sampling keeps its visible coverage between the requested fractions.

    Its depth step is drawn from ``[region_step_min, region_step_max]`` and
    applied deeper or shallower with equal probability: a real seam is one side
    of the field receiving a different number of exposures, which scales the
    noise by the square root of an integer ratio.

    ``global_scale`` pins the field-wide factor instead of drawing one, so the
    bands of a scene can share a depth while each draws its own seam.
    """
    height, width = (int(shape[0]), int(shape[1]))
    if height < 1 or width < 1:
        raise ValueError(f"shape must be positive, got {shape}")
    if global_scale is None:
        global_scale = rng.uniform(global_scale_min, global_scale_max)
    global_scale = float(global_scale)
    scale_map = np.full((height, width), global_scale, dtype=np.float32)
    if rng.random() >= float(region_probability):
        return scale_map

    yy, xx = np.indices((height, width), dtype=np.float32)
    cy0 = (height - 1) / 2.0
    cx0 = (width - 1) / 2.0
    diagonal = float(np.hypot(height, width))
    target_fraction = float(
        rng.uniform(region_fraction_min, region_fraction_max)
    )
    best_mask = None
    best_distance = np.inf

    for _ in range(64):
        angle = float(rng.uniform(0.0, np.pi))
        sin_a = float(np.sin(angle))
        cos_a = float(np.cos(angle))
        # An offset long strip gives one pointing-like region, commonly with
        # only one boundary crossing the cutout.
        offset = float(rng.uniform(-0.45, 0.45) * diagonal)
        centre_x = cx0 - sin_a * offset
        centre_y = cy0 + cos_a * offset
        half_width = float(rng.uniform(0.12, 0.42) * min(height, width))
        dx = xx - centre_x
        dy = yy - centre_y
        along = cos_a * dx + sin_a * dy
        across = -sin_a * dx + cos_a * dy
        mask = (
            (np.abs(along) <= 1.5 * diagonal)
            & (np.abs(across) <= half_width)
        )
        fraction = float(mask.mean())
        distance = abs(fraction - target_fraction)
        if distance < best_distance:
            best_mask = mask
            best_distance = distance
        if region_fraction_min <= fraction <= region_fraction_max:
            best_mask = mask
            break

    if best_mask is not None and np.any(best_mask):
        step = float(rng.uniform(region_step_min, region_step_max))
        if rng.random() < 0.5:
            step = 1.0 / step
        scale_map[best_mask] *= np.float32(step)
    return scale_map


@dataclass(frozen=True)
class DepthVariation:
    """How the noise level changes within and between fields.

    Parameters
    ----------
    global_scale : tuple of float, optional
        Range of the factor on the noise of a whole field, shared by the bands. It is narrow because the
        measured sky levels already carry the spread between real fields, and being common to all bands
        it would raise the correlation of their depths. It only keeps scenes off the discrete levels of
        the table.
    region_probability : float, optional
        Probability that a band has a pointing seam. Bands draw on their own: real VIS and NISP mosaics do
        not share their boundaries. Seams appear in 7 to 12% of scene-sized Q1 noise cutouts.
    region_fraction : tuple of float, optional
        Range of the share of the field on one side of the seam.
    region_step : tuple of float, optional
        Range of the ratio of the two noise levels. The sides differ in their number of exposures, so the
        ratio is the square root of a small integer ratio: 1.15 for 4:3, 1.22 for 3:2, 1.41 for 2:1.
    """

    global_scale: tuple[float, float] = (0.99, 1.01)
    region_probability: float = 0.10
    region_fraction: tuple[float, float] = (0.25, 0.50)
    region_step: tuple[float, float] = (1.10, 1.45)

    def __post_init__(self) -> None:
        low, high = self.global_scale
        if not 0.0 < low <= high:
            raise ValueError(f"the global noise scale must satisfy 0 < min <= max, got {self.global_scale}")
        if not 0.0 <= self.region_probability <= 1.0:
            raise ValueError(f"the noise region probability must be in [0, 1], got {self.region_probability}")
        low, high = self.region_fraction
        if not 0.0 < low <= high < 1.0:
            raise ValueError(
                f"the noise region fraction must satisfy 0 < min <= max < 1, got {self.region_fraction}")
        low, high = self.region_step
        if not 1.0 <= low <= high:
            raise ValueError(f"the noise region step must satisfy 1 <= min <= max, got {self.region_step}")

    def draw(
        self, shape: tuple[int, int], band_names: Sequence[str], rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Draw the noise factor of every LR pixel, shape ``(H, W)``, for each band of one scene."""
        field_scale = float(rng.uniform(*self.global_scale))
        return {
            name: draw_noise_scale_map(
                shape, rng, global_scale=field_scale,
                global_scale_min=self.global_scale[0], global_scale_max=self.global_scale[1],
                region_probability=self.region_probability,
                region_fraction_min=self.region_fraction[0], region_fraction_max=self.region_fraction[1],
                region_step_min=self.region_step[0], region_step_max=self.region_step[1])
            for name in band_names
        }
