"""Where sources can be: the field itself, and the frame around it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Light of a galaxy outside the field counts out to this many half-light radii.
OFF_FIELD_GALAXY_RE_SUPPORT = 4.0


@dataclass(frozen=True)
class FieldGeometry:
    """A square field and the frame of off-field sources around it. Positions are HR pixels ``(x, y)``.

    Parameters
    ----------
    side : int
        Side of the field in pixels.
    pixel_scale : float
        Arcsec per pixel.
    padding : int
        Width of the frame in pixels. 0 means no off-field sources.
    """

    side: int
    pixel_scale: float
    padding: int

    @property
    def area_arcmin2(self) -> float:
        """Area of the field."""
        side_arcmin = self.side * self.pixel_scale / 60.0
        return side_arcmin ** 2

    @property
    def frame_area_arcmin2(self) -> float:
        """Area of the frame."""
        pixel_area_arcmin2 = (self.pixel_scale / 60.0) ** 2
        return float(((self.side + 2 * self.padding) ** 2 - self.side**2) * pixel_area_arcmin2)

    def random_position(self, rng: np.random.Generator) -> tuple[float, float]:
        """Draw a position in the field."""
        return float(rng.uniform(0.0, self.side - 1)), float(rng.uniform(0.0, self.side - 1))

    def random_frame_position(self, rng: np.random.Generator) -> tuple[float, float]:
        """Draw a position in the frame, with a fixed number of draws."""
        side, padding = float(self.side), float(self.padding)
        if padding <= 0.0:
            raise ValueError("off-field galaxy padding is disabled")

        # Top/bottom own the four corners; left/right span only the field
        # height.  The four rectangles are disjoint and exactly tile the
        # expanded square minus the saved field.
        horizontal_area = padding * (side + 2.0 * padding)
        vertical_area = padding * side
        selector = float(rng.uniform(
            0.0, 2.0 * horizontal_area + 2.0 * vertical_area,
        ))
        if selector < horizontal_area:
            return (
                float(rng.uniform(-padding, side + padding)),
                float(rng.uniform(-padding, 0.0)),
            )
        selector -= horizontal_area
        if selector < horizontal_area:
            return (
                float(rng.uniform(-padding, side + padding)),
                float(rng.uniform(side, side + padding)),
            )
        selector -= horizontal_area
        if selector < vertical_area:
            return (
                float(rng.uniform(-padding, 0.0)),
                float(rng.uniform(0.0, side)),
            )
        return (
            float(rng.uniform(side, side + padding)),
            float(rng.uniform(0.0, side)),
        )

    def galaxy_reaches_field(self, position: tuple[float, float], re_arcsec: float) -> bool:
        """Whether the light of a galaxy of half-light radius ``re_arcsec`` reaches the field.

        Light farther out than the width of the frame never counts.
        """
        side = float(self.side)
        x_pix, y_pix = position
        dx = max(0.0, -float(x_pix), float(x_pix) - side)
        dy = max(0.0, -float(y_pix), float(y_pix) - side)
        support = min(
            float(self.padding), OFF_FIELD_GALAXY_RE_SUPPORT * float(re_arcsec) / self.pixel_scale)
        return bool(np.isfinite(support) and support > 0.0 and math.hypot(dx, dy) <= support)
