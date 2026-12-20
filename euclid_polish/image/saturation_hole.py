"""The hole that MER leaves in a saturated star."""

from __future__ import annotations

import numpy as np

#: Side in pixels of the central square that must be free of holes.
CORE_SIDE_PX = 7


def core_is_saturated(data: np.ndarray, core_side: int = CORE_SIDE_PX) -> bool:
    """Whether the star in the middle of a cutout is saturated.

    MER sets pixels above the well capacity to zero, so a saturated star has values that are zero, negative or
    not finite at its center.

    Parameters
    ----------
    data : ndarray, shape (H, W)
        The cutout, in any unit.
    core_side : int, optional
        Side of the central square that is looked at, in pixels. Below 1, no star counts as saturated.

    Returns
    -------
    bool
    """
    if core_side < 1:
        return False
    cy, cx = data.shape[0] // 2, data.shape[1] // 2
    half = core_side // 2
    core = data[max(0, cy - half): cy + half + 1, max(0, cx - half): cx + half + 1]
    return core.size == 0 or bool((~np.isfinite(core)).any() or (core <= 0).any())
