"""What the observation does with a PSF kernel: the words of its settings, and their checks.

:mod:`~euclid_polish.sky.observation.optics` and :mod:`~euclid_polish.sky.observation.steady_psf` do what the
words say. This module imports nothing heavy, so that the training settings can offer the words without
loading the forward model. The first word of each is the default, which corrects nothing.
"""

from __future__ import annotations

#: How the convolved HR plane becomes LR pixels.
LR_PIXELS = ("sum", "center")
#: What a warp does to the position of a source: move it with the field, or keep the sharpest core in place.
WARP_CENTERS = ("free", "core")
#: What the roll and the warp do with negative pixels of a kernel.
NEGATIVE_PIXELS = ("clip", "keep")
#: Strongest warp whose core can be kept in place. None of 25000 draws up to it failed, but 6 of 1500 up to 40
#: did: such a warp folds the core, and no constant puts it back.
CORE_ALPHA_MAX = 20.0


def check_lr_pixels(value: str) -> str:
    """Return ``value`` if it is one of :data:`LR_PIXELS`, else raise ValueError."""
    if value not in LR_PIXELS:
        raise ValueError(f"lr_pixels must be 'sum' or 'center', got {value!r}")
    return value


def check_warp_center(center: str, alpha_max: float) -> None:
    """Raise ValueError unless ``center`` is in :data:`WARP_CENTERS` and possible for the strongest warp."""
    if center not in WARP_CENTERS:
        raise ValueError(f"psf_warp_center must be one of {', '.join(WARP_CENTERS)}; got {center!r}")
    if center == "core" and float(alpha_max) > CORE_ALPHA_MAX:
        raise ValueError(f"psf_warp_center='core' needs a psf_warp_alpha_max of at most {CORE_ALPHA_MAX:g}, "
                         f"got {float(alpha_max):g}: a few draws in a thousand would fold the core, and the "
                         "run would stop there")


def check_negative_pixels(negative: str) -> None:
    """Raise ValueError unless ``negative`` is one of :data:`NEGATIVE_PIXELS`."""
    if negative not in NEGATIVE_PIXELS:
        raise ValueError(f"psf_negative_pixels must be one of {', '.join(NEGATIVE_PIXELS)}; got {negative!r}")
