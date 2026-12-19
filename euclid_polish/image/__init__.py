"""Persistent project image types.

``Image`` and ``ImageSet`` resolve lazily, so importing the package does not initialize the TensorFlow
persistence stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.image.collection import ImageSet as ImageSet
    from euclid_polish.image.core import FitsWCS as FitsWCS
    from euclid_polish.image.core import Image as Image
    from euclid_polish.image.core import Role as Role

__getattr__, __dir__, __all__ = attach(__name__, {
    "core": ["FitsWCS", "Image", "Role"],
    "collection": ["ImageSet"],
})
