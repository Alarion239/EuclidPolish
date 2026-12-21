"""The IllustrisTNG atlas, donor, and rendering domain.

The names resolve lazily, so importing :mod:`euclid_polish.tng` does not load FITS, OpenCV, SciPy, or
plotting dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.tng.atlas import TNGAtlas as TNGAtlas
    from euclid_polish.tng.atlas import TNGGalaxy as TNGGalaxy
    from euclid_polish.tng.catalog import TNGGalaxyProperties as TNGGalaxyProperties
    from euclid_polish.tng.catalog import TNGPropertyCatalog as TNGPropertyCatalog
    from euclid_polish.tng.image import TNGSurfaceBrightnessImage as TNGSurfaceBrightnessImage
    from euclid_polish.tng.radius_manifest import TNGRadiusManifest as TNGRadiusManifest
    from euclid_polish.tng.renderer import TNGRenderer as TNGRenderer
    from euclid_polish.tng.settings import TNGSettings as TNGSettings
    from euclid_polish.tng.types import RenderedTNG as RenderedTNG
    from euclid_polish.tng.types import TNGRenderTrace as TNGRenderTrace
    from euclid_polish.tng.types import TNGView as TNGView

__getattr__, __dir__, __all__ = attach(__name__, {
    "atlas": ["TNGAtlas", "TNGGalaxy"],
    "catalog": ["TNGGalaxyProperties", "TNGPropertyCatalog"],
    "image": ["TNGSurfaceBrightnessImage"],
    "radius_manifest": ["TNGRadiusManifest"],
    "renderer": ["TNGRenderer"],
    "settings": ["TNGSettings"],
    "types": ["RenderedTNG", "TNGRenderTrace", "TNGView"],
})
