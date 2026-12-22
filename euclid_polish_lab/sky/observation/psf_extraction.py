"""Named sets of the choices that decide what an extracted ePSF looks like.

``legacy``
    No smoothing, and every cutout divided by its own sum. The NISP kernels gain a checkerboard of a fifth of
    their peak in 10 iterations and are 6 to 9% narrower than held-out stars, and the cutouts leave a flat
    pedestal.
``corrected``
    NISP is smoothed with the 5x5 ``quadratic`` kernel of photutils, which brings the ripple below 1% of
    the peak and the width to 0.98 to 1.00 of held-out stars. VIS is not smoothed: its kernel is already
    right, and ``quadratic`` would make it 15% too wide. Every star gets a local sky, and its neighbors are
    masked.

    Take the wings as measured. In a region of 1200 stars between VIS 18 and 19 the light beyond 5.5 and 10
    arcsec is 0.82 to 1.03 times that of the halo law, once the kernel has the level of the law in the sky
    annulus (``LocalBackground.with_annulus_level``). With 100 to 400 stars the wings are noisier. The stack
    of the same stars, without any kernel, says that the NISP law is 20 to 33% too bright between 3 and 5.5
    arcsec. ``psf_wings="halo_matched"`` fits that law, so it takes real light from these kernels: 0.52 to
    0.58 of the law is left beyond 10 arcsec in NISP.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation.far_field import far_field_flux, load_far_field_params
from euclid_polish_lab.psf.local_background import LocalBackground

#: Radius in arcsec of the flux aperture, the smallest radius of the measured halo law.
_APERTURE_ARCSEC = 3.0


def star_background(band: str) -> LocalBackground:
    """The local background of the star cutouts of a band, with the wings measured on bright stars.

    Raises
    ------
    ValueError
        If no wings were measured in ``band``.
    """
    params = load_far_field_params()
    if band not in params.bands:
        raise ValueError(f"no halo law for band {band!r}")
    law = params.bands[band]
    beyond = far_field_flux(law, params, _APERTURE_ARCSEC - 0.01, _APERTURE_ARCSEC + 0.01)
    return LocalBackground(law=law, law_pixel_arcsec=params.pixel_scale_arcsec, light_beyond_aperture=beyond,
                           aperture_arcsec=_APERTURE_ARCSEC)


@dataclass(frozen=True)
class ExtractionRecipe:
    """Smoothing and background of an extraction, by band.

    Parameters
    ----------
    smoothing : mapping of str to (str or None)
        ``smoothing_kernel`` of :class:`~euclid_polish_lab.psf.psf_extractor.PSFExtractionConfig` of every
        band.
    local_background : bool
        Subtract a local sky and mask neighbors (:func:`star_background`).
    """

    smoothing: Mapping[str, str | None]
    local_background: bool

    def settings(self, band: str) -> dict[str, Any]:
        """The keywords of ``PSFExtractionConfig`` that this recipe sets for ``band``."""
        return {"smoothing_kernel": self.smoothing[band],
                "local_background": star_background(band) if self.local_background else None}

    def record(self, bands: list[str]) -> dict[str, Any]:
        """Every value of the recipe for ``bands`` in a form that JSON gives back unchanged."""
        values = {}
        for band in bands:
            background = asdict(star_background(band)) if self.local_background else None
            values[band] = {"smoothing_kernel": self.smoothing[band],
                            "local_background": _as_json(background)}
        return values


def _as_json(value: Any) -> Any:
    """``value`` with lists in place of tuples."""
    if isinstance(value, dict):
        return {key: _as_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_as_json(item) for item in value]
    return value


LEGACY = "legacy"
CORRECTED = "corrected"

EXTRACTION_RECIPES: Mapping[str, ExtractionRecipe] = MappingProxyType({
    LEGACY: ExtractionRecipe({band.name: None for band in EUCLID.bands}, local_background=False),
    CORRECTED: ExtractionRecipe(
        {"VIS": None, "Y_E": "quadratic", "J_E": "quadratic", "H_E": "quadratic"}, local_background=True),
})

__all__ = ["CORRECTED", "EXTRACTION_RECIPES", "LEGACY", "ExtractionRecipe", "star_background"]
