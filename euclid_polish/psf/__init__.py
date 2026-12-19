"""PSF kernels: reading, measuring, resampling and drawing them.

* :class:`PSF` is one kernel with its pixel scale.
* :class:`PSFSet` is an ensemble of kernels for one band, for example one per region of the field.
* :class:`PSFModel` gives the forward model one kernel per band for each scene. :func:`as_psf_model` makes
  one from a PSF, a file, a dict of those per band, or a function.

``ePSF`` in this package means an effective PSF, with the pixel response included, measured from stars.
"""

from euclid_polish.psf.core import (
    DEFAULT_HR_PIXEL_SCALE,
    PSF,
)
from euclid_polish.psf.measurements import (
    estimate_fwhm_pixels_1d,
    flux_centroid,
    fwhm_pixels_area_equivalent,
    fwhm_pixels_radial,
    peak_offset_from_centre,
    radial_profile,
)
from euclid_polish.psf.model import CallablePSF, ElasticWarp, EnsemblePSF, PSFModel, as_psf_model
from euclid_polish.psf.psf_set import PSFSample, PSFSet

__all__ = [
    "PSF",
    "PSFSet",
    "PSFSample",
    "PSFModel",
    "EnsemblePSF",
    "ElasticWarp",
    "CallablePSF",
    "as_psf_model",
    "DEFAULT_HR_PIXEL_SCALE",
    "estimate_fwhm_pixels_1d",
    "fwhm_pixels_radial",
    "fwhm_pixels_area_equivalent",
    "flux_centroid",
    "peak_offset_from_centre",
    "radial_profile",
]
