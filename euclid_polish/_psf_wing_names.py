"""The names of the wings that measured PSF kernels can have.

:mod:`euclid_polish.sky.observation.psf_wings` says what they mean. This module imports nothing, so that the
training settings can name the wings without loading the PSFs, and every layer may import it.
"""

AS_MEASURED = "as_measured"
HALO_MATCHED = "halo_matched"

#: What a setting or a flag may name. ``as_measured`` leaves the kernels as they are in the files.
PSF_WINGS = (AS_MEASURED, HALO_MATCHED)
