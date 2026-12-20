"""Read Euclid archive cutouts into an :class:`~euclid_polish.image.core.Image`.

The archive serves one file per band in ADU/s, calibrated by its ``MAGZERO``
card. Models work in electrons summed over the exposure stack, so the
conversion happens here, once.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image.core import Image, Role
from euclid_polish.image.wcs import FitsWCS
from euclid_polish.photometry import adu_per_s_to_electrons, header_magzero

__all__ = ["read_euclid_cutouts"]


def read_euclid_cutouts(
    files: Mapping[str, str | os.PathLike | fits.HDUList], *,
    bands: Sequence[str] | None = None,
    pixel_scale_arcsec: float | None = None,
) -> Image:
    """Stack per-band archive cutouts into one image in electrons.

    Parameters
    ----------
    files : mapping of str to path or astropy.io.fits.HDUList
        Band name (``"VIS"``, ``"Y_E"``, ``"J_E"``, ``"H_E"``) to its cutout in
        ADU/s. The first 2-D image of each file is used, and its header must
        have ``MAGZERO``.
    bands : sequence of str, optional
        Bands to read and their order. Default: every band in ``files``, in
        Euclid's order.
    pixel_scale_arcsec : float, optional
        Pixel side in arcsec, for files without a WCS. Default: the WCS.

    Returns
    -------
    Image, shape (H, W, C), float32, electrons over the stack
        Role ``REAL``, with the WCS of the first band that has one.
        ``metadata["magzero"]`` keeps the zeropoint of each band. Pixels that
        are NaN in a file stay NaN: they mean "no data", and the caller decides
        what to put there.

    Raises
    ------
    ValueError
        If a band is missing or unknown, a file is not a FITS file, has no 2-D
        image or no ``MAGZERO`` or is already in electrons, the shapes or WCS
        of the bands disagree, or the pixel scale is unknown.

    Examples
    --------
    >>> image = read_euclid_cutouts({"VIS": "vis.fits", "Y_E": "y.fits"})  # doctest: +SKIP
    """
    known = [band.name for band in Config.BANDS]
    unknown = [name for name in files if name not in known]
    if unknown:
        raise ValueError(f"unknown band {', '.join(unknown)}; Euclid has {', '.join(known)}")
    names = tuple(bands) if bands is not None else tuple(n for n in known if n in files)
    missing = [name for name in names if name not in files]
    if missing:
        raise ValueError(f"no file for band {', '.join(missing)}; got {', '.join(files) or 'none'}")

    planes: dict[str, np.ndarray] = {}
    wcs_by_band: dict[str, FitsWCS] = {}
    magzeros: dict[str, float] = {}
    for name in names:
        data, header = _first_image(files[name], source=f"{name} cutout")
        magzeros[name] = header_magzero(header, source=f"{name} cutout")
        planes[name] = adu_per_s_to_electrons(data, magzeros[name], Config.get_band(name))
        wcs_by_band[name] = FitsWCS.from_header(header)
    return Image.from_planes(
        planes, wcs_by_band, pixel_scale_arcsec=pixel_scale_arcsec,
        role=Role.REAL, is_clean=False, metadata={"magzero": magzeros})


def _first_image(source_file: str | os.PathLike | fits.HDUList, *,
                 source: str) -> tuple[np.ndarray, fits.Header]:
    """Pixels and header of the first 2-D image in a file."""
    if not isinstance(source_file, fits.HDUList):
        source = f"{source} {os.fspath(source_file)}"
        try:
            hdul = fits.open(source_file, memmap=False)
        except OSError as error:
            if error.errno is not None:             # no such file, no permission: the path is in the message
                raise
            raise ValueError(f"{source} is not a FITS file: {error}") from error
        with hdul:
            return _first_image(hdul, source=source)
    for hdu in source_file:
        if (isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU))
                and hdu.data is not None and hdu.data.ndim == 2):
            break
    else:
        raise ValueError(f"{source} has no 2-D image")
    # Stacks written from archive cutouts keep MAGZERO although they are converted.
    if str(hdu.header.get("BUNIT", "")).strip().lower() in ("electron", "electrons"):
        raise ValueError(f"{source} is already in electrons; read it with Image.from_fits")
    return np.asarray(hdu.data, dtype=np.float32), hdu.header
