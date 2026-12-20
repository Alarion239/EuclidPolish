"""Images and header values of FITS files, checked to be what a caller computes with."""

from __future__ import annotations

import numpy as np
from astropy.io import fits

ImageHdu = fits.PrimaryHDU | fits.ImageHDU | fits.CompImageHDU


def image_hdu(hdul: fits.HDUList, hdu: int | str = 0) -> ImageHdu:
    """One extension of an open file; :class:`ValueError` when it is not an image."""
    found = hdul[hdu]
    if not isinstance(found, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        raise ValueError(f"extension {hdu!r} is not an image")
    return found


def images(hdul: fits.HDUList) -> list[tuple[np.ndarray, fits.Header]]:
    """``(pixels in the file's own type, header)`` of every image extension that has pixels, in file order."""
    return [(np.asarray(hdu.data), hdu.header) for hdu in hdul
            if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) and hdu.data is not None]


def pixels(hdul: fits.HDUList, hdu: int | str = 0) -> np.ndarray:
    """The pixels of one extension in the file's own type; :class:`ValueError` when it has none."""
    data = image_hdu(hdul, hdu).data
    if data is None:
        raise ValueError(f"extension {hdu!r} of {hdul.filename()} has no pixels")
    return np.asarray(data)


def read_image(path: str, hdu: int | str = 0) -> tuple[np.ndarray, fits.Header]:
    """``(pixels as float32, header)`` of one image extension, axes as in the file."""
    with fits.open(path, memmap=False) as hdul:
        return np.asarray(pixels(hdul, hdu), np.float32), image_hdu(hdul, hdu).header.copy()


def number(header: fits.Header, key: str, default: float | None = None) -> float:
    """The number under ``key``. A missing card gives ``default``, or :class:`KeyError` without one."""
    value = header.get(key, default)
    if value is None:
        raise KeyError(key)
    if not isinstance(value, (int, float, str)):
        raise ValueError(f"FITS card {key} holds {value!r}, not a number")
    return float(value)


def image_shape(header: fits.Header | None) -> tuple[int, int] | None:
    """``(rows, columns)`` of the image that a header describes, ``None`` when it describes none."""
    if header is None or number(header, "NAXIS", 0) < 2:
        return None
    return int(number(header, "NAXIS2")), int(number(header, "NAXIS1"))


__all__ = ["ImageHdu", "image_hdu", "image_shape", "images", "number", "pixels", "read_image"]
