"""The image of a downloaded FITS file, whichever extension it is in, and its pixel facts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from euclid_polish.io import fits_values
from euclid_polish.io.archive_values import number_of, text_of

IMAGE_SUFFIXES = (".fits", ".fits.gz", ".fit", ".fit.gz")


def find_image(path: Path) -> tuple[np.ndarray, Any, Any, str]:
    """Read the first 2-D image HDU and its celestial WCS."""
    with fits.open(path, memmap=False) as hdul:
        primary_hdu = fits_values.image_hdu(hdul)
        primary_header = primary_hdu.header.copy()
        for raw_hdu in hdul:
            if not isinstance(raw_hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
                continue
            hdu = raw_hdu
            data = hdu.data
            if data is None or np.ndim(data) != 2:
                continue
            image = np.asarray(data, dtype=np.float32)
            headers = [hdu.header, primary_header] if hdu is not primary_hdu else [hdu.header]
            for header in headers:
                try:
                    wcs = WCS(header).celestial
                    if wcs.has_celestial:
                        return image, header.copy(), wcs, hdu.name or "PRIMARY"
                except Exception:  # noqa: BLE001 - archive headers vary by instrument
                    continue
    raise ValueError(f"no 2-D image with celestial WCS found in {path.name}")


def pixel_metadata(data: np.ndarray, wcs: Any, header: Any) -> dict[str, Any]:
    """Return compact product and pixel metadata for the viewer manifest."""
    try:
        scales = [float(abs(value) * 3600.0) for value in proj_plane_pixel_scales(wcs)[:2]]
    except Exception:  # noqa: BLE001 - some archive WCS headers omit a scale
        scales = []
    return {
        "shape": [int(value) for value in data.shape],
        "pixel_scale_arcsec": scales,
        "units": text_of(header.get("BUNIT")),
        "instrument": text_of(header.get("INSTRUME") or header.get("INSTRUMENT")),
        "detector": text_of(header.get("DETECTOR")),
        "filter": text_of(header.get("FILTER")),
        "pupil": text_of(header.get("PUPIL")),
        "exposure_s": number_of(header.get("EXPTIME") or header.get("EFFEXPTM")),
    }


def primary_image_header(source_header: Any, wcs: Any, product_name: str, history: str) -> Any:
    """Copy archive metadata into a WCS-correct primary image header.

    The source's linear-transform cards (CD / PC / CDELT / CROTA) are dropped
    before the new WCS is merged: ``wcs.to_header()`` writes PC + CDELT, and a
    stale CD matrix left beside it would take precedence and disagree."""
    header = source_header.copy()
    for key in ("XTENSION", "EXTNAME", "EXTVER", "PCOUNT", "GCOUNT", "THEAP"):
        header.pop(key, None)
    for key in [key for key in header if re.fullmatch(r"(CD|PC)\d_\d|CDELT\d|CROTA\d", key)]:
        del header[key]
    header.update(wcs.to_header(relax=True))
    header["SRCFILE"] = product_name[:68]
    header.add_history(history)
    return header


def has_signal(data: np.ndarray) -> bool:
    finite = data[np.isfinite(data)]
    return finite.size > 0 and bool(np.any(finite != 0))
