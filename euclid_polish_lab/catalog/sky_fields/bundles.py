"""One FITS file per position: an empty primary HDU that names the position, and one image per band."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.io.fits_values import image_hdu
from euclid_polish_lab.catalog.sky_fields.parent_cutout import cutout_side_arcsec
from euclid_polish_lab.io.atomic import temporary_sibling

__all__ = ["SkyPosition", "bundle_path", "write_bundle"]


@dataclass(frozen=True)
class SkyPosition:
    """A numbered position in degrees."""

    id: int
    ra: float
    dec: float


def bundle_path(output_dir: str, position_id: int) -> str:
    """The file of one position."""
    return os.path.join(output_dir, Config.EuclidSky.CUTOUTS_SUBDIR, f"sky_{position_id:04d}.fits")


def _primary_header(position: SkyPosition, vis_pixels: int, parent: Mapping[str, Any] | None) -> fits.Header:
    header = fits.Header()
    header["POS_ID"] = (int(position.id), "Sky position id (matches sky_positions.csv)")
    header["RA"] = (float(position.ra), "ICRS right ascension (deg)")
    header["DEC"] = (float(position.dec), "ICRS declination (deg)")
    header["VIS_PIX"] = (int(vis_pixels), "Cutout side in VIS pixels (0.10\"/pix)")
    header["ARCSEC"] = (float(cutout_side_arcsec(vis_pixels)), "Cutout side on sky (arcsec)")
    if parent is not None:
        header["TILEIDX"] = (str(parent["tile_index"]), "Parent mosaic tile")
        header["PARENT"] = (str(parent["parent_id"]), "Sampling parent id")
        header["RELEASE"] = (str(parent["release_name"]), "Archive release_name")
        header["HIERARCH MOSAIC_PRODUCT_OID"] = (
            str(parent["mosaic_product_oid"]), "Parent archive product OID")
        header["PRODTYPE"] = (str(parent["product_type"]), "Archive product type")
    return header


def write_bundle(
    target: str, position: SkyPosition, *, vis_pixels: int, band_files: Mapping[str, str],
    parent: Mapping[str, Any] | None = None,
) -> None:
    """Combine one downloaded file per band into ``target``, which appears only when it is complete.

    Parameters
    ----------
    target : str
        File to write.
    position : SkyPosition
        Number and center of the cutout.
    vis_pixels : int
        Side of the cutout in VIS pixels.
    band_files : mapping
        Downloaded file of each band, in the order of the images. Each image is named after its band.
    parent : mapping, optional
        The mosaic that the cutout was taken from.
    """
    hdul = fits.HDUList([fits.PrimaryHDU(header=_primary_header(position, vis_pixels, parent))])
    for band_name, path in band_files.items():
        with fits.open(path, memmap=False) as downloaded:
            hdu = image_hdu(downloaded)
            data, header = np.asarray(hdu.data), hdu.header.copy(strip=True)
        header["EXTNAME"] = band_name
        hdul.append(fits.ImageHDU(data=data, header=header, name=band_name))
    with temporary_sibling(target) as temporary:
        hdul.writeto(temporary, overwrite=True, output_verify="exception")
        with fits.open(temporary, memmap=True) as written:
            written.verify("exception")
        os.replace(temporary, target)
