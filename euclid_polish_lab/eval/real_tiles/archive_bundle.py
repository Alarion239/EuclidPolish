"""Writing the file of one archive field, and checking one that is there."""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyError

from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.fits_values import ImageHdu, image_hdu, number, pixels
from euclid_polish_lab.eval.real_tiles.archive_crops import BandImage, GridOffsets, tile_sky
from euclid_polish_lab.eval.real_tiles.archive_manifest import BAND_NAMES, TILE_SIZE
from euclid_polish_lab.eval.real_tiles.archive_plan import WCS_TOLERANCE_PIXELS
from euclid_polish_lab.io.atomic import temporary_sibling

__all__ = ["check_field_bundle", "field_bundle_path", "write_field_bundle"]

_MANIFEST_CARDS = (
    "BUNIT", "MAGZERO", "FILTER", "INSTRUME", "RADESYS", "EQUINOX",
    "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2",
    "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
    "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CDELT1", "CDELT2",
    "SRCNX", "SRCNY", "CROPX0", "CROPY0",
)
#: Card of the primary header -> key of the sample in the manifest.
_IDENTITY_CARDS = {
    "SAMPLEID": "sample_id", "SRC_ID": "source_sample_id", "PARENT": "parent_id", "Q1FIELD": "field",
    "RELEASE": "source_release", "SRCPLAN": "source_plan_fingerprint", "PLANHASH": "plan_fingerprint",
}


def field_bundle_path(output_dir: str | os.PathLike[str], sample_id: int) -> Path:
    """The file of one archive field."""
    return Path(output_dir) / "cutouts" / f"field_{int(sample_id):04d}.fits"


def _primary_header(sample: Mapping[str, Any]) -> fits.Header:
    header = fits.Header()
    header["SAMPLEID"] = (int(sample["sample_id"]), "Archive-field sample id")
    header["FIELD_ID"] = (int(sample["sample_id"]), "Alias of SAMPLEID")
    header["SRC_ID"] = (int(sample["source_sample_id"]), "Source VIS sample id")
    header["PARENT"] = (str(sample["parent_id"]), "Independent VIS parent id")
    header["Q1FIELD"] = (str(sample["field"]), "Euclid Q1 deep field")
    header["ANCHOR"] = (str(sample["anchor_id"]), "Source k-means anchor id")
    header["POSINDEX"] = (int(sample["position_index"]), "Position within parent")
    header["POSNAME"] = (str(sample["position_name"]), "Position pattern name")
    header["RA"] = (float(sample["ra"]), "ICRS right ascension (deg)")
    header["DEC"] = (float(sample["dec"]), "ICRS declination (deg)")
    header["RELEASE"] = (str(sample["source_release"]), "Archive release_name")
    header["SRCPLAN"] = str(sample["source_plan_fingerprint"])
    header["PLANHASH"] = str(sample["plan_fingerprint"])
    return header


def write_field_bundle(
    target: Path, sample: Mapping[str, Any], crops: Mapping[str, BandImage],
) -> dict[str, Any]:
    """Write one archive field, which replaces ``target`` only after it was read back and checked.

    Parameters
    ----------
    target : Path
        File to write.
    sample : mapping
        The sample of the manifest.
    crops : mapping
        The tile of each band.

    Returns
    -------
    dict
        As :func:`check_field_bundle`.
    """
    hdul = fits.HDUList([fits.PrimaryHDU(header=_primary_header(sample))])
    for band_name in BAND_NAMES:
        crop = crops[band_name]
        hdul.append(fits.ImageHDU(data=crop.data, header=crop.header, name=band_name))
    with temporary_sibling(target) as temporary:
        hdul.writeto(temporary, overwrite=True, output_verify="exception", checksum=True)
        check_field_bundle(temporary, sample)
        os.replace(temporary, target)
    return check_field_bundle(target, sample)


def check_field_bundle(path: Path, sample: Mapping[str, Any]) -> dict[str, Any]:
    """Check that a file is the archive field of ``sample`` with four aligned bands.

    Returns
    -------
    dict
        What the manifest records of the file: ``bands`` and ``bundle_sha256``.

    Raises
    ------
    ValueError
        If it is not; the text says why.
    """
    try:
        with fits.open(path, memmap=False) as hdul:
            hdul.verify("exception")
            _check_layout(hdul)
            _check_identity(image_hdu(hdul).header, sample)
            bands: dict[str, Any] = {}
            sky = tile_sky(image_hdu(hdul, "VIS").header)
            for band_name in BAND_NAMES:
                hdu = image_hdu(hdul, band_name)
                _check_image(hdul, band_name)
                residual = GridOffsets.of(hdu.header, sky).residual()
                if residual > WCS_TOLERANCE_PIXELS:
                    raise ValueError(
                        f"{band_name} output WCS differs from VIS by {residual:.6g}px"
                    )
                bands[band_name] = _band_record(hdu, sample["archive_parents"][band_name])
    except (OSError, KeyError, TypeError, ValueError, VerifyError) as exc:
        raise ValueError(f"Invalid archive-field bundle {path}: {exc}") from exc
    return {"bands": bands, "bundle_sha256": file_sha256(path)}


def _check_layout(hdul: fits.HDUList) -> None:
    if len(hdul) != len(BAND_NAMES) + 1:
        raise ValueError("expected one primary plus four image HDUs")
    if image_hdu(hdul).data is not None:
        raise ValueError("primary HDU must be dataless")
    if [image_hdu(hdul, place).name for place in range(1, len(hdul))] != list(BAND_NAMES):
        raise ValueError(f"image HDUs must be ordered as {list(BAND_NAMES)!r}")


def _check_identity(primary: fits.Header, sample: Mapping[str, Any]) -> None:
    for card, key in _IDENTITY_CARDS.items():
        if str(primary.get(card)) != str(sample[key]):
            raise ValueError(f"{card} disagrees with the acquisition plan")
    for card, key in (("RA", "ra"), ("DEC", "dec")):
        if not math.isclose(number(primary, card), float(sample[key]), abs_tol=1e-8):
            raise ValueError(f"{card} disagrees with the acquisition plan")


def _check_image(hdul: fits.HDUList, band_name: str) -> None:
    hdu = image_hdu(hdul, band_name)
    if hdu.data is None or hdu.data.shape != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"{band_name} does not have a {TILE_SIZE}x{TILE_SIZE} image")
    if not np.all(np.isfinite(pixels(hdul, band_name))):
        raise ValueError(f"{band_name} contains non-finite pixels")
    if not math.isfinite(number(hdu.header, "MAGZERO")):
        raise ValueError(f"{band_name} has no finite MAGZERO")


def _json_value(value: Any) -> str | int | float | bool:
    """A card value as one of the types of JSON; NumPy numbers are none."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def _band_record(hdu: ImageHdu, parent: Mapping[str, Any]) -> dict[str, Any]:
    """What the manifest records of one band."""
    header = hdu.header
    text = header.tostring(sep="\n", endcard=True, padding=False)
    return {
        "shape": [TILE_SIZE, TILE_SIZE],
        "source_shape": [int(number(header, "SRCNY")), int(number(header, "SRCNX"))],
        "crop_origin_xy": [int(number(header, "CROPX0")), int(number(header, "CROPY0"))],
        "header": {card: _json_value(header[card]) for card in _MANIFEST_CARDS if card in header},
        "header_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "archive_parent_id": str(parent["parent_id"]),
        "archive_parent_oid": str(parent["mosaic_product_oid"]),
    }
