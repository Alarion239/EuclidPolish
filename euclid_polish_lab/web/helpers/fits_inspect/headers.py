"""Every extension of a file, described from its header."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.io.fits_values import number
from euclid_polish.provenance.fits import read_stamp_cards
from euclid_polish_lab.web.helpers.fits_inspect.bands import band_groups, band_list, band_of_2d
from euclid_polish_lab.web.helpers.fits_inspect.opening import (
    PrimaryHeader,
    gzip_primary_header,
    hdu_at,
    is_image,
    is_table,
    large_gzip,
    open_fits,
)
from euclid_polish_lab.web.helpers.fits_inspect.planes import (
    MAX_DECOMPRESS_BYTES,
    image_dtype,
    image_shape,
    plane_axes,
    plane_count,
)
from euclid_polish_lab.web.helpers.fits_inspect.sky_grid import celestial_wcs, wcs_summary

#: At most this many HDUs are listed.
MAX_HDUS = 2000
CARD_VALUE_MAX = 240


def _card_value(value: Any) -> str:
    text = "" if isinstance(value, fits.card.Undefined) else str(value)
    return text if len(text) <= CARD_VALUE_MAX else text[:CARD_VALUE_MAX - 1] + "…"


def header_cards(header: fits.Header) -> list[tuple[str, str, str]]:
    """``(keyword, value, comment)`` per card, values as display strings."""
    return [(str(card.keyword), _card_value(card.value), str(card.comment))
            for card in header.cards]


def _bunit(header: fits.Header, primary: fits.Header | None) -> str:
    value = header.get("BUNIT")
    if value in (None, "") and primary is not None:
        value = primary.get("BUNIT")
    return str(value or "").strip()


def table_columns(hdu: Any) -> list[dict[str, Any]]:
    """Name, format, unit, dimensions and null value of every column; none for unreadable definitions."""
    try:
        columns = hdu.columns
    except (KeyError, ValueError, AttributeError):
        return []
    return [{
        "name": str(column.name), "format": str(column.format),
        "unit": str(column.unit) if column.unit else None,
        "dim": str(column.dim) if column.dim else None,
        "null": column.null if isinstance(column.null, (int, float, str)) else None,
    } for column in columns]


def stamp_of(header: fits.Header) -> dict[str, Any] | None:
    """The provenance stamp of a primary header, ``None`` without one or when it is malformed."""
    try:
        stamp = read_stamp_cards(header)
    except (ValueError, TypeError, KeyError):
        return None
    return stamp.to_dict() if stamp is not None else None


def hdu_summary(hdu: Any, index: int, primary: fits.Header | None, *,
                cards: bool = False) -> dict[str, Any]:
    """One HDU from its header, without its pixels.

    Parameters
    ----------
    hdu : astropy HDU or PrimaryHeader
    index : int
        Its position in the file.
    primary : fits.Header or None
        The primary header, which the cards missing here are taken from; ``None`` for the primary itself.
    cards : bool
        Add every header card.
    """
    header = hdu.header
    summary: dict[str, Any] = {
        "hdu_index": index, "index": index, "name": str(hdu.name or f"HDU{index}"),
        "ver": int(getattr(hdu, "ver", 1) or 1),
        "kind": getattr(hdu, "kind_name", type(hdu).__name__),
        "type": "other", "shape": None, "dtype": None, "ndim": 0, "planes": 0,
        "plane_axes": [], "bunit": _bunit(header, primary), "wcs": None,
        "bands": None, "bands_assumed": False, "band": None,
        "compressed": isinstance(hdu, fits.CompImageHDU), "size_bytes": 0,
        "viewable": False, "reason": None,
    }
    if is_image(hdu):
        summary |= _image_size(hdu) | _scaling(header)
        if summary["ndim"] >= 2:
            summary |= _image_planes(summary, header, primary)
    elif is_table(hdu):
        columns = table_columns(hdu)
        rows = int(number(header, "NAXIS2", 0))
        summary |= {
            "type": "table", "columns": columns, "nrows": rows, "ncols": len(columns),
            "size_bytes": int(number(header, "NAXIS1", 0)) * rows, "viewable": True,
        }
    if cards:
        summary["cards"] = header_cards(header)
    return summary


def _image_size(hdu: Any) -> dict[str, Any]:
    """Shape, type and size of an image, and why it is not shown as one when it has no plane."""
    shape, dtype = image_shape(hdu), image_dtype(hdu.header)
    size: dict[str, Any] = {"shape": list(shape) or None, "dtype": dtype, "ndim": len(shape)}
    if shape and dtype:
        size["size_bytes"] = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    if not shape:
        return size | {"type": "empty", "reason": "no data"}
    if len(shape) == 1:
        return size | {"type": "vector", "reason": "1-D data: shown as a plot"}
    return size | {"type": "image"}


def _scaling(header: fits.Header) -> dict[str, Any]:
    scale, zero = number(header, "BSCALE", 1.0), number(header, "BZERO", 0.0)
    if scale == 1.0 and zero == 0.0:
        return {}
    return {"scaling": {"bscale": scale or 1.0, "bzero": zero}}


def _image_planes(
    summary: dict[str, Any], header: fits.Header, primary: fits.Header | None,
) -> dict[str, Any]:
    """The planes of an image, their bands and their place on the sky."""
    shape = tuple(summary["shape"])
    rows, columns = shape[-2:]
    planes = plane_count(shape)
    found: dict[str, Any] = {"planes": planes, "plane_axes": list(plane_axes(shape)), "viewable": True}
    wcs, constructed = celestial_wcs(header, (rows, columns), primary)
    if wcs is not None:
        found["wcs"] = wcs_summary(wcs, rows, columns, constructed)
    if len(shape) == 3:
        found["bands"], found["bands_assumed"] = band_list(header, primary, shape[0])
    elif len(shape) == 2:
        found["band"] = band_of_2d(header, summary["name"])
    if summary["compressed"] and summary["size_bytes"] // max(planes, 1) > MAX_DECOMPRESS_BYTES:
        found |= {"viewable": False, "reason": "compressed plane too large to decompress for display"}
    return found


def file_summary(path: str, *, cards: bool = False) -> dict[str, Any]:
    """Every HDU's header summary + band groups + provenance stamp."""
    if large_gzip(path):
        primary = gzip_primary_header(path)
        hdus = [hdu_summary(PrimaryHeader(primary), 0, None, cards=cards)]
        truncated = bool(primary.get("EXTEND", False))
    else:
        with open_fits(path) as hdul:
            primary = hdu_at(hdul, 0).header
            hdus, truncated = _every_hdu(hdul, primary, cards=cards)
    return {"hdus": hdus, "band_groups": band_groups(hdus), "scan_truncated": truncated,
            "stamp": stamp_of(primary)}


def _every_hdu(
    hdul: fits.HDUList, primary: fits.Header, *, cards: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """The summaries up to the first unreadable HDU, and whether the list stops before the end of the file."""
    hdus: list[dict[str, Any]] = []
    for index in range(MAX_HDUS):
        try:
            hdu = hdul[index]
        except IndexError:
            return hdus, False
        except (OSError, ValueError) as exc:
            hdus.append({"hdu_index": index, "index": index, "name": f"HDU{index}",
                         "kind": "unreadable", "type": "other", "viewable": False,
                         "reason": str(exc), "shape": None, "dtype": None})
            return hdus, True
        hdus.append(hdu_summary(hdu, index, primary if index else None, cards=cards))
    return hdus, True
