"""Every extension of a file, described from its header."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.provenance.fits import read_stamp_cards
from euclid_polish.web.helpers.fits_inspect.bands import band_groups, band_list, band_of_2d
from euclid_polish.web.helpers.fits_inspect.opening import (
    PrimaryHeader,
    gzip_primary_header,
    hdu_at,
    is_image,
    is_table,
    large_gzip,
    open_fits,
)
from euclid_polish.web.helpers.fits_inspect.planes import (
    MAX_DECOMPRESS_BYTES,
    image_dtype,
    image_shape,
    plane_axes,
    plane_count,
)
from euclid_polish.web.helpers.fits_inspect.sky_grid import celestial_wcs, wcs_summary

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
    out = []
    try:
        columns = hdu.columns
    except (KeyError, ValueError, AttributeError):
        return out
    for column in columns:
        fmt = str(column.format)
        out.append({
            "name": str(column.name), "format": fmt,
            "unit": str(column.unit) if column.unit else None,
            "dim": str(column.dim) if column.dim else None,
            "null": column.null if isinstance(column.null, (int, float, str)) else None,
        })
    return out


def stamp_of(header: fits.Header) -> dict[str, Any] | None:
    try:
        stamp = read_stamp_cards(header)
    except (ValueError, TypeError, KeyError):
        return None
    return stamp.to_dict() if stamp is not None else None


def hdu_summary(hdu: Any, index: int, primary: fits.Header | None, *,
                cards: bool = False) -> dict[str, Any]:
    """One HDU from its header (no pixels): see the module docstring."""
    header = hdu.header
    name = str(hdu.name or f"HDU{index}")
    out: dict[str, Any] = {
        "hdu_index": index, "index": index, "name": name,
        "ver": int(getattr(hdu, "ver", 1) or 1),
        "kind": getattr(hdu, "kind_name", type(hdu).__name__),
        "type": "other", "shape": None, "dtype": None, "ndim": 0, "planes": 0,
        "plane_axes": [], "bunit": _bunit(header, primary), "wcs": None,
        "bands": None, "bands_assumed": False, "band": None,
        "compressed": isinstance(hdu, fits.CompImageHDU), "size_bytes": 0,
        "viewable": False, "reason": None,
    }
    if is_image(hdu):
        shape = image_shape(hdu)
        dtype = image_dtype(header)
        out.update(shape=list(shape) if shape else None, dtype=dtype, ndim=len(shape))
        if shape and dtype:
            out["size_bytes"] = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        bscale, bzero = header.get("BSCALE"), header.get("BZERO")
        if bscale not in (None, 1, 1.0) or bzero not in (None, 0, 0.0):
            out["scaling"] = {"bscale": float(bscale or 1.0), "bzero": float(bzero or 0.0)}
        if not shape:
            out["type"] = "empty"
            out["reason"] = "no data"
        elif len(shape) == 1:
            out["type"] = "vector"
            out["reason"] = "1-D data: shown as a plot"
        else:
            out["type"] = "image"
            planes = plane_count(shape)
            out.update(planes=planes, plane_axes=list(plane_axes(shape)), viewable=True)
            ny, nx = shape[-2], shape[-1]
            wcs, constructed = celestial_wcs(header, (ny, nx), primary)
            if wcs is not None:
                out["wcs"] = wcs_summary(wcs, ny, nx, constructed)
            if len(shape) == 3:
                bands, assumed = band_list(header, primary, shape[0])
                out.update(bands=bands, bands_assumed=assumed)
            elif len(shape) == 2:
                out["band"] = band_of_2d(header, name)
            if out["compressed"] and out["size_bytes"] // max(planes, 1) > MAX_DECOMPRESS_BYTES:
                out.update(viewable=False, reason="compressed plane too large to decompress for display")
    elif is_table(hdu):
        out["type"] = "table"
        out["columns"] = table_columns(hdu)
        out["nrows"] = int(header.get("NAXIS2", 0) or 0)
        out["ncols"] = len(out["columns"])
        out["size_bytes"] = int(header.get("NAXIS1", 0) or 0) * out["nrows"]
        out["viewable"] = True
    if cards:
        out["cards"] = header_cards(header)
    return out


def file_summary(path: str, *, cards: bool = False) -> dict[str, Any]:
    """Every HDU's header summary + band groups + provenance stamp."""
    if large_gzip(path):
        primary = gzip_primary_header(path)
        row = hdu_summary(PrimaryHeader(primary), 0, None, cards=cards)
        rows = [row]
        return {"hdus": rows, "band_groups": band_groups(rows),
                "scan_truncated": bool(primary.get("EXTEND", False)), "stamp": stamp_of(primary)}
    hdus: list[dict[str, Any]] = []
    truncated = False
    with open_fits(path) as hdul:
        primary_hdu = hdu_at(hdul, 0)
        primary = primary_hdu.header
        index = 0
        while True:
            if index >= MAX_HDUS:
                truncated = True
                break
            try:
                hdu = hdul[index]
            except IndexError:
                break
            except (OSError, ValueError) as exc:
                hdus.append({"hdu_index": index, "index": index, "name": f"HDU{index}",
                             "kind": "unreadable", "type": "other", "viewable": False,
                             "reason": str(exc), "shape": None, "dtype": None})
                truncated = True
                break
            hdus.append(hdu_summary(hdu, index, primary if index else None, cards=cards))
            index += 1
    return {"hdus": hdus, "band_groups": band_groups(hdus), "scan_truncated": truncated,
            "stamp": stamp_of(primary)}
