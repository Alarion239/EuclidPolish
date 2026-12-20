"""One 2-D plane of an image, binned for display."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.web.helpers.fits_inspect.opening import (
    InspectError,
    gzip_primary_header,
    hdu_at,
    is_gzip,
    is_image,
    large_gzip,
    open_fits,
)

#: Auto-bin a plane whose longer side exceeds this for display.
MAX_VIEW_SIDE = 2048
#: Never serve a plane whose longer side exceeds this (the bin grows).
MAX_OUTPUT_SIDE = 4096
#: Block-mean binning reads the whole plane; above this many source pixels a
#: strided sample is served instead (reads ~1/bin² of a memory-mapped file).
BLOCK_MEAN_MAX_PIXELS = 4096 * 4096
#: A gzip-compressed file or tile-compressed HDU must be decompressed to read
#: a plane: refuse planes larger than this (download the file instead).
MAX_DECOMPRESS_BYTES = 512 * 2**20
#: The viewer offers at most this many planes of one HDU.
MAX_PLANES = 10_000
_BITPIX_DTYPE = {8: "uint8", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def image_shape(hdu: Any) -> tuple[int, ...]:
    try:
        return tuple(int(n) for n in (hdu.shape or ()))
    except (TypeError, ValueError, KeyError):
        return ()


def image_dtype(header: fits.Header) -> str | None:
    return _BITPIX_DTYPE.get(int(header.get("BITPIX", 0) or 0))


def plane_axes(shape: tuple[int, ...]) -> tuple[int, ...]:
    return shape[:-2] if len(shape) >= 2 else ()


def plane_count(shape: tuple[int, ...]) -> int:
    """How many 2-D planes an image of numpy ``shape`` holds (0 below 2-D)."""
    if len(shape) < 2:
        return 0
    return int(np.prod(plane_axes(shape), dtype=np.int64)) if len(shape) > 2 else 1


def plane_index(shape: tuple[int, ...], plane: int) -> tuple[int, ...]:
    """The leading (numpy-order) index of plane ``plane``."""
    axes = plane_axes(shape)
    if not axes:
        return ()
    return tuple(int(i) for i in np.unravel_index(int(plane), axes))


def plane_label(shape: tuple[int, ...], plane: int, bands: list[str] | None = None) -> str:
    """``"VIS"`` (a band plane), ``"plane 3"`` (3-D), ``"[1, 2]"`` (N-D)."""
    index = plane_index(shape, plane)
    if not index:
        return "image"
    if len(index) == 1:
        if bands and index[0] < len(bands):
            return bands[index[0]]
        return f"plane {index[0]}"
    return "[" + ", ".join(str(i) for i in index) + "]"


@dataclass
class Plane:
    """One served 2-D plane (row 0 = FITS y = 1) and how it maps to the source."""

    data: np.ndarray
    bin: int
    offset: float
    method: str                       # "none" | "mean" | "stride"
    full_shape: tuple[int, int]
    shape: tuple[int, ...]            # the HDU's numpy shape
    index: tuple[int, ...]            # leading index of this plane
    header: fits.Header
    primary: fits.Header | None
    name: str


def physical(raw: np.ndarray, header: fits.Header) -> np.ndarray:
    """``raw · BSCALE + BZERO`` as float32 with ``BLANK`` → NaN."""
    arr = np.asarray(raw)
    out = arr.astype(np.float32)
    bscale = float(header.get("BSCALE", 1.0) or 1.0)
    bzero = float(header.get("BZERO", 0.0) or 0.0)
    if bscale != 1.0 or bzero != 0.0:
        out = (arr.astype(np.float64) * bscale + bzero).astype(np.float32)
    blank = header.get("BLANK")
    if blank is not None and arr.dtype.kind in "iu":
        out[arr == blank] = np.nan
    return out


def choose_bin(ny: int, nx: int, requested: int | None, max_side: int) -> int:
    """The bin: ``requested`` (≥ 1) or the smallest one fitting ``max_side``,
    never below what :data:`MAX_OUTPUT_SIDE` needs."""
    need = max(1, math.ceil(max(ny, nx) / max(1, MAX_OUTPUT_SIDE)))
    auto = max(1, math.ceil(max(ny, nx) / max(1, max_side)))
    chosen = int(requested) if requested and requested > 0 else auto
    return max(chosen, need)


def read_plane(path: str, hdu_index: int, plane: int = 0, *, bin: int | None = None,
               max_side: int | None = None, sample: bool = False) -> Plane:
    """Plane ``plane`` of image HDU ``hdu_index``, binned for display.

    ``max_side`` (default :data:`MAX_VIEW_SIDE`) sets the auto bin;
    ``sample=True`` always uses a strided sample when binning (unbiased pixel
    statistics). 404 no such HDU/plane, 413 compressed plane too large, 415
    not an image (or 1-D).
    """
    max_side = MAX_VIEW_SIDE if max_side is None else max_side
    if large_gzip(path):
        _check_large_gzip_plane(path, hdu_index)
    with open_fits(path) as hdul:
        primary = hdul[0].header if hdu_index else None
        hdu = hdu_at(hdul, hdu_index)
        if not is_image(hdu):
            raise InspectError(415, f"HDU {hdu_index} is not an image")
        shape = image_shape(hdu)
        if len(shape) < 2:
            raise InspectError(415, f"HDU {hdu_index} has no 2-D image data (shape {list(shape)})")
        n_planes = plane_count(shape)
        if plane < 0 or plane >= n_planes:
            raise InspectError(404, f"plane {plane} is outside 0…{n_planes - 1}")
        ny, nx = shape[-2], shape[-1]
        header = hdu.header
        dtype = image_dtype(header) or ">f4"
        plane_bytes = ny * nx * np.dtype(dtype).itemsize
        tile_compressed = isinstance(hdu, fits.CompImageHDU)
        if (tile_compressed or is_gzip(path)) and plane_bytes > MAX_DECOMPRESS_BYTES:
            raise InspectError(413, (
                f"this plane is {plane_bytes / 2**20:.0f} MB compressed data — too large to "
                "decompress for display; download the file instead"))
        index = plane_index(shape, plane)
        factor = choose_bin(ny, nx, bin, max_side)
        try:
            source = hdu.section if tile_compressed else hdu.data
            if source is None:
                raise InspectError(404, f"HDU {hdu_index} has no data")
            if factor == 1:
                raw = np.asarray(source[index + (slice(None), slice(None))])
                data, offset, method = physical(raw, header), 0.0, "none"
            elif ny * nx <= BLOCK_MEAN_MAX_PIXELS and not sample:
                hc, wc = (ny // factor) * factor, (nx // factor) * factor
                raw = np.asarray(source[index + (slice(0, hc), slice(0, wc))])
                phys = physical(raw, header).reshape(hc // factor, factor, wc // factor, factor)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    data = np.nanmean(phys, axis=(1, 3)).astype(np.float32)
                offset, method = (factor - 1) / 2.0, "mean"
            else:
                start = factor // 2
                raw = np.asarray(source[index + (slice(start, None, factor), slice(start, None, factor))])
                data, offset, method = physical(raw, header), float(start), "stride"
        except InspectError:
            raise
        except (OSError, ValueError, TypeError, MemoryError) as exc:
            raise InspectError(422, f"cannot read HDU {hdu_index}: {exc}") from exc
        return Plane(
            data=np.ascontiguousarray(data, dtype=np.float32), bin=factor, offset=offset,
            method=method, full_shape=(ny, nx), shape=shape, index=index,
            header=header.copy(), primary=primary.copy() if primary is not None else None,
            name=str(hdu.name or f"HDU{hdu_index}"),
        )


def _check_large_gzip_plane(path: str, hdu_index: int) -> None:
    """Refuse (413) what a large gzip file cannot serve cheaply, from its
    primary header alone: extensions, and planes over the decompress limit."""
    if hdu_index != 0:
        raise InspectError(413, "extensions of a gzip file this large are not scanned; "
                                "download the file instead")
    header = gzip_primary_header(path)
    naxis = int(header.get("NAXIS", 0) or 0)
    if naxis >= 2:
        item = np.dtype(image_dtype(header) or ">f4").itemsize
        plane_bytes = int(header.get("NAXIS1", 0)) * int(header.get("NAXIS2", 0)) * item
        if plane_bytes > MAX_DECOMPRESS_BYTES:
            raise InspectError(413, (
                f"this plane is {plane_bytes / 2**20:.0f} MB compressed data — too large to "
                "decompress for display; download the file instead"))
