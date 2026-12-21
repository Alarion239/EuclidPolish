"""One 2-D plane of an image, binned for display."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.io import fits_values
from euclid_polish.io.fits_values import number
from euclid_polish_lab.web.helpers.fits_inspect.opening import (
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
    """The numpy shape of an image HDU, empty when its header gives none."""
    try:
        return tuple(int(n) for n in (hdu.shape or ()))
    except (TypeError, ValueError, KeyError):
        return ()


def image_dtype(header: fits.Header) -> str | None:
    """The numpy type of the stored pixels, ``None`` without ``BITPIX``."""
    return _BITPIX_DTYPE.get(int(number(header, "BITPIX", 0)))


def plane_axes(shape: tuple[int, ...]) -> tuple[int, ...]:
    """The leading axes, which count the planes."""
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
    scale = number(header, "BSCALE", 1.0) or 1.0
    zero = number(header, "BZERO", 0.0)
    if scale == 1.0 and zero == 0.0:
        out = raw.astype(np.float32)
    else:
        out = (raw.astype(np.float64) * scale + zero).astype(np.float32)
    if "BLANK" in header and raw.dtype.kind in "iu":
        out[raw == header["BLANK"]] = np.nan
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

    Served pixel ``j`` (0-based) is centered on source pixel ``bin·j + offset``.

    Parameters
    ----------
    path : str
    hdu_index, plane : int
    bin : int, optional
        Source pixels along one side of a served pixel; by default the smallest that fits ``max_side``.
    max_side : int, optional
        Longest side of the served plane, :data:`MAX_VIEW_SIDE` by default.
    sample : bool
        Take every ``bin``-th pixel, never a mean: the statistics of the pixels then stay unbiased.

    Raises
    ------
    InspectError
        404 without such an HDU or plane, 413 for a compressed plane that is too large, 415 for an HDU
        that is not an image or has one dimension, 422 for unreadable data.
    """
    if large_gzip(path):
        _check_large_gzip_plane(path, hdu_index)
    with open_fits(path) as hdul:
        primary = hdu_at(hdul, 0).header if hdu_index else None
        hdu = hdu_at(hdul, hdu_index)
        shape = _shape_with_planes(hdu, hdu_index)
        if not 0 <= plane < plane_count(shape):
            raise InspectError(404, f"plane {plane} is outside 0…{plane_count(shape) - 1}")
        rows, columns = shape[-2:]
        tiled = isinstance(hdu, fits.CompImageHDU)
        if tiled or is_gzip(path):
            _check_decompressed_size(hdu.header, rows, columns)
        index = plane_index(shape, plane)
        factor = choose_bin(rows, columns, bin, MAX_VIEW_SIDE if max_side is None else max_side)
        try:
            source = hdu.section if tiled else hdu.data
            if source is None:
                raise InspectError(404, f"HDU {hdu_index} has no data")
            data, offset, method = _binned(source, index, (rows, columns), hdu.header, factor, sample=sample)
        except (OSError, ValueError, TypeError, MemoryError) as exc:
            raise InspectError(422, f"cannot read HDU {hdu_index}: {exc}") from exc
        return Plane(
            data=np.ascontiguousarray(data, dtype=np.float32), bin=factor, offset=offset,
            method=method, full_shape=(rows, columns), shape=shape, index=index,
            header=hdu.header.copy(), primary=primary.copy() if primary is not None else None,
            name=str(hdu.name or f"HDU{hdu_index}"),
        )


def _shape_with_planes(hdu: Any, hdu_index: int) -> tuple[int, ...]:
    if not is_image(hdu):
        raise InspectError(415, f"HDU {hdu_index} is not an image")
    shape = image_shape(hdu)
    if len(shape) < 2:
        raise InspectError(415, f"HDU {hdu_index} has no 2-D image data (shape {list(shape)})")
    return shape


def _binned(
    source: Any, index: tuple[int, ...], shape: tuple[int, int], header: fits.Header, factor: int,
    *, sample: bool,
) -> tuple[np.ndarray, float, str]:
    """The plane at ``index``, the source pixel of its first pixel, and how it was binned."""
    rows, columns = shape
    if factor == 1:
        return physical(np.asarray(source[index + (slice(None), slice(None))]), header), 0.0, "none"
    if sample or rows * columns > BLOCK_MEAN_MAX_PIXELS:
        start = factor // 2
        step = slice(start, None, factor)
        return physical(np.asarray(source[index + (step, step)]), header), float(start), "stride"
    high, wide = rows // factor, columns // factor
    raw = np.asarray(source[index + (slice(0, high * factor), slice(0, wide * factor))])
    blocks = physical(raw, header).reshape(high, factor, wide, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(blocks, axis=(1, 3)).astype(np.float32)
    return mean, (factor - 1) / 2.0, "mean"


def _check_decompressed_size(header: fits.Header, rows: int, columns: int) -> None:
    plane_bytes = rows * columns * np.dtype(image_dtype(header) or ">f4").itemsize
    if plane_bytes > MAX_DECOMPRESS_BYTES:
        raise InspectError(413, (
            f"this plane is {plane_bytes / 2**20:.0f} MB compressed data — too large to "
            "decompress for display; download the file instead"))


def _check_large_gzip_plane(path: str, hdu_index: int) -> None:
    """Refuse (413) what a large gzip file cannot serve cheaply, from its
    primary header alone: extensions, and planes over the decompress limit."""
    if hdu_index != 0:
        raise InspectError(413, "extensions of a gzip file this large are not scanned; "
                                "download the file instead")
    header = gzip_primary_header(path)
    size = fits_values.image_shape(header)
    if size is not None:
        _check_decompressed_size(header, *size)
