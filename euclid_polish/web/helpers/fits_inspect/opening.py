"""Opening the FITS files of the Files workspace, and what cannot be served."""

from __future__ import annotations

import gzip
import os
from typing import Any

from astropy.io import fits

from euclid_polish.io.fits_values import number

#: A ``.gz`` file larger than this lists only its primary HDU (finding the
#: next header means decompressing everything before it).
GZIP_SCAN_BYTES = 256 * 2**20


class InspectError(Exception):
    """A request the inspector cannot serve; ``code`` is the HTTP status."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def is_gzip(path: str) -> bool:
    return path.lower().endswith(".gz")


def large_gzip(path: str) -> bool:
    """A ``.gz`` too large to scan: astropy sizes a gzip stream by
    decompressing all of it, so only its primary header is read (by hand)."""
    try:
        return is_gzip(path) and os.path.getsize(path) > GZIP_SCAN_BYTES
    except OSError:
        return False


def gzip_primary_header(path: str) -> fits.Header:
    """The primary header of a gzip FITS, read block by block (no sizing)."""
    blocks: list[bytes] = []
    try:
        with gzip.open(path, "rb") as fh:
            for _ in range(10_000):                        # ≤ 28.8 MB of header
                block = fh.read(2880)
                if len(block) < 2880:
                    raise InspectError(422, "unreadable FITS: truncated primary header")
                blocks.append(block)
                cards = [block[i:i + 80] for i in range(0, 2880, 80)]
                if any(card[:8] == b"END     " for card in cards):
                    break
            else:
                raise InspectError(422, "unreadable FITS: no END card in the primary header")
    except (OSError, EOFError) as exc:
        raise InspectError(422, f"unreadable FITS: {exc}") from exc
    try:
        return fits.Header.fromstring(b"".join(blocks).decode("ascii", "replace"))
    except (ValueError, TypeError) as exc:
        raise InspectError(422, f"unreadable FITS header: {exc}") from exc


def open_fits(path: str) -> fits.HDUList:
    """Lazy, memory-mapped (unless gzip), unscaled — headers cost nothing."""
    try:
        return fits.open(path, memmap=not is_gzip(path), lazy_load_hdus=True,
                         do_not_scale_image_data=True)
    except (OSError, ValueError, TypeError) as exc:
        raise InspectError(422, f"unreadable FITS: {exc}") from exc


def hdu_at(hdul: fits.HDUList, index: int) -> Any:
    try:
        return hdul[index]
    except IndexError as exc:
        raise InspectError(404, f"no HDU {index} in this file") from exc
    except (OSError, ValueError) as exc:
        raise InspectError(422, f"HDU {index} is unreadable: {exc}") from exc


class PrimaryHeader:
    """A primary header standing in for its HDU (shape from ``NAXISn``) — the
    large-gzip path, where astropy would decompress the file to size it."""

    kind_name = "PrimaryHDU"
    name = "PRIMARY"
    ver = 1

    def __init__(self, header: fits.Header):
        self.header = header

    @property
    def shape(self) -> tuple[int, ...]:
        axes = int(number(self.header, "NAXIS", 0))
        return tuple(int(number(self.header, f"NAXIS{axis}", 0)) for axis in range(axes, 0, -1))


def is_image(hdu: Any) -> bool:
    return isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU, PrimaryHeader))


def is_table(hdu: Any) -> bool:
    return isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)) and not isinstance(hdu, fits.CompImageHDU)
