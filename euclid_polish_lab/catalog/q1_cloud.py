"""Star cutouts from the public cloud copy of the Euclid Q1 mosaics at IRSA.

The archive cuts one image per request. For thousands of stars it is faster to read the mosaics themselves:
about 50 stars of the PSF sample share one. No login is needed. The pixels are those of the archive's cutouts.
"""

from __future__ import annotations

import http.client
import os
import re
import time
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

BUCKET = "https://nasa-irsa-euclid-q1.s3.amazonaws.com"
#: band → (folder, name of the filter in the file name)
_FOLDERS = {
    "VIS": ("VIS", "VIS"), "Y_E": ("NISP", "NIR-Y"), "J_E": ("NISP", "NIR-J"), "H_E": ("NISP", "NIR-H"),
}
_BLOCK = 2880
_TIMEOUT_S = 120
#: Seconds before the second attempt; every later wait is twice the one before.
_FIRST_WAIT_S = 1.0
#: Rows read at once, about 300 MB of a mosaic.
_MAX_ROWS = 4000


@dataclass(frozen=True)
class Target:
    """One star: its number in the catalog and its position in degrees."""

    star_id: int
    ra: float
    dec: float


def _read(url: str, first: int | None = None, last: int | None = None, *, attempts: int = 4) -> bytes:
    """The bytes ``first`` to ``last`` (inclusive) of a file, or all of it.

    A short answer and a connection that drops are failures. After ``attempts`` of them it raises OSError.
    """
    request = urllib.request.Request(url)
    if first is not None and last is not None:
        request.add_header("Range", f"bytes={first}-{last}")
    failure: Exception = OSError("not asked")
    for attempt in range(attempts):
        if attempt:
            time.sleep(_FIRST_WAIT_S * 2 ** (attempt - 1))
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as answer:
                data = answer.read()
        except (OSError, http.client.HTTPException) as error:
            failure = error
            continue
        if first is None or last is None or len(data) == last - first + 1:
            return data
        failure = OSError(f"the answer was too short, {len(data)} bytes")
    reason = f"{type(failure).__name__}: {failure}"
    raise OSError(f"{url}: failed {attempts} times, last with {reason}") from failure


def mosaic_url(tile_id: str, band: str) -> str:
    """The background-subtracted mosaic of a tile and a band, or :class:`FileNotFoundError`."""
    folder, name = _FOLDERS[band]
    prefix = f"q1/MER/{tile_id}/{folder}/EUC_MER_BGSUB-MOSAIC-{name}_"
    listing = _read(f"{BUCKET}/?list-type=2&prefix={prefix}").decode()
    keys = sorted(re.findall(r"<Key>([^<]*\.fits)</Key>", listing))
    if not keys:
        raise FileNotFoundError(f"no {band} mosaic of tile {tile_id}")
    return f"{BUCKET}/{keys[-1]}"


def _header(url: str) -> tuple[fits.Header, int]:
    """The header of the image and the byte where its pixels start."""
    raw = b""
    while True:
        raw += _read(url, len(raw), len(raw) + 20 * _BLOCK - 1)
        for end in range(_BLOCK, len(raw) + 1, _BLOCK):
            cards = [raw[i:i + 80] for i in range(end - _BLOCK, end, 80)]
            if any(card.rstrip() == b"END" for card in cards):
                return fits.Header.fromstring(raw[:end].decode("ascii")), end


def _merged(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Overlapping row ranges joined up to ``_MAX_ROWS``. Every range lies in one of the results."""
    joined: list[tuple[int, int]] = []
    for low, high in sorted(spans):
        if joined and low <= joined[-1][1] and max(high, joined[-1][1]) - joined[-1][0] <= _MAX_ROWS:
            joined[-1] = (joined[-1][0], max(high, joined[-1][1]))
        else:
            joined.append((low, high))
    return joined


def cut_stars(url: str, stars: Sequence[Target], size: int) -> Iterator[tuple[Target, fits.PrimaryHDU]]:
    """The square cutouts of ``size`` pixels around ``stars``. A star too close to the edge is left out."""
    header, start = _header(url)
    if header["BITPIX"] != -32:
        raise ValueError(f"{url}: expected float32 pixels")
    width, height = (int(str(header[key])) for key in ("NAXIS1", "NAXIS2"))
    x, y = WCS(header).all_world2pix([s.ra for s in stars], [s.dec for s in stars], 0)
    corners = [(star, int(np.rint(px)) - size // 2, int(np.rint(py)) - size // 2)
               for star, px, py in zip(stars, x, y, strict=True)]
    corners = [(s, x0, y0) for s, x0, y0 in corners
               if x0 >= 0 and y0 >= 0 and x0 + size <= width and y0 + size <= height]
    left = corners
    for low, high in _merged([(y0, y0 + size) for _, _, y0 in corners]):
        raw = _read(url, start + low * width * 4, start + high * width * 4 - 1)
        rows = np.frombuffer(raw, dtype=">f4").reshape(high - low, width)
        here = [c for c in left if low <= c[2] and c[2] + size <= high]
        left = [c for c in left if c not in here]
        for star, x0, y0 in here:
            own = header.copy()
            own["CRPIX1"] = float(str(header["CRPIX1"])) - x0
            own["CRPIX2"] = float(str(header["CRPIX2"])) - y0
            yield star, fits.PrimaryHDU(rows[y0 - low:y0 - low + size, x0:x0 + size].copy(), own)


def cutout_path(folder: str, star_id: int, size: int) -> str:
    """The file name that the star catalog expects."""
    return os.path.join(folder, f"star_{star_id:04d}_{size}.fits")


def save_cutout(hdu: fits.PrimaryHDU, folder: str, star_id: int, size: int) -> str:
    """Write a cutout to its :func:`cutout_path`. A stopped run leaves no partial file there."""
    path = cutout_path(folder, star_id, size)
    hdu.writeto(path + ".part", overwrite=True)
    os.replace(path + ".part", path)
    return path
