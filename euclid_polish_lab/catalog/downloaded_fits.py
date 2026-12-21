"""Files that an archive client wrote: whether they are complete FITS files, and copying them into place."""

from __future__ import annotations

import os
import shutil
import threading
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning

#: ``_is_readable_fits`` verdicts keyed on ``(path, mtime_ns, size)``: the
#: check of a 1 GB gzip mosaic decompresses it end to end (~6 s), and every
#: NEXUS job asks again. A rewritten file has a new stamp.
_READABLE: OrderedDict[tuple[str, int, int], bool] = OrderedDict()
_READABLE_MAX = 4096
_READABLE_LOCK = threading.Lock()


def is_readable_fits(path: Path) -> bool:
    """Return whether an archive output is a complete, readable FITS file.

    A dropped transfer leaves a valid header over a short data block, which
    astropy opens with only a warning; treat that as unreadable so the next
    pass re-fetches it instead of reusing the truncated file forever.
    Memoised on the file's stat (:data:`_READABLE`).
    """
    try:
        stat = path.stat()
    except OSError:
        return False
    if not path.is_file() or stat.st_size < 2880:
        return False
    key = (os.fspath(path), stat.st_mtime_ns, stat.st_size)
    with _READABLE_LOCK:
        known = _READABLE.get(key)
    if known is not None:
        return known
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message="File may have been truncated",
                category=AstropyUserWarning,
            )
            with fits.open(path, memmap=False):
                readable = True
    except (OSError, ValueError, AstropyUserWarning):
        readable = False
    with _READABLE_LOCK:
        _READABLE[key] = readable
        while len(_READABLE) > _READABLE_MAX:
            _READABLE.popitem(last=False)
    return readable


def copy_valid_fits(source: Any, destination: Path) -> None:
    """Copy the first readable FITS path returned by an archive client."""
    candidates = source if isinstance(source, (list, tuple)) else [source]
    for candidate in candidates:
        if candidate is None:
            continue
        source_path = Path(str(candidate))
        if not is_readable_fits(source_path):
            continue
        if source_path.resolve() != destination.resolve():
            shutil.copy2(source_path, destination)
        return
    raise RuntimeError("archive returned no readable FITS file")


def copy_downloaded(source: Any, destination: Path) -> None:
    if isinstance(source, (list, tuple)):
        source = source[0] if source else None
    if source is None:
        raise RuntimeError(f"archive returned no local path for {destination.name}")
    source_path = Path(str(source))
    if not source_path.exists():
        raise RuntimeError(f"archive reported missing local file: {source_path}")
    shutil.copy2(source_path, destination)
