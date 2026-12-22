"""Which measured kernels an observation used, as a short fingerprint of the file of every band.

Records, rotation pools and ``origin.json`` keep the fingerprints, so records and training can be compared
although pools can lie in another folder than the kernels they were built from. The fingerprint is that of the
file as it was extracted. What is done to the kernels after that, such as the matched wings, is a setting of
its own.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache

from euclid_polish.instrument import EUCLID
from euclid_polish.io.checksums import file_sha256
from euclid_polish.psf.psf_library import psf_inventory
from euclid_polish.psf.rotpool import has_all_pools, pool_kernels
from euclid_polish.settings import get_settings

#: Name of the fingerprints in the description of a record file and in ``origin.json``.
PSF_KERNELS = "psf_kernels"

#: Hexadecimal digits of a fingerprint. 64 bits tell any number of extractions apart and fit a FITS card.
_DIGITS = 16


@lru_cache(maxsize=64)
def _fingerprint(path: str, _size: int, _modified_ns: int) -> str:
    """The fingerprint of one state of a file. A run asks several times, and a file can have 190 MB."""
    return file_sha256(path)[:_DIGITS]


def kernel_fingerprints(psf_dir: str | os.PathLike[str] | None = None, *,
                        for_training: bool = False) -> dict[str, str] | None:
    """Fingerprint of the measured kernels by band name. A band without a file, which gets a Gaussian, is
    left out.

    Parameters
    ----------
    psf_dir : path, optional
        The folder of the PSF files; the setting ``euclid_psf_dir`` by default.
    for_training : bool
        Of the kernels that the rotation pools were built from, as live training reads the pools if all bands
        have one.

    Returns
    -------
    dict of str to str, or None
        None if a rotation pool does not say it, as those built before 22 December 2026.
    """
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    if for_training and has_all_pools(psf_dir):
        return pool_kernels(psf_dir)
    found = {}
    for name, path in psf_inventory(psf_dir).items():
        if path is not None:
            status = os.stat(path)
            found[name] = _fingerprint(os.path.abspath(path), status.st_size, status.st_mtime_ns)
    return found


def kernel_differences(recorded: Mapping[str, str], ours: Mapping[str, str], *, where: str,
                       recorded_in: str = "the records") -> list[str]:
    """One line that names the bands whose kernels differ, or none. ``where`` says where ``ours`` are used."""
    differing = [name for name in EUCLID.band_names if recorded.get(name) != ours.get(name)]
    if not differing:
        return []
    theirs, now = (", ".join(f"{name} {kernels.get(name, 'not measured')}" for name in differing)
                   for kernels in (recorded, ours))
    return [f"{PSF_KERNELS}: {theirs} in {recorded_in}, {now} {where}"]


__all__ = ["PSF_KERNELS", "kernel_differences", "kernel_fingerprints"]
