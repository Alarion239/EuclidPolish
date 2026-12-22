"""Where on the sky the PSF clusters lie that only the test uses.

A cluster belongs to the test because of its position in the PSF file (:mod:`euclid_polish.io.holdout`), so
after another extraction the same number is another place. Records therefore say where their held-out clusters
lie, and training checks that its kernels hold out the same places.
"""

from __future__ import annotations

import os
from typing import Any, cast

from astropy.io import fits

from euclid_polish.instrument import EUCLID
from euclid_polish.io.holdout import PSF_CLUSTER, is_held_out
from euclid_polish.psf.psf_library import psf_path_for_band
from euclid_polish.psf.rotpool import has_all_pools, rotpool_path
from euclid_polish.settings import get_settings

#: Name of these places in the description of a record file.
HELD_OUT_CLUSTERS = "held_out_clusters"


def _held_out_in_file(path: str) -> list[list[float]]:
    """``[RA, DEC]`` of every held-out cluster of a PSF file or a rotation pool, in order."""
    positions: dict[int, list[float]] = {}
    with fits.open(path, memmap=True) as hdul:
        for number, hdu in enumerate(hdul[1:]):
            header = cast(Any, hdu).header
            index = int(header.get("SRCIDX", number))
            if index in positions or not is_held_out(PSF_CLUSTER, index):
                continue
            if "RA" not in header or "DEC" not in header:
                raise ValueError(
                    f"{path} does not say where its PSF clusters lie, so nothing shows which of them belong "
                    "to the test; build a rotation pool again with scripts/pregenerate_psf_rotations.py, "
                    "or extract the PSFs again")
            positions[index] = [round(float(header["RA"]), 6), round(float(header["DEC"]), 6)]
    return [positions[index] for index in sorted(positions)]


def held_out_clusters(psf_dir: str | os.PathLike[str] | None = None, *,
                      for_training: bool = False) -> list[list[float]]:
    """``[RA, DEC]`` in degrees of the clusters that the PSF files keep for the test.

    Parameters
    ----------
    psf_dir : path, optional
        The folder of the PSF files; the setting ``euclid_psf_dir`` by default.
    for_training : bool
        Read the rotation pools, as live training does if all bands have one.

    Raises
    ------
    ValueError
        If a file has no positions or no held-out cluster, or the bands differ: one draw picks the cluster of
        the same number in every band.
    FileNotFoundError
        If a band has no file.
    """
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    path_of = rotpool_path if for_training and has_all_pools(psf_dir) else psf_path_for_band
    paths = [path_of(band, psf_dir) for band in EUCLID.bands]
    first, *others = (_held_out_in_file(path) for path in paths)
    if not first or any(other != first for other in others):
        raise ValueError(f"the PSF files in {psf_dir} do not hold out the same clusters in every band: "
                         f"{', '.join(os.path.basename(path) for path in paths)}")
    return first


__all__ = ["HELD_OUT_CLUSTERS", "held_out_clusters"]
