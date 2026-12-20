"""The target of the poster, as a tile."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import headers, tile_entry
from euclid_polish.io import fits_values

_POSTER_GLOB = "*_lr.fits"


def poster_wcs_header(primary: fits.Header, shape: tuple[int, int]) -> fits.Header:
    """North-up TAN WCS of a poster FITS: ``RA``/``DEC`` at the grid centre,
    ``PIXSCALE`` (″/px) — the poster files carry no WCS of their own."""
    scale = (fits_values.number(primary, "PIXSCALE", 0.0) or fits_values.number(primary, "LRPIX", 0.0)
             or Config.VIS_PIXEL_SCALE_ARCSEC)
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = (fits_values.number(primary, key) for key in ("RA", "DEC"))
    header["CRPIX1"] = (shape[1] + 1) / 2.0
    header["CRPIX2"] = (shape[0] + 1) / 2.0
    header["CD1_1"], header["CD1_2"] = -scale / 3600.0, 0.0
    header["CD2_1"], header["CD2_2"] = 0.0, scale / 3600.0
    header["RADESYS"] = "ICRS"
    header["WCSNOTE"] = "constructed from RA/DEC/PIXSCALE (north up)"
    return header


def poster_root() -> Path:
    return Path(__file__).resolve().parents[3] / "poster"


def entries() -> list[tile_entry.TileEntry]:
    """One tile per poster target: its LR file (``<target>_lr.fits``) alone.

    The poster script's results FITS (LR + one run's SR) are never listed:
    each run would otherwise add another row of the same LR. A target's SRs
    live in the output store under the one id.
    """
    root = poster_root()
    if not root.is_dir():
        return []
    entries = []
    for path in sorted(root.glob(_POSTER_GLOB)):
        primary = headers.read_header(path, 0)
        lr = headers.read_header(path, 1)
        if primary is None or lr is None or "RA" not in primary or "DEC" not in primary:
            continue
        shape = (int(fits_values.number(lr, "NAXIS2", 0)), int(fits_values.number(lr, "NAXIS1", 0)))
        header = poster_wcs_header(primary, shape)
        identifier = re.sub(r"[^A-Za-z0-9._-]+", "-", path.stem.removesuffix("_lr"))
        entries.append(tile_entry.TileEntry(
            source="poster", id=identifier,
            label=f"Poster {identifier}",
            ra=fits_values.number(primary, "RA"), dec=fits_values.number(primary, "DEC"), shape=shape,
            pixscale=fits_values.number(primary, "PIXSCALE", 0.0) or Config.VIS_PIXEL_SCALE_ARCSEC,
            polygon=headers.footprint(header, shape),
            extras={"file": path.name, "wcs_constructed": True},
        ))
    return entries


def load(entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
    path = poster_root() / str(entry.extras["file"])
    with fits.open(path, memmap=False) as hdul:
        primary = fits_values.image_hdu(hdul).header.copy()
        planes = [np.asarray(fits_values.image_hdu(hdul, f"LR_{band}").data, np.float32)
                  for band in tile_entry.BAND_NAMES]
    cube = np.stack(planes, axis=-1)
    return cube, poster_wcs_header(primary, (cube.shape[0], cube.shape[1]))
