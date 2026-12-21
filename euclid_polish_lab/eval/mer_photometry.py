"""The MER catalog of the NEXUS field: the photometry the flux tests compare with.

The catalog is fetched once from the public Euclid archive and kept as a FITS table.
"""
from __future__ import annotations

import os

import numpy as np
from astropy.table import MaskedColumn, Table

from euclid_polish_lab.catalog import archives
from euclid_polish_lab.eval import flux_conservation as fc
from euclid_polish_lab.io import atomic

#: The NEXUS tiles' footprint (degrees) with a margin.
FOOTPRINT = {"ra": (268.10, 268.83), "dec": (65.06, 65.34)}
#: Low-resolution pixels kept between a galaxy's largest aperture and the tile edge.
MARGIN_LR_PX = 4


def fetch_catalogue(path: str) -> Table:
    """The MER sources in :data:`FOOTPRINT` that are not flagged spurious.

    Parameters
    ----------
    path : str
        FITS table to read, or to create from the archive when it is absent.

    Returns
    -------
    astropy.table.Table
        Positions, shapes, Kron and segmentation fluxes, and the fluxes in apertures of
        1 to 4 FWHM per band, in microjansky.
    """
    if os.path.isfile(path):
        return Table.read(path)
    cols = ["object_id", "right_ascension", "declination", "vis_det", "point_like_prob",
            "spurious_flag", "det_quality_flag", "semimajor_axis", "ellipticity", "position_angle",
            "kron_radius", "fwhm", "segmentation_area", "flux_detection_total",
            "fluxerr_detection_total", "flux_segmentation", "fluxerr_segmentation"]
    for band in fc.BANDS:
        cols.append(f"flag_{band}")
        for n in fc.APERTURE_MULTIPLES:
            cols += [f"flux_{band}_{n}fwhm_aper", f"fluxerr_{band}_{n}fwhm_aper"]
    query = (f"SELECT {', '.join(cols)} FROM catalogue.mer_catalogue "
             f"WHERE right_ascension BETWEEN {FOOTPRINT['ra'][0]} AND {FOOTPRINT['ra'][1]} "
             f"AND declination BETWEEN {FOOTPRINT['dec'][0]} AND {FOOTPRINT['dec'][1]} "
             "AND spurious_flag = 0")
    job = archives.euclid().launch_job_async(query)
    table = None if job is None else job.get_results()
    if table is None:
        raise RuntimeError("the Euclid archive returned no MER catalog of the NEXUS field")
    with atomic.temporary_sibling(path, ".fits") as temporary:
        table.write(temporary, overwrite=True)
        os.replace(temporary, path)
    return table


def column(table: Table, name: str) -> np.ndarray:
    """One numeric column as float64, with NaN where the archive has no value."""
    values = table[name]
    return np.asarray(values.filled(np.nan) if isinstance(values, MaskedColumn) else values, np.float64)


def galaxies(table: Table) -> Table:
    """The rows detected in VIS that are extended (``POINT_LIKE_PROB`` < 0.1) with Kron S/N ≥ 10."""
    def col(name: str) -> np.ndarray:
        return column(table, name)

    keep = ((col("vis_det") == 1) & (col("point_like_prob") < 0.1)
            & (col("flux_detection_total") >= 10 * col("fluxerr_detection_total"))
            & (col("kron_radius") > 0) & np.isfinite(col("ellipticity")) & (col("fwhm") > 0))
    return table[keep]  # pyright: ignore[reportReturnType] - a boolean mask selects a Table


__all__ = ["FOOTPRINT", "MARGIN_LR_PX", "column", "fetch_catalogue", "galaxies"]
