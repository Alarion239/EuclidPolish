"""Header-first FITS inspection for the Files workspace.

Nothing here reads pixels unless asked: :mod:`headers` describes every extension of a file from its header
alone, :mod:`planes` reads one 2-D plane of an image of any dimensionality, memory-mapped and binned, so a
30k² mosaic never loads whole, :mod:`statistics` and :mod:`tables` read samples, planes and pages, and
:mod:`records` finds the records that describe a file.
"""

from euclid_polish_lab.web.helpers.fits_inspect.headers import file_summary
from euclid_polish_lab.web.helpers.fits_inspect.opening import InspectError
from euclid_polish_lab.web.helpers.fits_inspect.planes import MAX_PLANES, Plane, plane_label, read_plane
from euclid_polish_lab.web.helpers.fits_inspect.records import provenance
from euclid_polish_lab.web.helpers.fits_inspect.sky_grid import binned_wcs, celestial_wcs
from euclid_polish_lab.web.helpers.fits_inspect.statistics import plane_stats, vector_series
from euclid_polish_lab.web.helpers.fits_inspect.tables import TABLE_PAGE_MAX, table_page, table_stats

__all__ = [
    "MAX_PLANES", "TABLE_PAGE_MAX", "InspectError", "Plane", "binned_wcs", "celestial_wcs", "file_summary",
    "plane_label", "plane_stats", "provenance", "read_plane", "table_page", "table_stats", "vector_series",
]
