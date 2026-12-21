"""Euclid catalogs: queries of the archive, downloads of cutouts, and the stored rows.

:class:`EuclidCatalog` logs in, asks the archive and downloads. :class:`CatalogObject` is one queried object.
The names resolve lazily, so the stored rows can be read without astroquery.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish_lab.catalog.catalog_object import CatalogObject as CatalogObject
    from euclid_polish_lab.catalog.client import EuclidAuthError as EuclidAuthError
    from euclid_polish_lab.catalog.client import EuclidCatalog as EuclidCatalog
    from euclid_polish_lab.catalog.downloader import ArchiveError as ArchiveError
    from euclid_polish_lab.catalog.downloader import DownloadConfig as DownloadConfig
    from euclid_polish_lab.catalog.validator import FitsValidator as FitsValidator
    from euclid_polish_lab.catalog.validator import angular_separation_arcsec as angular_separation_arcsec

__getattr__, __dir__, __all__ = attach(__name__, {
    "catalog_object": ["CatalogObject"],
    "client": ["EuclidAuthError", "EuclidCatalog"],
    "downloader": ["ArchiveError", "DownloadConfig"],
    "validator": ["FitsValidator", "angular_separation_arcsec"],
})
