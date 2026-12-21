"""Files of the cached Euclid census of the active calibration release."""

from __future__ import annotations

from pathlib import Path

from euclid_polish_lab.sky.observation.calibration_release import population_dir

#: Version of the columns and of the metadata.
CATALOG_VERSION = 7


def euclid_catalog_path() -> Path:
    """The census: one row per source."""
    return population_dir() / "euclid_population.csv"


def euclid_catalog_meta_path() -> Path:
    """What the census covers and how it was made."""
    return population_dir() / "euclid_population_meta.json"


def euclid_phz_pdf_path() -> Path:
    """The redshift probabilities of the census galaxies."""
    return population_dir() / "euclid_population_phz_pdf.npz"
