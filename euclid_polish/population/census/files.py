"""Files of the cached Euclid census of the active calibration release."""

from __future__ import annotations

from pathlib import Path

from euclid_polish.sky.observation.calibration_release import population_dir

CATALOG_VERSION = 7


def euclid_catalog_path() -> Path:
    return population_dir() / "euclid_population.csv"


def euclid_catalog_meta_path() -> Path:
    return population_dir() / "euclid_population_meta.json"


def euclid_phz_pdf_path() -> Path:
    return population_dir() / "euclid_population_phz_pdf.npz"
