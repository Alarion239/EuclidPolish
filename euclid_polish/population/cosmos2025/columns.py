"""The columns of the COSMOS2025 v1.1 master catalog that describe the galaxy population."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from astropy.io import fits

from euclid_polish.population.cosmos2025.light_profiles import is_valid_magnitude, total_magnitude

#: Column suffix in the master catalog of the filter that stands for each Euclid band.
COSMOS_FILTER_COLUMNS = {
    "VIS": "hst-f814w",
    "Y_E": "uvista-y",
    "J_E": "uvista-j",
    "H_E": "uvista-h",
}
#: The same filters in the names of the prior, for example ``mag_hst_f814w``.
PRIOR_FILTERS = tuple(column.replace("-", "_") for column in COSMOS_FILTER_COLUMNS.values())

_PHOTOMETRY, _LEPHARE, _APERTURE, _CIGALE, _MORPHOLOGY, _BULGE_DISK, _GALFITM = range(1, 8)
_HDU_NAMES = {
    _PHOTOMETRY: "photometry",
    _LEPHARE: "lephare",
    _APERTURE: "aperture",
    _CIGALE: "cigale",
    _MORPHOLOGY: "ml_morphology",
    _BULGE_DISK: "bulge_disk",
    _GALFITM: "galfitm",
}
_APERTURE_COUNT = 5
#: Columns that are copied, under their names in the prior.
_IDENTITY = (
    ("catalog_id", "id", np.int64), ("ra_deg", "ra", np.float64), ("dec_deg", "dec", np.float64),
    ("flag_star", "flag_star", np.int16), ("flag_blend", "flag_blend", np.int16),
    ("warn_flag", "warn_flag", np.int32),
)
_LEPHARE_OPTIONAL = (
    ("z_pdf_median", "zpdf_med"), ("z_pdf_l68", "zpdf_l68"), ("z_pdf_u68", "zpdf_u68"),
    ("logmass_lephare", "mass_med"), ("logsfr_lephare", "sfr_med"), ("logssfr_lephare", "ssfr_med"),
    ("logage_lephare", "age_med"), ("ebv_lephare", "ebv_minchi2"),
)
_CIGALE_OPTIONAL = (
    ("sfr_cigale", "sfr_inst"), ("sfr100myr_cigale", "sfr_100myr"), ("metallicity_cigale", "metallicity"),
    ("ebv_cigale", "ebv_stars"), ("chi2_reduced_cigale", "chi2_red_best_fit"),
)
_BULGE_DISK_SHAPE = (
    ("disk_axis_ratio", "disk_axratio"), ("bulge_axis_ratio", "bulge_axratio"),
    ("position_angle_deg", "angle_bd"), ("bd_chi2", "fmf_b+d_chi2"),
)
_GALFITM_OPTIONAL = (
    "rearc_f150w_sersic", "nsersic_f150w_sersic", "qratio_f150w_sersic", "asymmetry_f150w",
    "smoothness_f150w", "concentration_f150w", "gini_f150w", "m20_f150w",
)


@dataclass(frozen=True)
class CosmosColumns:
    """Every row of the master catalog, and where its values come from.

    Attributes
    ----------
    values
        Columns under their names in the prior.
    schema
        Source file, every HDU with its columns, and the columns that were read (``consumed_columns``).
    """

    values: dict[str, np.ndarray]
    schema: dict[str, Any]

    @property
    def row_count(self) -> int:
        return len(self.values["catalog_id"])


@dataclass
class _Table:
    """One HDU, with a record of the columns that were asked for."""

    data: Any
    consumed: list[str] = field(default_factory=list)

    def read(self, name: str, dtype: type = np.float32) -> np.ndarray:
        """Copy a column in native byte order.

        COSMOS marks missing values with extreme finite numbers. They become infinite as float32, which
        every later test for a finite value rejects, so the warning about the overflow is off.
        """
        self.consumed.append(name)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(self.data[name], dtype=dtype)

    def read_optional(self, name: str) -> np.ndarray:
        """Copy a column; one that this version of the catalog does not have is NaN."""
        if name in (self.data.names or ()):
            return self.read(name)
        self.consumed.append(name)
        return np.full(len(self.data), np.nan, dtype=np.float32)

    def read_apertures(self, name: str) -> np.ndarray:
        """Copy a column of five aperture magnitudes; another shape or no column is NaN."""
        shape = (len(self.data), _APERTURE_COUNT)
        values = self.read_optional(name)
        return values if values.shape == shape else np.full(shape, np.nan, dtype=np.float32)


def read_cosmos_columns(path: Path) -> CosmosColumns:
    """Read the population columns of every row of the master catalog.

    Raises
    ------
    KeyError
        When a column is missing that the population needs.
    ValueError
        When the tables do not have the same number of rows.
    """
    with fits.open(path, memmap=True, lazy_load_hdus=False) as hdul:
        schema: dict[str, Any] = {
            "source": str(path), "hdus": [_describe_hdu(index, hdu) for index, hdu in enumerate(hdul)]}
        tables = {number: _Table(cast(fits.BinTableHDU, hdul[number]).data) for number in _HDU_NAMES}
        if len({len(table.data) for table in tables.values()}) != 1:
            raise ValueError("COSMOS2025 HDUs do not have aligned row counts")
        values = {
            **_photometry(tables[_PHOTOMETRY], tables[_APERTURE]),
            **_lephare(tables[_LEPHARE]),
            **_cigale(tables[_CIGALE]),
            **_bulge_disk(tables[_BULGE_DISK]),
            **_morphology(tables[_MORPHOLOGY], tables[_GALFITM]),
        }
    schema["consumed_columns"] = {_HDU_NAMES[number]: table.consumed for number, table in tables.items()}
    return CosmosColumns(values, schema)


def _describe_hdu(index: int, hdu: Any) -> dict[str, Any]:
    return {
        "index": index,
        "name": hdu.name,
        "rows": int(len(hdu.data)) if hdu.data is not None else 0,
        "columns": list(hdu.columns.names or ()) if hasattr(hdu, "columns") else [],
    }


def _photometry(photometry: _Table, aperture: _Table) -> dict[str, np.ndarray]:
    values = {name: photometry.read(column, dtype) for name, column, dtype in _IDENTITY}
    values["mag_auto_hst_f814w"] = photometry.read_optional("mag_auto_hst-f814w")
    values["mag_aper_hst_f814w"] = photometry.read_apertures("mag_aper_hst-f814w")
    values["mag_native_aper_hst_f814w"] = aperture.read_apertures("mag_aper_hst-f814w")
    for name, column in _filters():
        values[f"mag_{name}"] = photometry.read(f"mag_model_{column}")
    return values


def _filters() -> Iterator[tuple[str, str]]:
    """Name in the prior and column suffix of every filter."""
    return zip(PRIOR_FILTERS, COSMOS_FILTER_COLUMNS.values(), strict=True)


def _lephare(lephare: _Table) -> dict[str, np.ndarray]:
    return {
        "object_type": lephare.read("type", np.int16),
        "z_phot": lephare.read("zfinal"),
        **{name: lephare.read_optional(column) for name, column in _LEPHARE_OPTIONAL},
    }


def _cigale(cigale: _Table) -> dict[str, np.ndarray]:
    mass = cigale.read_optional("mass")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mass = np.where(mass > 0.0, np.log10(mass), np.nan).astype(np.float32)
    return {
        "logmass_cigale": log_mass,
        **{name: cigale.read_optional(column) for name, column in _CIGALE_OPTIONAL},
    }


def _bulge_disk(bulge_disk: _Table) -> dict[str, np.ndarray]:
    """Sizes, shapes and magnitudes of the fitted bulge and disk.

    A total that the catalog does not give is the sum of both components.
    """
    values = {
        "disk_re_arcsec": bulge_disk.read("disk_radius_deg") * 3600.0,
        "bulge_re_arcsec": bulge_disk.read("bulge_radius_deg") * 3600.0,
        **{name: bulge_disk.read(column) for name, column in _BULGE_DISK_SHAPE},
    }
    for name, column in _filters():
        given = bulge_disk.read_optional(f"mag_model_bd_total_{column}")
        bulge = bulge_disk.read(f"mag_model_bulge_{column}")
        disk = bulge_disk.read(f"mag_model_disk_{column}")
        values[f"mag_bd_{name}"] = np.where(
            is_valid_magnitude(given), given, total_magnitude(bulge, disk)).astype(np.float32)
        values[f"mag_bulge_{name}"] = bulge
        values[f"mag_disk_{name}"] = disk
    return values


def _morphology(learned: _Table, galfitm: _Table) -> dict[str, np.ndarray]:
    return {
        **{
            f"morph_{label}_{band}": learned.read_optional(f"{label}_{band}_mean")
            for band in ("f150w", "f277w", "f444w") for label in ("sph", "disk", "irr", "bd")
        },
        **{f"galfitm_{name}": galfitm.read_optional(name) for name in _GALFITM_OPTIONAL},
    }
