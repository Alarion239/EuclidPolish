"""
COSMOS2025 master-catalog wrapper.

This module wraps the COSMOS-Web ``v1.1`` master catalog
(Shuntov+ 2025, arXiv:2506.03243). Each galaxy is described by:

* a VIS-proxy (HST F814W) total magnitude — bulge + disk model flux — used
  for the faint-end ``max_mag`` cut
* a bulge+disk decomposition from HDU 6 (shared centroid + PA, independent
  radii + axis ratios per component) with per-band bulge and disk fluxes
* a LePHARE photo-z and galaxy/star/QSO type from HDU 2

The four bands we surface match :attr:`Config.COSMOS2025_BAND_TO_CATALOG_COLUMN`,
i.e. HST F814W ↦ VIS_E (the VIS proxy already used by the simulator) and
UltraVISTA Y/J/H ↦ Euclid NISP Y_E/J_E/H_E (close-bandpass proxies).

:class:`Cosmos2025Catalog` reads the real FITS file, filters to galaxies
with viable B+D fits and finite per-band magnitudes, and can cache the
filtered arrays as a compact ``.npz``. Scene generation does not sample it:
it draws from the population priors in :mod:`cosmos_tng_prior` and
:mod:`phz_galaxy_prior`. ``scripts/fasrc_extract_cosmos_population.py`` uses
:func:`circularized_effective_radius_arcsec`.
"""

from __future__ import annotations

import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast

import numpy as np
from astropy.io import fits
from scipy.special import gammainc, gammaincinv

from euclid_polish.config import Config
from euclid_polish.photometry import ab_mag_to_electrons, electrons_to_ab_mag

#: Filtered per-galaxy arrays a :class:`Cosmos2025Catalog` needs to sample.
#: Persisting these post-quality-cut arrays gives a few-MB ``.npz`` that loads
#: much faster than re-parsing the 10 GB master FITS, which matters when every
#: parallel worker rebuilds the catalog.
_FILTERED_ARRAYS = (
    "catalog_id", "ra_deg", "dec_deg", "z_phot", "angle_rad",
    "disk_re_arcsec", "bulge_re_arcsec", "disk_q", "bulge_q",
    "bulge_flux_e", "disk_flux_e",
)


def _four_band_fluxes(values: object) -> tuple[float, float, float, float]:
    """Materialize one catalog row in the project's fixed four-band order."""
    fluxes = np.asarray(values, dtype=np.float64)
    if fluxes.shape != (4,):
        raise ValueError(f"expected four band fluxes, got shape {fluxes.shape}")
    return (
        float(fluxes[0]),
        float(fluxes[1]),
        float(fluxes[2]),
        float(fluxes[3]),
    )


# ---------------------------------------------------------------------------
# Public dataclass returned by sampling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GalaxyParams:
    """All per-galaxy parameters needed to rasterise a B+D source.

    Geometry is shared between the bulge and disk (centroid + PA); the two
    components have independent radii, axis ratios, and per-band fluxes.

    Coordinates / sizes are in **arcsec** unless noted. Fluxes are in e⁻
    referenced to each band's full Wide-Survey stack integration; the band
    order matches :attr:`Config.LR_INPUT_BAND_NAMES`.
    """

    # Identity / sky position (None for stub-generated entries).
    catalog_id:        int | None   = None
    ra_deg:            float | None = None
    dec_deg:           float | None = None
    z_phot:            float           = 0.5

    # Shared geometry
    angle_rad:         float           = 0.0    # major-axis PA, radians CCW from +x

    # Bulge (n=4 fixed)
    bulge_r_e_arcsec:  float           = 0.10
    bulge_axis_ratio:  float           = 0.80

    # Disk (n=1 fixed)
    disk_r_e_arcsec:   float           = 0.30
    disk_axis_ratio:   float           = 0.60

    # Per-band electron fluxes for each component.
    # Length-4 tuples ordered per Config.LR_INPUT_BAND_NAMES.
    bulge_flux_e:      tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    disk_flux_e:       tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def total_flux_e(self, band_index: int) -> float:
        """Total bulge+disk flux in band ``band_index`` (0–3, VIS..H_E)."""
        return float(self.bulge_flux_e[band_index] + self.disk_flux_e[band_index])


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class CosmosCatalog(ABC):
    """Sampling interface over a COSMOS catalog of bulge and disk fits.

    Concrete subclasses must expose ``bulge_flux_e`` and ``disk_flux_e``
    as ``(N, NUM_LR_CHANNELS)`` float arrays so the shared
    :meth:`typical_band_electron_ratios` accessor works on both the
    real :class:`Cosmos2025Catalog` and any synthetic stand-in.
    """

    # Concrete subclasses populate these — declared here only so type
    # checkers don't trip over ``self.bulge_flux_e`` in the base method.
    bulge_flux_e: np.ndarray
    disk_flux_e:  np.ndarray
    z_phot:       np.ndarray

    @abstractmethod
    def __len__(self) -> int:
        """Number of usable galaxies after filtering."""

    @abstractmethod
    def sample_galaxy(self, rng: np.random.Generator) -> GalaxyParams:
        """Return parameters for one randomly drawn foreground galaxy."""

    @abstractmethod
    def _row_to_params(self, i: int) -> GalaxyParams:
        """Build :class:`GalaxyParams` from filtered-array row ``i``."""

    def typical_band_electron_ratios(self) -> np.ndarray:
        """Median per-source ``e_band / e_VIS`` after the catalog's
        quality cuts.

        Returns a length-:attr:`Config.NUM_LR_CHANNELS` float32 array.
        Entry 0 (VIS) is exactly 1.0 by construction; NISP entries
        express the "typical galaxy" Euclid-stack electron count in
        that band as a fraction of its VIS electron count.
        """
        total_e = np.asarray(self.bulge_flux_e + self.disk_flux_e,
                             dtype=np.float64)             # (N, 4)
        # Per-source ratio; guard against the rare ``e_VIS = 0`` edge
        # case (shouldn't happen post-filter but cheap to be robust).
        vis = total_e[:, 0:1]
        safe_vis = np.where(vis > 0, vis, np.nan)
        per_source_ratio = total_e / safe_vis              # (N, 4)
        finite_rows = np.isfinite(per_source_ratio).all(axis=1)
        # Median is robust to the heavy-tailed flux distribution; mean
        # would be dragged up by a handful of unusually red sources.
        med = np.nanmedian(per_source_ratio[finite_rows], axis=0)
        med[0] = 1.0       # snap VIS-vs-itself to exactly 1
        return med.astype(np.float32)


def circularized_effective_radius_arcsec(
    bulge_re: np.ndarray, bulge_q: np.ndarray, bulge_flux: np.ndarray,
    disk_re: np.ndarray, disk_q: np.ndarray, disk_flux: np.ndarray,
    *, n_bulge: float = 4.0, n_disk: float = 1.0, n_iter: int = 60,
) -> np.ndarray:
    """Per-galaxy **circularized** half-light radius (arcsec) of the combined
    bulge(n=4)+disk(n=1) profile — the size at which the network actually *sees*
    a COSMOS galaxy, and the like-for-like match to the circular curve-of-growth
    radius we measure on TNG stamps.

    It is smaller than either component's catalog radius for two reasons:
    (1) the catalog stores **major-axis** half-light radii — the circularized
    radius (circle with the half-light ellipse's area) is ``re·√q``; and
    (2) the **combined** half-light radius of a compact bulge + extended disk is
    pulled inward by the bulge, well below the disk radius for bulge-dominated
    galaxies. The combined curve of growth

        f_b·P(2n_b, b_{n_b}·(R/re_b)^{1/n_b}) + f_d·P(2n_d, b_{n_d}·(R/re_d)^{1/n_d})

    (``P`` the regularised lower incomplete gamma; ``re`` circularised) is solved
    for the ``R`` enclosing half the total bulge+disk flux by vectorised
    bisection. Fluxes are the per-band electron counts (pass VIS for the SR band).
    """
    reb = np.asarray(bulge_re, float) * np.sqrt(np.clip(np.asarray(bulge_q, float), 1e-3, 1.0))
    red = np.asarray(disk_re,  float) * np.sqrt(np.clip(np.asarray(disk_q,  float), 1e-3, 1.0))
    reb = np.where(reb > 0, reb, 1e-6)
    red = np.where(red > 0, red, 1e-6)
    fb = np.clip(np.asarray(bulge_flux, float), 0.0, None)
    fd = np.clip(np.asarray(disk_flux,  float), 0.0, None)
    ftot = fb + fd
    ftot = np.where(ftot > 0, ftot, 1.0)
    bnb = gammaincinv(2.0 * n_bulge, 0.5)
    bnd = gammaincinv(2.0 * n_disk, 0.5)

    def enclosed(R: np.ndarray) -> np.ndarray:
        pb = gammainc(2.0 * n_bulge, bnb * (R / reb) ** (1.0 / n_bulge))
        pd = gammainc(2.0 * n_disk,  bnd * (R / red) ** (1.0 / n_disk))
        return (fb * pb + fd * pd) / ftot

    lo = np.full(reb.shape, 1e-4, dtype=float)
    hi = np.full(reb.shape, 60.0, dtype=float)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        over = enclosed(mid) > 0.5
        hi = np.where(over, mid, hi)
        lo = np.where(over, lo, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Real catalog
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _MasterRows:
    """The used columns of every row of the master catalog. Magnitudes have one column per band."""

    catalog_id: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    flag_star: np.ndarray
    flag_blend: np.ndarray
    warn_flag: np.ndarray
    z_phot: np.ndarray
    object_type: np.ndarray
    disk_re_arcsec: np.ndarray
    bulge_re_arcsec: np.ndarray
    disk_q: np.ndarray
    bulge_q: np.ndarray
    angle_deg: np.ndarray
    fit_chi2: np.ndarray
    mag_bulge: np.ndarray
    mag_disk: np.ndarray


def _table(hdul: fits.HDUList, hdu: int) -> np.ndarray:
    data = cast(fits.BinTableHDU, hdul[hdu]).data
    if data is None:
        raise OSError("COSMOS2025 catalog is missing a required table")
    return data


def _band_magnitudes(bulge_disk: np.ndarray, component: str) -> np.ndarray:
    """Model magnitudes of the ``bulge`` or the ``disk``, one column per band."""
    bands = Config.LR_INPUT_BAND_NAMES
    magnitudes = np.empty((bulge_disk.shape[0], len(bands)), dtype=np.float64)
    for k, band_name in enumerate(bands):
        column = Config.COSMOS2025_BAND_TO_CATALOG_COLUMN[band_name]
        magnitudes[:, k] = np.asarray(bulge_disk[f"mag_model_{component}_{column}"], dtype=np.float64)
    return magnitudes


def _read_master(path: str) -> _MasterRows:
    with fits.open(path, memmap=True) as hdul:
        photo = _table(hdul, Config.COSMOS2025_HDU_PHOTOMETRY)
        lephare = _table(hdul, Config.COSMOS2025_HDU_LEPHARE)
        bulge_disk = _table(hdul, Config.COSMOS2025_HDU_BD)
        return _MasterRows(
            catalog_id=np.asarray(photo["id"], dtype=np.int64),
            ra_deg=np.asarray(photo["ra"], dtype=np.float64),
            dec_deg=np.asarray(photo["dec"], dtype=np.float64),
            flag_star=np.asarray(photo["flag_star"], dtype=np.int32),
            flag_blend=np.asarray(photo["flag_blend"], dtype=np.int32),
            warn_flag=np.asarray(photo["warn_flag"], dtype=np.int32),
            z_phot=np.asarray(lephare["zfinal"], dtype=np.float64),
            object_type=np.asarray(lephare["type"], dtype=np.int32),
            disk_re_arcsec=np.asarray(bulge_disk["disk_radius_deg"], dtype=np.float64) * 3600.0,
            bulge_re_arcsec=np.asarray(bulge_disk["bulge_radius_deg"], dtype=np.float64) * 3600.0,
            disk_q=np.asarray(bulge_disk["disk_axratio"], dtype=np.float64),
            bulge_q=np.asarray(bulge_disk["bulge_axratio"], dtype=np.float64),
            angle_deg=np.asarray(bulge_disk["angle_bd"], dtype=np.float64),
            fit_chi2=np.asarray(bulge_disk["fmf_b+d_chi2"], dtype=np.float64),
            mag_bulge=_band_magnitudes(bulge_disk, "bulge"),
            mag_disk=_band_magnitudes(bulge_disk, "disk"),
        )


def _brighter_than(rows: _MasterRows, max_mag: float) -> np.ndarray:
    """Whether the VIS light of bulge and disk together is brighter than ``max_mag``.

    HST F814W stands for VIS.
    """
    vis = Config.LR_INPUT_BAND_NAMES.index("VIS")
    bulge, disk = rows.mag_bulge[:, vis], rows.mag_disk[:, vis]
    finite = np.isfinite(bulge) & np.isfinite(disk)
    with np.errstate(invalid="ignore"):
        total = np.where(finite,
                         np.nan_to_num(ab_mag_to_electrons(bulge, Config.BAND_VIS), nan=0.0)
                         + np.nan_to_num(ab_mag_to_electrons(disk, Config.BAND_VIS), nan=0.0),
                         0.0)
        magnitude = electrons_to_ab_mag(np.maximum(total, 1e-30), Config.BAND_VIS)
    return finite & (magnitude < max_mag)


def _usable(rows: _MasterRows, max_bd_chi2: float, max_mag: float) -> np.ndarray:
    """Which rows are galaxies with clean flags, finite light and shape, a good fit and enough light."""
    finite_mag = np.isfinite(rows.mag_bulge).all(axis=1) & np.isfinite(rows.mag_disk).all(axis=1)
    finite_geometry = (
        np.isfinite(rows.disk_re_arcsec) & np.isfinite(rows.bulge_re_arcsec)
        & np.isfinite(rows.disk_q) & np.isfinite(rows.bulge_q) & np.isfinite(rows.angle_deg)
        & (rows.disk_re_arcsec > 0) & (rows.bulge_re_arcsec > 0)
        & (rows.disk_q > 0) & (rows.disk_q <= 1.0) & (rows.bulge_q > 0) & (rows.bulge_q <= 1.0)
    )
    good_fit = np.isfinite(rows.fit_chi2) & (rows.fit_chi2 < max_bd_chi2)
    is_galaxy = (rows.object_type == 0) & np.isfinite(rows.z_phot) & (rows.z_phot > 0.0)
    clean = (rows.flag_star == 0) & (rows.flag_blend == 0) & (rows.warn_flag == 0)
    return finite_mag & finite_geometry & good_fit & _brighter_than(rows, max_mag) & is_galaxy & clean


def _band_electrons(magnitudes: np.ndarray) -> np.ndarray:
    """Electrons of the whole stack for magnitudes with one column per band."""
    electrons = np.empty_like(magnitudes)
    for k, band_name in enumerate(Config.LR_INPUT_BAND_NAMES):
        electrons[:, k] = ab_mag_to_electrons(magnitudes[:, k], Config.get_band(band_name))
    return electrons


class Cosmos2025Catalog(CosmosCatalog):
    """The usable galaxies of the COSMOS2025 v1.1 master catalog, as arrays in memory.

    The master file has 787 000 rows and 10 GB. It is read once, when the object is made. The cuts leave a
    few 100 000 galaxies.

    Parameters
    ----------
    path : str, optional
        The master FITS file.
    max_bd_chi2 : float, optional
        Largest reduced chi-squared of the fit of bulge and disk.
    max_mag : float, optional
        Faint limit of the VIS (HST F814W) magnitude of bulge and disk together. The default 25.0 is about
        the 5 sigma depth of the wide survey for an extended galaxy; fainter galaxies are below the noise.
    verbose : bool, optional
        Print how many galaxies stay.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    OSError
        If a table is missing in the file.
    """

    def __init__(
        self,
        path: str = Config.COSMOS2025_CATALOG_PATH,
        *,
        max_bd_chi2: float = 10.0,
        max_mag: float = 25.0,
        verbose: bool = True,
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"COSMOS2025 catalog not found at {path}. "
                f"Set Config.COSMOS2025_CATALOG_PATH to its location."
            )
        self.path = path
        self.max_bd_chi2 = float(max_bd_chi2)
        self.max_mag = float(max_mag)

        if verbose:
            print(f"[cosmos2025] loading {path} ...")
        rows = _read_master(path)
        mask = _usable(rows, self.max_bd_chi2, self.max_mag)

        self.catalog_id = rows.catalog_id[mask]
        self.ra_deg = rows.ra_deg[mask]
        self.dec_deg = rows.dec_deg[mask]
        self.z_phot = rows.z_phot[mask]
        self.disk_re_arcsec = rows.disk_re_arcsec[mask]
        self.bulge_re_arcsec = rows.bulge_re_arcsec[mask]
        self.disk_q = rows.disk_q[mask]
        self.bulge_q = rows.bulge_q[mask]
        # A synthetic scene has no sky orientation, so the angle of the catalog serves as the angle in the
        # image.
        self.angle_rad = np.deg2rad(rows.angle_deg[mask])
        self.bulge_flux_e = _band_electrons(rows.mag_bulge[mask])
        self.disk_flux_e = _band_electrons(rows.mag_disk[mask])

        if verbose:
            n_total = int(mask.size)
            n_kept = int(mask.sum())
            print(f"[cosmos2025] {n_kept}/{n_total} galaxies kept after quality cuts "
                  f"({100.0*n_kept/n_total:.1f}%)")

    def __len__(self) -> int:
        return int(self.catalog_id.size)

    def _row_to_params(self, i: int) -> GalaxyParams:
        return GalaxyParams(
            catalog_id        = int(self.catalog_id[i]),
            ra_deg            = float(self.ra_deg[i]),
            dec_deg           = float(self.dec_deg[i]),
            z_phot            = float(self.z_phot[i]),
            angle_rad         = float(self.angle_rad[i]),
            bulge_r_e_arcsec  = float(self.bulge_re_arcsec[i]),
            bulge_axis_ratio  = float(self.bulge_q[i]),
            disk_r_e_arcsec   = float(self.disk_re_arcsec[i]),
            disk_axis_ratio   = float(self.disk_q[i]),
            bulge_flux_e      = _four_band_fluxes(self.bulge_flux_e[i]),
            disk_flux_e       = _four_band_fluxes(self.disk_flux_e[i]),
        )

    def sample_galaxy(self, rng: np.random.Generator) -> GalaxyParams:
        idx = int(rng.integers(0, len(self)))
        return self._row_to_params(idx)

    # ------------------------------------------------------------------ #
    # Fast (de)serialisation of the *filtered* catalog
    # ------------------------------------------------------------------ #
    def save_filtered_npz(self, path: str) -> None:
        """Persist the post-quality-cut arrays to a compact ``.npz`` so workers
        can reload the catalog without re-parsing the 10 GB master FITS."""
        np.savez(
            path,
            max_mag=np.float64(self.max_mag),
            max_bd_chi2=np.float64(self.max_bd_chi2),
            **{k: getattr(self, k) for k in _FILTERED_ARRAYS},
        )

    @classmethod
    def from_filtered_npz(cls, path: str, *, verbose: bool = True
                          ) -> Cosmos2025Catalog:
        """Reconstruct a catalog from a :meth:`save_filtered_npz` file — no
        FITS read, no quality cuts (already applied). Bypasses ``__init__``."""
        obj = cls.__new__(cls)        # skip the heavy FITS-reading __init__
        with np.load(path) as data:
            for k in _FILTERED_ARRAYS:
                setattr(obj, k, data[k])
            obj.max_mag = float(data["max_mag"])
            obj.max_bd_chi2 = float(data["max_bd_chi2"])
        obj.path = path
        if verbose:
            print(f"[cosmos2025] loaded {len(obj)} pre-filtered galaxies "
                  f"from {path}")
        return obj


# ---------------------------------------------------------------------------
# Pre-filtered catalog cache (built once, read by every worker)
# ---------------------------------------------------------------------------

def _filtered_cache_path(fits_path: str, max_mag: float, max_bd_chi2: float,
                         cache_dir: str | None = None) -> str:
    base = cache_dir or os.path.dirname(os.path.abspath(fits_path)) or "."
    stem = os.path.splitext(os.path.basename(fits_path))[0]
    return os.path.join(base, f"{stem}.filtered_mag{max_mag:g}_chi{max_bd_chi2:g}.npz")


def ensure_prefiltered_catalog(
    fits_path: str | None = None, *,
    max_mag: float = 25.0, max_bd_chi2: float = 10.0,
    cache_dir: str | None = None, verbose: bool = True,
) -> str:
    """Return a path to a small ``.npz`` holding the *filtered* COSMOS2025
    catalog, building it from the master FITS only when no fresh cache exists.

    The full 10 GB FITS is read **once** (here, in the parent) instead of once
    per parallel worker per subset; workers then reload the few-MB ``.npz`` in
    milliseconds. The cache is keyed by the cut parameters and invalidated when
    the source FITS is newer. If ``fits_path`` is already a ``.npz`` it is
    returned unchanged.
    """
    p = fits_path or Config.COSMOS2025_CATALOG_PATH
    if str(p).endswith(".npz"):
        return p
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"COSMOS2025 catalog not found at {p}. Place the master catalog "
            f"there (Shuntov+ 2025) or set Config.COSMOS2025_CATALOG_PATH.")
    npz = _filtered_cache_path(p, max_mag, max_bd_chi2, cache_dir)
    if os.path.isfile(npz) and os.path.getmtime(npz) >= os.path.getmtime(p):
        return npz                                  # fresh cache → reuse
    cat = Cosmos2025Catalog(path=p, max_mag=max_mag,
                            max_bd_chi2=max_bd_chi2, verbose=verbose)
    try:
        npz = _atomic_save_filtered(cat, npz)
    except OSError:                                  # cache dir not writable
        npz = _atomic_save_filtered(
            cat, _filtered_cache_path(p, max_mag, max_bd_chi2,
                                      tempfile.gettempdir()))
    if verbose:
        print(f"[cosmos2025] pre-filtered {len(cat)} galaxies → {npz}")
    return npz


def _atomic_save_filtered(cat: Cosmos2025Catalog, npz: str) -> str:
    os.makedirs(os.path.dirname(npz) or ".", exist_ok=True)
    tmp = npz + ".tmp.npz"
    cat.save_filtered_npz(tmp)
    os.replace(tmp, npz)
    return npz


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def open_cosmos2025(
    path: str | None = None,
    **kwargs,
) -> CosmosCatalog:
    """Open the COSMOS2025 catalog. The catalog is mandatory.

    If ``path`` (or :attr:`Config.COSMOS2025_CATALOG_PATH`) does not exist
    on disk, this raises :class:`FileNotFoundError` rather than falling
    back to a synthetic catalog — the pipeline relies on real photometry
    and morphology and must not be run without it.

    A ``.npz`` path is read as a pre-filtered catalog
    (:meth:`Cosmos2025Catalog.from_filtered_npz`) — the fast path workers use.
    """
    p = path or Config.COSMOS2025_CATALOG_PATH
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"COSMOS2025 catalog not found at {p}. Place the master "
            f"catalog there (Shuntov+ 2025, arXiv:2506.03243) or set "
            f"Config.COSMOS2025_CATALOG_PATH to its location."
        )
    if str(p).endswith(".npz"):
        return Cosmos2025Catalog.from_filtered_npz(
            p, verbose=bool(kwargs.get("verbose", True)))
    return Cosmos2025Catalog(path=p, **kwargs)
