"""
Per-band PSF loading and management.

The PSF extraction pipeline (:mod:`euclid_polish_lab.psf.psf_extractor`) is
band-agnostic — it takes a directory of star cutouts and produces an
empirical ePSF as a single normalized FITS file. To support the multi-band
forward model we just need a thin wrapper that, given a band name, returns
the appropriate PSF:

  1. If an empirical ePSF file exists at the configured per-band path,
     load it and (optionally) resample it onto the HR grid.
  2. Otherwise raise :class:`FileNotFoundError`. The Gaussian at the band's
     nominal FWHM is only an opt-in fallback: ``require_empirical=False``, or
     ``EUCLID_POLISH_ALLOW_PSF_FALLBACK=1`` (the test suite sets it). A
     deleted PSF file must not turn a calibrated run into a Gaussian one.

Two flows fit the same scheme — the interactive CLI (``python main.py`` →
Euclid Operations → "Extract PSF (per band)", reading star cutouts from
:meth:`Config.cutout_dir_for_band`, e.g. ``data/euclid_stars/cutouts/Y_E``)
and the batch ``scripts/extract_all_band_psfs.py`` — and the resulting FITS
goes to ``data/euclid_psf/euclid_psf_Y.fits`` (the path is computed from
:attr:`BandConfig.psf_fits_filename`).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

from astropy.io import fits

from euclid_polish.config import BandConfig, Config
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF
from euclid_polish.psf.core import PSF_HALF_SUPPORT_FWHM_FACTOR, PSF_MIN_HALF_PIXELS
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.wings import HaloLaw
from euclid_polish.settings import get_settings, variable_of

#: Environment switch that re-allows the PSF fallbacks (a Gaussian for a band
#: with no ePSF file; unrotated cluster sets for training with no rotation
#: pool). Production never sets it; ``tests/conftest.py`` does, because a clean
#: checkout has no ``data/``.
PSF_FALLBACK_ENV = variable_of("allow_psf_fallback")


def psf_fallback_allowed() -> bool:
    """True only when the setting ``allow_psf_fallback`` is on, as :data:`PSF_FALLBACK_ENV` can turn it on."""
    return get_settings().allow_psf_fallback


def _strict(require_empirical: bool | None) -> bool:
    """Resolve a loader's ``require_empirical``: ``None`` means strict
    unless :func:`psf_fallback_allowed`."""
    if require_empirical is None:
        return not psf_fallback_allowed()
    return bool(require_empirical)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def psf_path_for_band(band: BandConfig, psf_dir: str | os.PathLike[str] | None = None) -> str:
    """Return the canonical file path for ``band``'s empirical ePSF FITS; ``psf_dir`` defaults to the
    setting ``euclid_psf_dir`` now."""
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    return os.path.join(psf_dir, band.psf_fits_filename)


# ---------------------------------------------------------------------------
# Per-band kernel sizing (single source of truth)
# ---------------------------------------------------------------------------

def psf_half_pixels_for_band(
    band: BandConfig, pixel_scale: float = EUCLID.hr_scale_arcsec,
) -> int:
    """Half-side of ``band``'s PSF kernel in pixels at ``pixel_scale``.

    Driven by :data:`~euclid_polish.psf.core.PSF_HALF_SUPPORT_FWHM_FACTOR`:
        half = max(PSF_MIN_HALF_PIXELS,
                   ceil(factor × fwhm / pixel_scale))

    The full kernel side is ``2 × half + 1`` (always odd, so the center
    pixel sits on the centroid).
    """
    if pixel_scale <= 0:
        raise ValueError(f"pixel_scale must be positive, got {pixel_scale}")
    factor = float(PSF_HALF_SUPPORT_FWHM_FACTOR)
    half = int(math.ceil(factor * band.psf_fwhm_arcsec / pixel_scale))
    return max(int(PSF_MIN_HALF_PIXELS), half)


def psf_side_pixels_for_band(
    band: BandConfig, pixel_scale: float = EUCLID.hr_scale_arcsec,
) -> int:
    """Full odd kernel side ``2 × half + 1`` for ``band`` at ``pixel_scale``."""
    return 2 * psf_half_pixels_for_band(band, pixel_scale) + 1


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _halo_law(band: BandConfig, wing_laws: Mapping[str, HaloLaw]) -> HaloLaw:
    if band.name not in wing_laws:
        raise ValueError(f"no halo law for band {band.name} (given: {', '.join(wing_laws) or 'none'})")
    return wing_laws[band.name]


def make_gaussian_psf(
    fwhm_arcsec: float, pixel_scale: float, *, size: int | None = None,
) -> PSF:
    """Build a unit-sum Gaussian kernel. Same as :meth:`PSF.gaussian`, with ``size`` by keyword."""
    return PSF.gaussian(fwhm_arcsec, pixel_scale, size)


def load_band_psf(
    band: BandConfig,
    *,
    target_pixel_scale: float = EUCLID.hr_scale_arcsec,
    psf_dir: str | os.PathLike[str] | None = None,
    require_empirical: bool | None = None,
    wing_laws: Mapping[str, HaloLaw] | None = None,
) -> PSF:
    """Return the best available PSF for ``band`` at ``target_pixel_scale``.

    Resolution order:

      1. ``psf_dir / band.psf_fits_filename`` exists → load it, normalize,
         clean background, resample to ``target_pixel_scale`` if needed.
      2. Otherwise raise :class:`FileNotFoundError`, unless the fallback is
         allowed (``require_empirical=False``, or ``None`` with
         :func:`psf_fallback_allowed`): then a Gaussian PSF at
         ``band.psf_fwhm_arcsec``.

    ``wing_laws``, the halo of real stars by band name, removes the flat pedestal of a measured kernel
    (:meth:`PSF.halo_matched`). By default the kernel keeps it. The choice ``halo_matched`` of
    :func:`euclid_polish.sky.observation.psf_wings.psf_wing_laws` gives the measured laws.
    """
    path = psf_path_for_band(band, psf_dir)
    if os.path.isfile(path):
        # Use whatever size was produced at extraction time — the extractor
        # is the single source of truth for empirical-PSF dimensions.
        psf = PSF.from_fits(path)
        if wing_laws is not None:
            psf = psf.halo_matched(_halo_law(band, wing_laws))
        psf = psf.background_cleaned()
        return psf.resampled_to(target_pixel_scale)

    if _strict(require_empirical):
        raise FileNotFoundError(
            f"No empirical PSF for band {band.name} at {path}. "
            f"Run `python scripts/extract_all_band_psfs.py --bands {band.name}`; "
            f"a Gaussian fallback needs require_empirical=False or "
            f"{PSF_FALLBACK_ENV}=1."
        )
    # Gaussian fallback: size auto-derived from FWHM (the band's
    # ``psf_fwhm_arcsec`` × ``PSF_HALF_SUPPORT_FWHM_FACTOR``).
    target_side = psf_side_pixels_for_band(band, target_pixel_scale)
    return make_gaussian_psf(band.psf_fwhm_arcsec, target_pixel_scale,
                             size=target_side)


def load_all_band_psfs(
    *,
    target_pixel_scale: float = EUCLID.hr_scale_arcsec,
    psf_dir: str | os.PathLike[str] | None = None,
    require_empirical: bool | None = None,
    wing_laws: Mapping[str, HaloLaw] | None = None,
) -> dict[str, PSF]:
    """Load PSFs for every band in :attr:`Config.BANDS`.

    Returned dict is keyed by band name (``'VIS'`` etc.) and is ready to
    pass to :class:`euclid_polish.sky.observation.observation_simulator.ObservationSimulator`.
    ``wing_laws`` as in :func:`load_band_psf`.
    """
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    return {
        band.name: load_band_psf(
            band,
            target_pixel_scale=target_pixel_scale,
            psf_dir=psf_dir,
            require_empirical=require_empirical,
            wing_laws=wing_laws,
        )
        for band in Config.BANDS
    }


# ---------------------------------------------------------------------------
# PSF *sets* (position-dependent ensembles)
# ---------------------------------------------------------------------------

def load_band_psf_set(
    band: BandConfig,
    *,
    target_pixel_scale: float = EUCLID.hr_scale_arcsec,
    psf_dir: str | os.PathLike[str] | None = None,
    require_empirical: bool | None = None,
    wing_laws: Mapping[str, HaloLaw] | None = None,
) -> PSFSet:
    """Return the position-dependent :class:`PSFSet` for ``band``.

    Resolution order mirrors :func:`load_band_psf`:

      1. ``psf_dir / band.psf_fits_filename`` exists → ``PSFSet.from_fits``
         (reads the K cluster PSFs from the multi-extension file; a legacy
         single-PSF FITS loads as a 1-element set), resampled to
         ``target_pixel_scale``.
      2. Otherwise raise, unless the fallback is allowed (as
         :func:`load_band_psf`): then a Gaussian wrapped as a **1-element** set.

    A 1-element set always yields its single PSF (the cluster pick in
    :meth:`PSFSet.draw_sample` is deterministic; only the shared roll / warp
    vary), so callers can always treat a band uniformly as a set.
    ``wing_laws`` as in :func:`load_band_psf`.
    """
    path = psf_path_for_band(band, psf_dir)
    if os.path.isfile(path):
        # background_cleaned applies the radial cosine edge taper while
        # preserving faint wings; the Gaussian fallback is analytically clean.
        psf_set = PSFSet.from_fits(path)
        if wing_laws is not None:
            psf_set = psf_set.halo_matched(_halo_law(band, wing_laws))
        return psf_set.background_cleaned().resampled_to(target_pixel_scale)

    if _strict(require_empirical):
        raise FileNotFoundError(
            f"No empirical PSF for band {band.name} at {path}. "
            f"Run the extraction step; a Gaussian fallback needs "
            f"require_empirical=False or {PSF_FALLBACK_ENV}=1."
        )
    target_side = psf_side_pixels_for_band(band, target_pixel_scale)
    gaussian = make_gaussian_psf(band.psf_fwhm_arcsec, target_pixel_scale,
                                 size=target_side)
    return PSFSet.from_psfs([gaussian])


def load_all_band_psf_sets(
    *,
    target_pixel_scale: float = EUCLID.hr_scale_arcsec,
    psf_dir: str | os.PathLike[str] | None = None,
    require_empirical: bool | None = None,
    wing_laws: Mapping[str, HaloLaw] | None = None,
) -> dict[str, PSFSet]:
    """Load a :class:`PSFSet` for every band in :attr:`Config.BANDS`.

    Ready to pass to :class:`euclid_polish.sky.observation.observation_simulator.ObservationSimulator`
    as ``psf_sets_by_band`` so generation draws one random cluster PSF per scene
    (optionally roll-rotated; no blending). ``wing_laws`` as in :func:`load_band_psf`.
    """
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    return {
        band.name: load_band_psf_set(
            band,
            target_pixel_scale=target_pixel_scale,
            psf_dir=psf_dir,
            require_empirical=require_empirical,
            wing_laws=wing_laws,
        )
        for band in Config.BANDS
    }


# ---------------------------------------------------------------------------
# Inventory (for the CLI to report which bands have empirical PSFs)
# ---------------------------------------------------------------------------

def psf_inventory(psf_dir: str | os.PathLike[str] | None = None) -> dict[str, str | None]:
    """Report which bands currently have an empirical PSF on disk.

    Returns ``{band_name: path or None}``. ``None`` means no ePSF: loading
    that band raises unless the Gaussian fallback is allowed. Useful for CLI
    introspection.
    """
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    out: dict[str, str | None] = {}
    for band in Config.BANDS:
        path = psf_path_for_band(band, psf_dir)
        out[band.name] = path if os.path.isfile(path) else None
    return out


def psf_kinds(psf_dir: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """``{band_name: "empirical" | "gaussian"}``: which kernel a generation run
    reading ``psf_dir`` convolves each band with (recorded in the records'
    provenance, so Synthetic › PSF can say what the last run used)."""
    return {name: ("empirical" if path else "gaussian")
            for name, path in psf_inventory(psf_dir).items()}


def any_signed_kernel(psf_dir: str | os.PathLike[str] | None = None) -> bool:
    """Whether the kernels of a band in ``psf_dir`` are marked :attr:`~euclid_polish.psf.PSF.signed`."""
    return any(bool(fits.getheader(path).get("SIGNED", False))
               for path in psf_inventory(psf_dir).values() if path)
