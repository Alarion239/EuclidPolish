"""Which wings the measured kernels get when they are loaded.

``as_measured`` leaves the kernels as they are in the files, with the flat pedestal of the star cutouts.
``halo_matched`` subtracts that pedestal (:mod:`euclid_polish.psf.wings`) with the halo shape measured on
bright DR1 stars. On the 44 training kernels per band, the light beyond 5.5 arcsec goes from 5.6 / 8.8 / 8.7 /
9.3% (VIS / Y / J / H) to 1.1 / 2.1 / 2.2 /
2.3%; the measured halo and spikes, with the same taper, hold 1.3 / 2.2 / 2.5 / 2.8%.
"""

from __future__ import annotations

from euclid_polish.psf.core import PSF_TAPER_INNER_FRAC, PSF_TAPER_OUTER_FRAC
from euclid_polish.psf.wings import AS_MEASURED
from euclid_polish.sky.observation.far_field import FarFieldBand, far_field_flux, load_far_field_params

HALO_MATCHED = "halo_matched"

#: The choices of :func:`psf_wing_laws`.
PSF_WINGS = (AS_MEASURED, HALO_MATCHED)


def psf_wing_laws(wings: str) -> dict[str, FarFieldBand] | None:
    """The ``wing_laws`` of the loaders of :mod:`euclid_polish.psf.psf_library` for a choice of wings.

    Parameters
    ----------
    wings : {"as_measured", "halo_matched"}

    Returns
    -------
    dict of str to FarFieldBand, or None
        The halo law of every band, or ``None`` to leave the kernels as measured.

    Raises
    ------
    ValueError
        If ``wings`` is not one of the choices.
    """
    if wings == AS_MEASURED:
        return None
    if wings == HALO_MATCHED:
        return load_far_field_params().bands
    raise ValueError(f"psf_wings must be one of {', '.join(PSF_WINGS)}, got {wings!r}")


def expected_light_beyond(band: str, radius_arcsec: float, half_side_arcsec: float) -> float:
    """Share of the light of a bright star beyond a radius, as a loaded kernel should have it.

    Halo and spikes of the measured law, times the taper that
    :meth:`~euclid_polish.psf.PSF.background_cleaned` puts on a stamp.

    Parameters
    ----------
    band : str
    radius_arcsec : float
        At least 3 arcsec, where the law starts, and inside the taper.
    half_side_arcsec : float
        Half the side of the stamp.
    """
    params = load_far_field_params()
    law = params.bands[band]
    taper = PSF_TAPER_INNER_FRAC * half_side_arcsec, PSF_TAPER_OUTER_FRAC * half_side_arcsec
    if not law.r_arcsec[0] <= radius_arcsec < taper[0]:
        raise ValueError(f"the radius must be from {law.r_arcsec[0]:g} to {taper[0]:.2f} arcsec, "
                         f"got {radius_arcsec:g}")
    beyond = far_field_flux(law, params, radius_arcsec, radius_arcsec + 1e-3)
    return beyond - far_field_flux(law, params, *taper)


__all__ = ["AS_MEASURED", "HALO_MATCHED", "PSF_WINGS", "expected_light_beyond", "psf_wing_laws"]
