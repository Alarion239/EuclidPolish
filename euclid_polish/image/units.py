"""Pixels in electrons, whatever container and unit they come in."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy import units as u
from astropy.nddata import CCDData

__all__ = ["electron_array", "electron_factor"]

# Spellings of the electron that FITS files use and astropy does not parse.
_ELECTRON_NAMES = ("electrons", "e-", "e")

_USE_CUTOUT_READER = (
    "for an archive cutout in ADU/s use euclid_polish.image.euclid.read_euclid_cutouts, "
    "which converts with MAGZERO")


def electron_factor(unit: Any, *, source: str) -> float:
    """Factor that turns pixels in ``unit`` into electrons.

    Parameters
    ----------
    unit : str, astropy unit or None
        Unit of the pixels. None means that it is not known.
    source : str
        Where the pixels come from, for the error message.

    Raises
    ------
    ValueError
        If the unit is unknown or cannot be parsed.
    astropy.units.UnitConversionError
        If the unit is not convertible to electrons. This is a ValueError too.
    """
    if unit is None:
        raise ValueError(f"{source}: the pixel unit is unknown (no BUNIT); pass unit=, or "
                         f"{_USE_CUTOUT_READER}")
    if isinstance(unit, str) and unit.strip().lower() in _ELECTRON_NAMES:
        return 1.0
    message = f"{source}: the pixel unit {str(unit)!r} is not electrons; {_USE_CUTOUT_READER}"
    try:
        return float(np.asarray(u.Unit(unit).to(u.electron), dtype=np.float64))
    except u.UnitConversionError as error:
        raise u.UnitConversionError(message) from error
    except (ValueError, TypeError) as error:
        raise ValueError(message) from error


def electron_array(values: Any, *, what: str = "data") -> np.ndarray:
    """Pixels as a plain array in electrons, with NaN for masked ones.

    Parameters
    ----------
    values : array_like, astropy Quantity, astropy CCDData or masked array
        Pixels. Without a unit they count as electrons.
    what : str, optional
        Name of the pixels, for the error message.

    Returns
    -------
    ndarray
        ``values`` itself if it is an unmasked floating-point array without a unit, else a float32 array.

    Raises
    ------
    astropy.units.UnitConversionError
        If the unit is not convertible to electrons. This is a ValueError.
    ValueError
        If the unit is missing or cannot be parsed.

    Examples
    --------
    >>> electron_array(np.array([1, 2]) * 1000 * u.electron)
    array([1000., 2000.], dtype=float32)
    """
    mask = getattr(values, "mask", None)
    if isinstance(values, u.Quantity | CCDData):
        factor = electron_factor(values.unit, source=what)
        values = np.asarray(values.data if isinstance(values, CCDData) else values.value)
        pixels = np.asarray(values if factor == 1.0 else values * factor, dtype=np.float32)
    elif mask is None and isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.floating):
        return values
    else:
        pixels = np.asarray(values, dtype=np.float32)
    if mask is None:
        return pixels
    return np.where(np.broadcast_to(mask, pixels.shape), np.float32(np.nan), pixels)
