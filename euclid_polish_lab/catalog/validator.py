"""FITS file validation utilities used by the cutout downloader."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.image.wcs import FitsWCS, angular_separation_arcsec


class FitsValidator:
    """Validates FITS cutout files for integrity, data quality, and WCS position."""

    def __init__(
        self,
        min_shape: int = 10,
        zero_tolerance: float = 1e-10,
        constant_tolerance: float = 1e-10
    ):
        self.min_shape = min_shape
        self.zero_tolerance = zero_tolerance
        self.constant_tolerance = constant_tolerance

    def validate_basic_integrity(self, filepath: str) -> tuple[bool, str | None]:
        """Return ``(True, None)`` iff the file opens, is 2D, non-trivial, and finite."""
        try:
            with fits.open(filepath) as hdul:
                data = self._extract_data(hdul)
                if data is None:
                    return False, "No data found in any HDU"
                if data.ndim != 2:
                    return False, f"Invalid dimensions: {data.ndim}D (expected 2D)"
                if data.shape[0] < self.min_shape or data.shape[1] < self.min_shape:
                    return False, f"Invalid shape: {data.shape} (too small)"
                if np.any(np.isnan(data)):
                    return False, f"Contains {np.sum(np.isnan(data))} NaN values"
                if np.any(np.isinf(data)):
                    return False, f"Contains {np.sum(np.isinf(data))} Inf values"
                if np.all(np.abs(data) < self.zero_tolerance):
                    return False, "All values are zero"
                if np.all(np.abs(data - data.flat[0]) < self.constant_tolerance):
                    return False, "All values are identical (constant image)"
                return True, None
        except fits.VerifyError as e:
            return False, f"FITS verification error: {e}"
        except OSError as e:
            return False, f"File read error: {e}"
        except Exception as e:
            return False, f"Unexpected error: {e}"

    def validate_cutout(
        self,
        filepath: str,
        expected_ra: float,
        expected_dec: float,
        tolerance_arcsec: float = 0.5
    ) -> tuple[bool, str | None]:
        """Check the integrity of a cutout and the sky position of its center.

        Parameters
        ----------
        filepath : str
            The cutout FITS file.
        expected_ra, expected_dec : float
            Requested position, degrees.
        tolerance_arcsec : float
            Largest accepted distance between the image center and that position.

        Returns
        -------
        tuple of (bool, str or None)
            ``(True, None)``, or ``False`` with the reason. A file without a sky
            projection passes: there is no position to compare.
        """
        is_valid, error_msg = self.validate_basic_integrity(filepath)
        if not is_valid:
            return False, error_msg
        try:
            center = self._center(filepath)
        except Exception as e:
            return False, f"WCS validation error: {e}"
        if center is not None:
            sep = angular_separation_arcsec(*center, expected_ra, expected_dec)
            if sep >= tolerance_arcsec:
                return False, f"Center displaced: {sep:.2f} arcsec from expected"
        return True, None

    def get_center(self, filepath: str) -> tuple[float, float] | None:
        """Sky position of the image center, as ``(ra, dec)`` in degrees.

        Returns ``None`` when the file cannot be read or has no sky projection.
        """
        try:
            return self._center(filepath)
        except Exception:
            return None

    def _center(self, filepath: str) -> tuple[float, float] | None:
        with fits.open(filepath) as hdul:
            hdus: list[Any] = list(hdul)
            hdu = next((hdu for hdu in hdus if hdu.is_image and len(hdu.shape) == 2), None)
            return None if hdu is None else FitsWCS.from_header(hdu.header).center(hdu.shape)

    def get_data(self, filepath: str) -> np.ndarray | None:
        """Safely return the first non-empty data array from a FITS file."""
        try:
            with fits.open(filepath) as hdul:
                return self._extract_data(hdul)
        except Exception:
            return None

    def _extract_data(self, hdul) -> np.ndarray | None:
        """Return the first HDU with non-empty data, or None."""
        for hdu in hdul:
            if hdu.data is not None and hasattr(hdu.data, 'size') and hdu.data.size > 0:
                return hdu.data
        return None
