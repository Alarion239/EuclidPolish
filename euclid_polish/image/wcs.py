"""The celestial WCS of an :class:`~euclid_polish.image.core.Image`, kept as FITS cards.

``FitsWCS`` stores the cards exactly as they were read, so a rotated CD or PC
matrix, ``LONPOLE``, ``RADESYS`` and SIP terms survive a read, a crop, a x2
magnification and a write. Use :attr:`Image.wcs` for an ``astropy`` object.

This module also holds the one angular-separation formula of the package.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, Sip
from astropy.wcs.utils import proj_plane_pixel_scales

# Scalar field -> FITS card, in the order the cards are written.
_SCALAR_CARDS = {
    "crpix1": "CRPIX1", "crpix2": "CRPIX2",
    "crval1": "CRVAL1", "crval2": "CRVAL2",
    "cd1_1": "CD1_1", "cd1_2": "CD1_2", "cd2_1": "CD2_1", "cd2_2": "CD2_2",
    "cdelt1": "CDELT1", "cdelt2": "CDELT2",
    "ctype1": "CTYPE1", "ctype2": "CTYPE2",
    "cunit1": "CUNIT1", "cunit2": "CUNIT2",
}

# The other cards that define the sky projection of axes 1 and 2. Axis 3 is
# the band axis of a saved cube and has no place here.
_EXTRA_CARD = re.compile(
    r"^(?:PC[12]_[12]|CROTA[12]|P[VS][12]_\d+"
    r"|(?:A|B|AP|BP)_(?:\d+_\d+|ORDER|DMAX)"
    r"|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX|WCSNAME)$")
_SIP_TERM = re.compile(r"^(?:A|B|AP|BP)_(\d+)_(\d+)$")
_SIP_CARD = re.compile(r"^(?:A|B|AP|BP)_(?:\d+_\d+|ORDER|DMAX)$")
_PV_CARD = re.compile(r"^PV[12]_\d+$")
_MATRIX_OR_ROTATION = re.compile(r"^(?:PC[12]_[12]|CROTA[12])$")

# Pixels may differ from square by this fraction before one scale is refused.
_SQUARE_TOLERANCE = 0.01


@dataclass
class FitsWCS:
    """The celestial WCS cards of a two-dimensional image.

    Every field is optional; an instance with nothing set means "no WCS".

    Parameters
    ----------
    crpix1, crpix2 : float, optional
        Reference pixel (FITS convention: the first pixel center is 1).
    crval1, crval2 : float, optional
        Sky position of the reference pixel, degrees.
    cd1_1, cd1_2, cd2_1, cd2_2 : float, optional
        CD matrix, degrees per pixel.
    cdelt1, cdelt2 : float, optional
        Pixel scales, degrees per pixel, for a header without a CD matrix.
    ctype1, ctype2 : str, optional
        Axis types, for example ``"RA---TAN"``.
    cunit1, cunit2 : str, optional
        Axis units, usually ``"deg"``.
    extra : dict, optional
        Every other card that defines the projection, by FITS keyword: the PC
        matrix, ``LONPOLE``, ``RADESYS``, ``PVi_m`` and SIP terms.
    """

    crpix1: float | None = None
    crpix2: float | None = None
    crval1: float | None = None
    crval2: float | None = None
    cd1_1: float | None = None
    cd1_2: float | None = None
    cd2_1: float | None = None
    cd2_2: float | None = None
    cdelt1: float | None = None
    cdelt2: float | None = None
    ctype1: str | None = None
    ctype2: str | None = None
    cunit1: str | None = None
    cunit2: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_header(cls, header: fits.Header | Mapping[str, Any]) -> FitsWCS:
        """Take the celestial WCS cards from a FITS header (missing ones stay ``None``)."""
        # Only the cards of the WCS are read: reading a damaged card raises, whatever it describes.
        extra = {
            key: header[key] for key in header
            if _EXTRA_CARD.match(key) and not isinstance(header[key], fits.card.Undefined)
        }
        scalars: dict[str, Any] = {
            name: header.get(card) for name, card in _SCALAR_CARDS.items()}
        return cls(**scalars, extra=extra)

    @classmethod
    def from_wcs(cls, wcs: WCS) -> FitsWCS:
        """The cards of an astropy WCS.

        Raises
        ------
        ValueError
            If ``wcs`` has no celestial axes, or carries lookup-table
            distortions, which header cards cannot hold.
        """
        if not wcs.has_celestial:
            raise ValueError("the WCS has no celestial axes")
        if any(table is not None
               for table in (wcs.cpdis1, wcs.cpdis2, wcs.det2im1, wcs.det2im2)):
            raise ValueError("a WCS with lookup-table distortions cannot be stored as header cards")
        planar = wcs if wcs.naxis == 2 else wcs.celestial
        # relax=True is what makes astropy write the SIP terms.
        return cls.from_header(planar.to_header(relax=planar.sip is not None))

    @classmethod
    def coerced(cls, wcs: FitsWCS | WCS) -> FitsWCS:
        """``wcs`` itself, or the cards of an astropy WCS as :meth:`from_wcs` gives them."""
        if isinstance(wcs, cls):
            return wcs
        if isinstance(wcs, WCS):
            return cls.from_wcs(wcs)
        raise TypeError(f"a WCS must be an astropy.wcs.WCS or a FitsWCS, got {type(wcs).__name__}")

    def to_header(self) -> fits.Header:
        """A new FITS header holding the cards that are set."""
        header = fits.Header()
        for name, card in _SCALAR_CARDS.items():
            value = getattr(self, name)
            if value is not None:
                header[card] = value
        for card, value in self.extra.items():
            header[card] = value
        return header

    def to_wcs(self) -> WCS | None:
        """The astropy WCS, or ``None`` when the cards describe no sky projection."""
        if not (self.ctype1 and self.ctype2):
            return None
        wcs = WCS(self.to_header())
        return wcs if wcs.has_celestial else None

    def center(self, shape: tuple[int, int]) -> tuple[float, float] | None:
        """Sky position of the middle of an image.

        ``CRVAL`` is the position of the reference pixel, which can lie far outside
        a cutout: the Euclid archive may keep the center of the whole mosaic tile.

        Parameters
        ----------
        shape : tuple of int
            ``(H, W)`` of the image.

        Returns
        -------
        tuple of float, or None
            ``(ra, dec)`` in degrees, or ``None`` when the cards describe no sky
            projection or the center does not project.
        """
        wcs = self.to_wcs()
        if wcs is None:
            return None
        height, width = shape
        ra, dec = (float(value) for value in wcs.celestial.pixel_to_world_values(
            (width - 1) / 2.0, (height - 1) / 2.0))
        return (ra, dec) if math.isfinite(ra) and math.isfinite(dec) else None

    def pixel_scale_arcsec(self) -> float | None:
        """Pixel side in arcsec, or ``None`` when the cards do not give one.

        Raises
        ------
        ValueError
            If the pixels are not square.
        """
        has_scale = any(value is not None for value in (
            self.cd1_1, self.cd1_2, self.cd2_1, self.cd2_2, self.cdelt1, self.cdelt2))
        # FITS defaults a missing CDELT to 1 degree, which is never a real pixel.
        if not (has_scale or any(card.startswith("PC") for card in self.extra)):
            return None
        wcs = self.to_wcs()
        if wcs is None:
            return None
        x_scale, y_scale = proj_plane_pixel_scales(wcs) * 3600.0
        if abs(x_scale - y_scale) > _SQUARE_TOLERANCE * max(x_scale, y_scale):
            raise ValueError(
                f'the WCS has non-square pixels ({x_scale:.6g}" x {y_scale:.6g}")')
        # Headers keep about 12 digits: 0.1" comes back as 0.1000000000000008".
        return round(float(math.sqrt(x_scale * y_scale)), 9)

    def scaled(self, scale: float) -> FitsWCS:
        """The WCS of the same sky with ``scale`` times more pixels per side.

        ``scale=2`` fits a x2 super-resolved image, ``scale=1/2`` a 2x2 rebin.
        Pixel centers sit at integers, so the reference pixel moves to
        ``scale * CRPIX - (scale - 1) / 2``.
        """
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"scale must be finite and positive, got {scale!r}")
        if not (self.ctype1 and self.ctype2):
            return dataclasses.replace(self, extra=dict(self.extra))
        offset = (scale - 1.0) / 2.0
        extra = {card: _scaled_sip_value(card, value, scale) for card, value in self.extra.items()}
        changes: dict[str, Any] = {
            name: (getattr(self, name) or 0.0) * scale - offset for name in ("crpix1", "crpix2")}
        cd = {name: getattr(self, name) for name in ("cd1_1", "cd1_2", "cd2_1", "cd2_2")}
        if any(value is not None for value in cd.values()):
            changes.update({name: value / scale for name, value in cd.items() if value is not None})
        elif _has_pv_cards(extra) and (wcs := self.to_wcs()) is not None:
            extra = {card: value for card, value in extra.items() if not _MATRIX_OR_ROTATION.match(card)}
            extra.update({f"PC{i + 1}_{j + 1}": float(value)
                          for (i, j), value in np.ndenumerate(wcs.wcs.get_pc() / scale)})
        else:
            for name in ("cdelt1", "cdelt2"):
                value = getattr(self, name)
                changes[name] = (1.0 if value is None else value) / scale
        return dataclasses.replace(self, extra=extra, **changes)

    def shifted(self, x0: float, y0: float) -> FitsWCS:
        """The WCS of an image whose first pixel was pixel ``(x0, y0)`` (counted from 0)."""
        if not (self.ctype1 and self.ctype2):
            return dataclasses.replace(self, extra=dict(self.extra))
        return dataclasses.replace(
            self, crpix1=(self.crpix1 or 0.0) - x0, crpix2=(self.crpix2 or 0.0) - y0,
            extra=dict(self.extra))


def _has_pv_cards(cards: Iterable[str]) -> bool:
    """Whether ``cards`` may hold the polynomials of TPV, which act between the PC matrix and CDELT.

    Only a scaled PC matrix leaves their input unchanged; a scaled CDELT would rescale the distortion.
    The projection type does not tell: astropy also reads TAN with PV cards, as SCAMP writes it, as TPV.
    """
    return any(_PV_CARD.match(card) for card in cards)


def _scaled_sip_value(card: str, value: Any, scale: float) -> Any:
    """One SIP card after magnification; any other card is returned unchanged.

    A SIP polynomial maps pixel offsets to pixel offsets, so a term of total
    order ``n`` scales as ``scale ** (1 - n)``.
    """
    term = _SIP_TERM.match(card)
    if term:
        return value * scale ** (1 - int(term.group(1)) - int(term.group(2)))
    return value * scale if card.endswith("_DMAX") else value


def _scaled_sip(sip: Sip, scale: float) -> Sip:
    """The SIP distortion of an image magnified by ``scale``."""
    def scale_matrix(matrix: np.ndarray | None) -> np.ndarray | None:
        if matrix is None:
            return None
        i, j = np.indices(matrix.shape)
        return matrix * float(scale) ** (1 - i - j)

    crpix = np.asarray(sip.crpix) * scale - (scale - 1) / 2.0
    return Sip(scale_matrix(sip.a), scale_matrix(sip.b),
               scale_matrix(sip.ap), scale_matrix(sip.bp), crpix)


def scaled_wcs_header(vis_header: fits.Header, scale: int) -> fits.Header:
    """A copy of a whole FITS header with its WCS magnified by ``scale``.

    A super-resolved image has ``scale`` times more pixels per side, so the
    reference pixel becomes ``scale * CRPIX - (scale - 1) / 2`` and the pixel
    scale (CD matrix, CDELT, or PC matrix next to PV cards) is divided by
    ``scale``. All other cards are kept.

    Parameters
    ----------
    vis_header : astropy.io.fits.Header
        Header of the low-resolution image.
    scale : int
        Magnification per side.

    Returns
    -------
    astropy.io.fits.Header
        The matrix is written as ``PCi_j`` with ``CDELTi``, the form astropy
        produces. A WCS that cannot be parsed is left as it is, with a
        ``WCSNOTE`` card naming the error: a wrong WCS never stops a write.
    """
    hdr = vis_header.copy()
    try:
        w = WCS(vis_header)
        if not w.has_celestial:
            return hdr
        w = w.deepcopy()
        off = (scale - 1) / 2.0
        w.wcs.crpix = [c * scale - off for c in w.wcs.crpix]
        if w.wcs.has_cd():
            w.wcs.cd = w.wcs.cd / scale
        elif _has_pv_cards(vis_header):
            w.wcs.pc = w.wcs.get_pc() / scale
        else:
            w.wcs.cdelt = [d / scale for d in w.wcs.cdelt]
        if w.sip is not None:
            w.sip = _scaled_sip(w.sip, scale)
        scaled = w.to_header(relax=w.sip is not None)
        # Stale matrix, rotation or distortion cards would contradict the new ones.
        for key in list(hdr.keys()):
            if (key.startswith(("CRPIX", "CRVAL", "CDELT", "CD1_", "CD2_", "PC1_", "PC2_",
                                "CTYPE", "CUNIT", "CROTA"))
                    or _SIP_CARD.match(key)):
                del hdr[key]
        hdr.update(scaled)
    except Exception as e:  # noqa: BLE001 - the WCS is a bonus, never fatal
        hdr["WCSNOTE"] = f"SR WCS rescale skipped: {type(e).__name__}"
    return hdr


def corner_offset_px(reference: WCS, other: WCS, shape: tuple[int, int]) -> float:
    """Largest corner displacement between two WCS of one pixel grid.

    Parameters
    ----------
    reference, other : astropy.wcs.WCS
        Two-dimensional celestial WCS.
    shape : tuple of int
        ``(H, W)`` of the image.

    Returns
    -------
    float
        Largest ``|dx|`` or ``|dy|`` over the four corners, in pixels; ``inf``
        when a corner does not project.
    """
    height, width = shape
    x = np.array([0.0, width - 1.0, 0.0, width - 1.0])
    y = np.array([0.0, 0.0, height - 1.0, height - 1.0])
    sky = reference.pixel_to_world(x, y)
    other_x, other_y = other.world_to_pixel(sky)
    offset = float(np.max(np.abs([other_x - x, other_y - y])))
    return offset if math.isfinite(offset) else math.inf


def angular_separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle separation of two sky positions.

    Parameters
    ----------
    ra1, dec1, ra2, dec2 : float
        Positions in degrees. Right ascension may wrap at 0/360.

    Returns
    -------
    float
        Separation in degrees (haversine formula); NaN if a coordinate is NaN.
    """
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    a = (math.sin((d2 - d1) / 2.0) ** 2
         + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2.0) ** 2)
    # The argument order keeps NaN: a missing position must match nothing.
    return math.degrees(2.0 * math.asin(math.sqrt(min(max(a, 0.0), 1.0))))


def angular_separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """:func:`angular_separation_deg` in arcseconds."""
    return angular_separation_deg(ra1, dec1, ra2, dec2) * 3600.0
