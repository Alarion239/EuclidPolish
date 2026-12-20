"""``Image``: a multi-band sky image in electrons, with its scale, role and WCS.

Pixels are ``(H, W, C)`` float32; ``band_names`` names the channels in order
and one ``pixel_scale_arcsec`` covers them all. The class sits at the bottom of
the import graph: it needs numpy, astropy and the provenance value types only.
It owns FITS and raw-byte serialization, crop, rebin and a PSNR. Work that needs
an operator lives on the operator:

    hr = simulator.generate(rng)     # SkySimulator
    lr = forward.apply(hr)           # ObservationSimulator
    sr = model.upsample(lr)          # Model

TensorFlow persistence is in :mod:`euclid_polish.image.tfio`, reading archive
cutouts in :mod:`euclid_polish.image.euclid`.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

import numpy as np
from astropy import units as u
from astropy.io import fits as _fits
from astropy.nddata import CCDData
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.image.metrics import psnr
from euclid_polish.image.units import electron_array, electron_factor
from euclid_polish.image.wcs import FitsWCS, corner_offset_px
from euclid_polish.provenance.fits import read_stamp_cards, write_stamp_cards
from euclid_polish.provenance.persistable import StampCarrier
from euclid_polish.provenance.records import Format, Stamp

__all__ = ["FitsWCS", "Image", "Role"]

# An explicit pixel scale may differ from the one of the WCS by this fraction.
_SCALE_TOLERANCE = 0.01


def _check_scale(pixel_scale_arcsec: float, wcs: FitsWCS | None) -> None:
    """Raise ValueError if the WCS gives another pixel scale. One without a single scale is not compared."""
    try:
        found = None if wcs is None else wcs.pixel_scale_arcsec()
    except ValueError:
        return
    if found is not None and abs(found - pixel_scale_arcsec) > _SCALE_TOLERANCE * abs(pixel_scale_arcsec):
        raise ValueError(f"pixel_scale_arcsec={pixel_scale_arcsec:g} disagrees with the WCS, "
                         f"which gives {found:g} arcsec/pixel")


class Role(str, Enum):
    """What kind of image this is; decides which operator applies.

    The ``str`` base stores the value as plain text in TFRecord and FITS.
    """

    CLEAN = "clean"     # clean high-res scene straight from the simulator
    HR = "hr"           # high-res training target
    LR = "lr"           # low-res dirty input (synthetic forward-model output)
    SR = "sr"           # super-resolved model output
    REAL = "real"       # real Euclid cutout from the archive
    UNKNOWN = "unknown"

    @classmethod
    def of_file(cls, text: str) -> Role:
        """The role that a file states; ``UNKNOWN`` when this version has no such role."""
        return cls(text) if text in {role.value for role in cls} else cls.UNKNOWN


@dataclass(eq=False, repr=False)
class Image(StampCarrier):
    """A multi-band sky image.

    Two images are equal only when they are the same object; compare ``data``
    to compare pixels.

    Parameters
    ----------
    data : ndarray, shape (H, W, C), float32, electrons over the stack
        Pixels. A 2-D array is promoted to ``(H, W, 1)``. NaN marks a pixel
        without data. A floating-point array is kept as it is, without a copy.
        Other arrays, ``Quantity``, ``CCDData`` and masked arrays go through
        :func:`~euclid_polish.image.units.electron_array`, which converts to
        electrons or raises, and turns masked pixels into NaN.
    pixel_scale_arcsec : float
        Pixel side in arcsec, shared by all bands.
    band_names : tuple of str
        Length ``C``; names each band in order. Files join the names with
        commas, so a name must not contain one.
    is_clean : bool
        ``True`` for a noiseless image (a target or a model output), ``False``
        for an observed one.
    role : Role, keyword-only
        What the image is (default :attr:`Role.UNKNOWN`).
    fits_wcs : FitsWCS, keyword-only, optional
        Position on the sky, as header cards; :attr:`wcs` gives the astropy
        object and :meth:`with_wcs` sets it from one.
    index, subset, metadata
        Dataset position, split and free-form metadata (in memory only).
    stamp : Stamp, keyword-only, optional
        Provenance stamp, stored in FITS and TFRecord files.
    """

    PROV_FORMAT: ClassVar[Format] = Format.TFRECORD

    data: np.ndarray
    pixel_scale_arcsec: float
    band_names: tuple[str, ...]
    is_clean: bool
    role: Role = field(default=Role.UNKNOWN, kw_only=True)
    fits_wcs: FitsWCS | None = field(default=None, kw_only=True)
    index: int | None = None
    subset: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = electron_array(self.data, what="Image.data")
        if self.data.ndim == 2:
            self.data = self.data[..., np.newaxis]
        if self.data.ndim != 3:
            raise ValueError(
                f"Image.data must be (H, W, C); got shape {self.data.shape}")
        scale = float(self.pixel_scale_arcsec)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                "pixel_scale_arcsec must be finite and positive, "
                f"got {self.pixel_scale_arcsec!r}"
            )
        self.pixel_scale_arcsec = scale
        bands = tuple(str(name) for name in self.band_names)
        if len(bands) != self.data.shape[-1]:
            raise ValueError(
                f"band_names has {len(bands)} entries but data has "
                f"{self.data.shape[-1]} channels")
        if any(not name.strip() for name in bands):
            raise ValueError("band_names must contain non-empty strings")
        if any("," in name for name in bands):
            raise ValueError(f"a band name must not contain a comma, got {bands!r}")
        if len(set(bands)) != len(bands):
            raise ValueError(f"band_names must be unique, got {bands!r}")
        self.band_names = bands
        if not isinstance(self.role, Role):
            known = [role.value for role in Role]
            if self.role not in known:
                raise ValueError(f"role must be one of {', '.join(known)}; got {self.role!r}")
            self.role = Role(self.role)

    # StampCarrier compares stamps alone, so without these two methods two
    # different images without a stamp would be equal.
    def __eq__(self, other: object) -> bool:
        return object.__eq__(self, other)

    def __hash__(self) -> int:
        return object.__hash__(self)

    def __repr__(self) -> str:
        h, w, _c = self.data.shape
        return (f"Image({h}x{w}, bands={','.join(self.band_names)}, "
                f"{self.pixel_scale_arcsec:g} arcsec/px, role={self.role.value})")

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(H, W, C)``."""
        height, width, bands = self.data.shape
        return height, width, bands

    @property
    def spatial_shape(self) -> tuple[int, int]:
        """``(H, W)``."""
        height, width, _ = self.data.shape
        return height, width

    @property
    def num_channels(self) -> int:
        """Number of bands."""
        return self.data.shape[-1]

    # ------------------------------------------------------------------
    # Bands and sky position
    # ------------------------------------------------------------------

    @property
    def wcs(self) -> WCS | None:
        """The celestial WCS as a new astropy object, or ``None`` without one."""
        wcs = self.fits_wcs.to_wcs() if self.fits_wcs is not None else None
        if wcs is not None:
            wcs.array_shape = self.spatial_shape
        return wcs

    def with_wcs(self, wcs: WCS | FitsWCS | None) -> Image:
        """A copy placed on the sky by ``wcs`` (``None`` removes the WCS).

        Raises
        ------
        ValueError
            If the pixel scale of ``wcs`` differs from that of the image by more than 1 %.
        """
        cards = None if wcs is None else FitsWCS.coerced(wcs)
        _check_scale(self.pixel_scale_arcsec, cards)
        return dataclasses.replace(self, fits_wcs=cards)

    def reordered(self, band_names: Sequence[str]) -> Image:
        """The bands named in ``band_names``, in that order.

        Raises
        ------
        ValueError
            If the image lacks one of the bands.
        """
        wanted = tuple(band_names)
        missing = [name for name in wanted if name not in self.band_names]
        if missing:
            raise ValueError(f"the image has no band {', '.join(missing)}; "
                             f"it has {', '.join(self.band_names)}")
        if wanted == self.band_names:
            return self
        channels = [self.band_names.index(name) for name in wanted]
        return dataclasses.replace(self, data=self.data[..., channels], band_names=wanted)

    # ------------------------------------------------------------------
    # astropy CCDData
    # ------------------------------------------------------------------

    @classmethod
    def from_ccddata(cls, bands: Mapping[str, CCDData], *,
                     pixel_scale_arcsec: float | None = None,
                     role: Role = Role.UNKNOWN, is_clean: bool = False) -> Image:
        """Stack one ``CCDData`` per band into an image.

        Parameters
        ----------
        bands : mapping of str to astropy.nddata.CCDData
            Band name to a 2-D plane; the mapping order is the band order. The
            unit must convert to electrons. Masked pixels become NaN.
        pixel_scale_arcsec : float, optional
            Pixel side in arcsec; needed only when no plane has a WCS.
        role, is_clean
            As for :class:`Image`.

        Raises
        ------
        ValueError
            If a unit is not electrons (ADU/s needs ``MAGZERO``: use
            :func:`~euclid_polish.image.euclid.read_euclid_cutouts`), the
            shapes or WCS disagree, or the pixel scale is unknown.
        """
        planes: dict[str, np.ndarray] = {}
        wcs_by_band: dict[str, FitsWCS] = {}
        for name, ccd in bands.items():
            planes[name] = electron_array(ccd, what=f"band {name}")
            if ccd.wcs is not None and ccd.wcs.has_celestial:
                wcs_by_band[name] = FitsWCS.from_wcs(ccd.wcs)
        return cls.from_planes(planes, wcs_by_band, pixel_scale_arcsec=pixel_scale_arcsec,
                               role=role, is_clean=is_clean)

    def to_ccddata(self, band: str) -> CCDData:
        """One band as a ``CCDData`` in electrons, with the WCS (pixels are copied)."""
        plane = self.reordered((band,)).data[..., 0]
        return CCDData(plane.copy(), unit=u.electron, wcs=self.wcs,
                       meta={"BAND": band, "PIXSCALE": self.pixel_scale_arcsec})

    @classmethod
    def from_planes(cls, planes: Mapping[str, np.ndarray],
                    wcs_by_band: Mapping[str, FitsWCS | WCS] | None = None, *,
                    pixel_scale_arcsec: float | None = None,
                    role: Role = Role.UNKNOWN, is_clean: bool = False,
                    metadata: dict | None = None) -> Image:
        """Stack co-aligned 2-D planes, checking that they share one pixel grid.

        Parameters
        ----------
        planes : mapping of str to ndarray, shape (H, W), electrons
            Band name to plane; the mapping order is the band order. A
            ``Quantity`` or ``CCDData`` is converted to electrons, and masked
            pixels become NaN.
        wcs_by_band : mapping of str to astropy.wcs.WCS or FitsWCS, optional
            WCS of the planes that have one. The first becomes the image's WCS, and the
            others must agree with it to half a pixel at the corners.
        pixel_scale_arcsec : float, optional
            Pixel side in arcsec. Taken from the WCS when omitted; must agree
            with it to 1 % when both are known.
        role, is_clean, metadata
            As for :class:`Image`.
        """
        if not planes:
            raise ValueError("no bands given")
        planes = {name: electron_array(plane, what=f"band {name}") for name, plane in planes.items()}
        shapes = {name: np.shape(plane) for name, plane in planes.items()}
        if any(len(shape) != 2 for shape in shapes.values()):
            raise ValueError(f"every band must be a 2-D plane; got shapes {shapes}")
        if len(set(shapes.values())) != 1:
            raise ValueError(f"per-band shapes disagree: {shapes}")
        shape = next(iter(shapes.values()))
        fits_wcs = None
        wcs_scale = None
        reference = None
        for name, given in (wcs_by_band or {}).items():
            cards = FitsWCS.coerced(given)
            wcs = cards.to_wcs()
            if wcs is None:
                continue
            if reference is None:
                reference = (name, wcs)
                fits_wcs, wcs_scale = cards, cards.pixel_scale_arcsec()
                continue
            offset = corner_offset_px(reference[1], wcs, shape)
            if offset > 0.5:
                raise ValueError(f"the WCS of {name} and {reference[0]} disagree by "
                                 f"{offset:.2f} pixels; the bands must share one pixel grid")
        if pixel_scale_arcsec is None:
            pixel_scale_arcsec = wcs_scale
        else:
            _check_scale(pixel_scale_arcsec, fits_wcs)
        if pixel_scale_arcsec is None:
            raise ValueError("the pixel scale is unknown: no band has a WCS; "
                             "pass pixel_scale_arcsec=")
        return cls(data=np.stack([np.asarray(plane, dtype=np.float32)
                                  for plane in planes.values()], axis=-1),
                   pixel_scale_arcsec=pixel_scale_arcsec, band_names=tuple(planes),
                   is_clean=is_clean, role=role, fits_wcs=fits_wcs, metadata=metadata or {})

    # ------------------------------------------------------------------
    # FITS serialization (self-contained, round-trips role + provenance)
    # ------------------------------------------------------------------

    def save_fits(self, path: str, *, wcs_header=None) -> None:
        """Write one FITS file with the pixels, bands, scale, role, WCS and stamp.

        Parameters
        ----------
        path : str
            Output file, overwritten if present. The bands become the planes of
            a 3-D primary image (plane 0 = first band).
        wcs_header : astropy.io.fits.Header, optional
            Header to copy in full instead of writing the image's own WCS.

        Raises
        ------
        ValueError
            If a band name has characters that a FITS header cannot hold.
        """
        unwritable = [name for name in self.band_names if not (name.isascii() and name.isprintable())]
        if unwritable:
            raise ValueError(f"FITS headers hold printable ASCII only; rename band "
                             f"{', '.join(map(repr, unwritable))} before saving")
        arr = np.asarray(self.data, dtype=np.float32)
        if wcs_header is not None:
            hdr = wcs_header.copy()
        elif self.fits_wcs is not None:
            hdr = self.fits_wcs.to_header()
        else:
            hdr = _fits.Header()
        for _bad in ("EXTNAME", "XTENSION"):
            if _bad in hdr:
                del hdr[_bad]
        if arr.ndim == 3:
            arr = np.ascontiguousarray(np.moveaxis(arr, -1, 0))
        hdr["BUNIT"] = ("electron", "Raw electrons (sign preserved)")
        hdr["PIXSCALE"] = (float(self.pixel_scale_arcsec), "arcsec/pixel")
        hdr["ISCLEAN"] = (bool(self.is_clean), "Clean target (vs dirty)")
        hdr["IMGROLE"] = (self.role.value, "Image role")
        if self.band_names:
            hdr["BANDS"] = (",".join(self.band_names),
                            "Band order (NAXIS3 plane 0 = first band)")
        if self.stamp is not None:
            # An image without its stamp is still worth writing.
            with contextlib.suppress(Exception):
                write_stamp_cards(hdr, self.stamp)
        _fits.PrimaryHDU(arr, header=hdr).writeto(
            path, overwrite=True, output_verify="silentfix")

    @classmethod
    def from_fits(cls, path: str, *, pixel_scale_arcsec: float | None = None,
                  band_names: str | Sequence[str] | None = None,
                  unit: str | u.UnitBase | None = None) -> Image:
        """Read the primary image of a FITS file.

        A file written by :meth:`save_fits` (it carries ``IMGROLE``) needs no
        arguments. For any other file the header must say that the pixels are
        electrons and how large they are, or the arguments must.

        Parameters
        ----------
        path : str
            FITS file. A 3-D image is read as one plane per band.
        pixel_scale_arcsec : float, optional
            Pixel side in arcsec. Default: the WCS, then the ``PIXSCALE`` card.
            Must agree with the WCS of a foreign file to 1 %.
        band_names : str or sequence of str, optional
            Band names in plane order. Default: the ``BANDS`` card, then
            ``b0, b1, ...``.
        unit : str or astropy unit, optional
            Pixel unit, convertible to electrons. Default: the ``BUNIT`` card.

        Raises
        ------
        ValueError
            If the unit is not electrons, or the pixel scale is unknown or
            contradicts the WCS. Archive cutouts are in ADU/s: read them with
            :func:`~euclid_polish.image.euclid.read_euclid_cutouts`.
        """
        with _fits.open(path) as hdul:
            primary = hdul[0]
            if not isinstance(primary, _fits.PrimaryHDU):
                raise ValueError(f"first FITS extension is not primary: {path}")
            if primary.data is None:
                raise ValueError(f"empty primary FITS image: {path}")
            hdr = primary.header
            arr = np.asarray(primary.data, dtype=np.float32)
            if arr.ndim == 3:
                arr = np.ascontiguousarray(np.moveaxis(arr, 0, -1))
        own = "IMGROLE" in hdr
        fits_wcs = FitsWCS.from_header(hdr)
        if unit is not None or not own:
            factor = electron_factor(hdr.get("BUNIT") if unit is None else unit, source=str(path))
            if factor != 1.0:
                arr = arr * np.float32(factor)
        if pixel_scale_arcsec is None and own:
            pixel_scale_arcsec = float(str(hdr.get("PIXSCALE", Config.DEFAULT_PIXEL_SCALE)))
        elif pixel_scale_arcsec is None:
            pixel_scale_arcsec = fits_wcs.pixel_scale_arcsec() or None
            if pixel_scale_arcsec is None and hdr.get("PIXSCALE") is not None:
                pixel_scale_arcsec = float(str(hdr["PIXSCALE"]))
            if pixel_scale_arcsec is None:
                raise ValueError(f"{path}: the pixel scale is unknown (no WCS, no PIXSCALE); "
                                 "pass pixel_scale_arcsec=")
        elif not own:
            _check_scale(pixel_scale_arcsec, fits_wcs)
        c = arr.shape[-1] if arr.ndim == 3 else 1
        if band_names is not None:
            bands = (band_names,) if isinstance(band_names, str) else tuple(band_names)
        else:
            bands = tuple(name for name in str(hdr.get("BANDS") or "").split(",") if name)
            if len(bands) != c:
                bands = ("VIS",) if c == 1 and own else tuple(f"b{i}" for i in range(c))
        return cls(data=arr, pixel_scale_arcsec=pixel_scale_arcsec, band_names=bands,
                   # A file that does not say it is clean is an observation.
                   is_clean=bool(hdr.get("ISCLEAN", own)),
                   role=Role.of_file(str(hdr.get("IMGROLE", "unknown")).strip()),
                   stamp=read_stamp_cards(hdr), fits_wcs=fits_wcs)

    # ------------------------------------------------------------------
    # Raw-bytes export (the WebUI cutout-viewer wire format)
    # ------------------------------------------------------------------

    def to_raw_bytes(self) -> bytes:
        """The pixels as a little-endian float32, C-contiguous ``(H, W, C)`` buffer.

        This is the canonical wire format the browser cutout viewer
        (``frontend/src/viewer/cube.ts``) reads straight into a ``Float32Array``:
        it is exactly the body of the ``/viewer/cube`` response. Pair it with
        :meth:`wire_meta` for the shape/band header. No HTTP or framework types
        are involved, so this stays a leaf concern.
        """
        return np.ascontiguousarray(self.data, dtype="<f4").tobytes(order="C")

    @classmethod
    def from_raw_bytes(cls, buf, *, shape, band_names, pixel_scale_arcsec,
                       is_clean: bool = False, role: Role = Role.UNKNOWN,
                       stamp: Stamp | None = None) -> Image:
        """Rebuild an Image from a :meth:`to_raw_bytes` buffer + its shape/bands.

        The inverse of :meth:`to_raw_bytes` — e.g. to reconstruct an Image from
        a viewer-cube payload (body + ``X-Cube-Shape``/``X-Cube-Bands``).
        """
        data = np.frombuffer(buf, dtype="<f4").reshape(tuple(shape)).astype(np.float32)
        return cls(data=data, pixel_scale_arcsec=float(pixel_scale_arcsec),
                   band_names=tuple(band_names), is_clean=is_clean, role=role,
                   stamp=stamp)

    def wire_meta(self) -> dict:
        """Framework-free descriptor for the viewer wire (no Flask/HTTP types).

        ``{"shape": (H, W, C), "band_names": [...], "pixel_scale_arcsec": ...}``.
        The route maps these onto its ``X-Cube-*`` headers; keeping the method
        framework-free preserves the leaf property.
        """
        h, w, c = self.shape
        return {
            "shape": (h, w, c),
            "band_names": list(self.band_names),
            "pixel_scale_arcsec": float(self.pixel_scale_arcsec),
        }

    def with_role(self, role: Role) -> Image:
        """A copy tagged with ``role`` (the original is unchanged).

        ``is_clean`` is derived from ``role``: clean target roles (CLEAN, HR,
        SR) set it to ``True``; noisy/dirty roles (LR, REAL, UNKNOWN) set it
        to ``False``.
        """
        is_clean = role in (Role.CLEAN, Role.HR, Role.SR)
        return dataclasses.replace(self, role=role, is_clean=is_clean)

    # ------------------------------------------------------------------
    # Shape / sampling — pure-numpy geometry (no operator needed)
    # ------------------------------------------------------------------

    @staticmethod
    def rebin_array(arr: np.ndarray, factor: int, *,
                    trim_remainder: bool = False) -> np.ndarray:
        """Photometric sum-rebin a 2-D/3-D array by ``factor`` (counts preserved).

        ``trim_remainder=False`` (default) raises when the spatial dims aren't
        divisible by ``factor``; ``True`` trims trailing rows/cols first.
        """
        if factor < 1:
            raise ValueError(f"factor must be ≥ 1, got {factor}")
        if factor == 1:
            return np.asarray(arr).copy()
        a = np.asarray(arr)
        if a.ndim not in (2, 3):
            raise ValueError(f"expected 2-D or 3-D array, got shape {a.shape}")
        H, W = a.shape[:2]
        if H % factor != 0 or W % factor != 0:
            if not trim_remainder:
                raise ValueError(
                    f"spatial dims {(H, W)} not divisible by factor={factor}")
            Ht, Wt = (H // factor) * factor, (W // factor) * factor
            a = a[:Ht, :Wt]
            H, W = Ht, Wt
        Hn, Wn = H // factor, W // factor
        if a.ndim == 2:
            return a.reshape(Hn, factor, Wn, factor).sum(axis=(1, 3))
        C = a.shape[2]
        return a.reshape(Hn, factor, Wn, factor, C).sum(axis=(1, 3))

    @staticmethod
    def crop_array(arr: np.ndarray, side: int, *, pad_value: float = 0.0) -> np.ndarray:
        """Centre-crop a 2-D/3-D array to ``(side, side)``, padding if smaller."""
        if side < 1:
            raise ValueError(f"side must be ≥ 1, got {side}")
        a = np.asarray(arr)
        if a.ndim not in (2, 3):
            raise ValueError(f"expected 2-D or 3-D array, got shape {a.shape}")
        H, W = a.shape[:2]
        if side > H or side > W:
            pad_h = max(0, (side - H + 1) // 2)
            pad_w = max(0, (side - W + 1) // 2)
            pad_widths = ((pad_h, pad_h), (pad_w, pad_w))
            if a.ndim == 3:
                pad_widths = pad_widths + ((0, 0),)
            a = np.pad(a, pad_widths, mode="constant", constant_values=pad_value)
            H, W = a.shape[:2]
        i0, j0 = (H - side) // 2, (W - side) // 2
        if a.ndim == 2:
            return a[i0:i0 + side, j0:j0 + side]
        return a[i0:i0 + side, j0:j0 + side, :]

    def centre_cropped_to(self, side: int) -> Image:
        """Centre-crop (or zero-pad up to) a square ``(side, side, C)``."""
        wcs = self.fits_wcs
        if wcs is not None:
            height, width = self.spatial_shape
            wcs = wcs.shifted(self._crop_start(width, side), self._crop_start(height, side))
        return dataclasses.replace(
            self, data=self.crop_array(self.data, side).astype(self.data.dtype, copy=True),
            fits_wcs=wcs)

    @staticmethod
    def _crop_start(size: int, side: int) -> int:
        """First source pixel of a centre crop; negative where it pads."""
        pad = max(0, (side - size + 1) // 2)
        return (size + 2 * pad - side) // 2 - pad

    def sum_rebinned(self, factor: int) -> Image:
        """Photometric sum-rebin by integer ``factor``; updates ``pixel_scale_arcsec``."""
        if factor == 1:
            return self
        binned = self.rebin_array(self.data, factor, trim_remainder=False)
        return dataclasses.replace(
            self, data=binned.astype(self.data.dtype),
            pixel_scale_arcsec=self.pixel_scale_arcsec * float(factor),
            fits_wcs=None if self.fits_wcs is None else self.fits_wcs.scaled(1.0 / factor))

    # ------------------------------------------------------------------
    # Metrics (self-contained)
    # ------------------------------------------------------------------

    def psnr_against(self, other: Image, *, data_range: float | None = None) -> float:
        """Peak signal-to-noise ratio (dB) of ``self`` vs ``other``.

        Identical arrays give ``inf``. ``data_range`` defaults to the dynamic
        range of ``self`` (``max - min``, or 1.0 if flat).
        """
        if self.data.shape != other.data.shape:
            raise ValueError(f"shape mismatch: {self.data.shape} vs {other.data.shape}")
        if data_range is None:
            data_range = float(np.float64(self.data.max()) - np.float64(self.data.min())) or 1.0
        return psnr(self.data, other.data, data_range)
