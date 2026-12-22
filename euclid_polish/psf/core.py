"""One PSF kernel with its pixel scale, and the operations on it.

A :class:`PSF` is a value object: every operation returns a new one, so operations chain::

    psf = PSF.from_fits("star.fits").resampled_to(0.05).centre_cropped_to(421)

A convolution puts the light of a source at index ``(K - 1) // 2`` of a ``K``-pixel kernel axis
(:func:`euclid_polish.psf.fast_ops.same_convolve`). For an odd side that is the middle pixel, so kernels
used for convolution should have odd sides with the PSF in the middle. :meth:`PSF.resampled_to` and
:meth:`PSF.odd_sided` produce such kernels.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal, cast

import numpy as np
from astropy.io import fits
from scipy.ndimage import (
    affine_transform,
    gaussian_filter,
    map_coordinates,
)
from scipy.ndimage import (
    rotate as ndi_rotate,
)
from scipy.ndimage import (
    shift as ndi_shift,
)

from euclid_polish.instrument import EUCLID
from euclid_polish.provenance.fits import read_stamp_cards, write_stamp_cards
from euclid_polish.provenance.persistable import StampCarrier
from euclid_polish.provenance.records import Format
from euclid_polish.psf import measurements as _meas
from euclid_polish.psf.fast_ops import bilinear_warp_reflect, same_convolve
from euclid_polish.psf.wings import HaloLaw, flat_level

#: Pixel scale in arcsec of the high-resolution grid, on which every Euclid scene is convolved.
DEFAULT_HR_PIXEL_SCALE: float = EUCLID.hr_scale_arcsec

#: Percentile of the kernel below which :meth:`PSF.background_cleaned` cuts pixels. It is 0: a cut also
#: removes real stellar wings.
PSF_FLOOR_PERCENTILE = 0.0
#: A radial cosine taper removes the square edge of the stamp. It falls from 1 to 0 between these fractions
#: of the half-side (210 to 250 px on a 511 px stamp); the kernel is then renormalized.
PSF_TAPER_INNER_FRAC = 0.82
PSF_TAPER_OUTER_FRAC = 0.98

#: A kernel drawn from a FWHM reaches ceil(FACTOR x FWHM / pixel scale) pixels from its center, at least
#: MIN_HALF_PIXELS. The support grows with the FWHM of the band; a factor of 10 also holds the VIS
#: diffraction spikes, which reach ~6 FWHM.
PSF_HALF_SUPPORT_FWHM_FACTOR = 10.0
PSF_MIN_HALF_PIXELS = 16

#: File name of :meth:`PSF.save` when none is given.
DEFAULT_PSF_FITS_FILENAME = "euclid_psf.fits"

#: Value and comment of the header card ``SIGNED`` of a :attr:`PSF.signed` kernel. Other kernels have no card.
SIGNED_CARD = (True, "Wings keep negative noise: do not clip")
#: Name and comment of the header card of :attr:`PSF.contains_pixel`. A kernel whose card ``OVERSAMP`` already
#: says it has none.
CONTAINS_PIXEL_CARD = ("HASPIXEL", "Values include the detector pixel")

#: Pixel scales in arcsec closer than this are the same grid.
_SCALE_ATOL = 1e-6

_SplineOrder = Literal[0, 1, 2, 3, 4, 5]


def header_pixel_scale(*headers: fits.Header) -> float | None:
    """Pixel scale in arcsec from the first header that states a positive one.

    Reads ``PXSCALE``, written by :meth:`PSF.save`, and ``PIXSCALE``. Returns None when no header has a
    usable value.
    """
    for header in headers:
        for key in ("PXSCALE", "PIXSCALE"):
            if key in header:
                scale = float(cast(Any, header[key]))
                if math.isfinite(scale) and scale > 0:
                    return scale
    return None


def resolve_pixel_scale(pixel_scale: float | None, source: str, *headers: fits.Header) -> float:
    """The pixel scale of a PSF file: ``pixel_scale`` when given, else the one in ``headers``.

    Raises
    ------
    ValueError
        If ``pixel_scale`` is not positive, or if it is None and no header states a scale.
    """
    if pixel_scale is not None:
        return _positive("pixel_scale", pixel_scale)
    scale = header_pixel_scale(*headers)
    if scale is None:
        raise ValueError(
            f"{source} does not state its pixel scale (no positive PXSCALE or PIXSCALE in the header); "
            "pass pixel_scale= in arcsec per pixel")
    return scale


def file_is_signed(path: str | os.PathLike[str]) -> bool:
    """Whether a FITS file marks its kernel as :attr:`PSF.signed`, without reading the kernel."""
    return bool(fits.getheader(path).get(SIGNED_CARD[0], False))


def _positive(name: str, value: float) -> float:
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return number


def _usable_sum(data: np.ndarray, name: str) -> float:
    """The sum of a kernel; an error when the kernel cannot be scaled to unit sum."""
    total = float(np.asarray(data).sum())
    if not math.isfinite(total):
        bad = int(np.count_nonzero(~np.isfinite(data)))
        raise ValueError(f"{name} has {bad} non-finite pixels of {np.size(data)}")
    if total <= 0:
        raise ValueError(f"{name} must have a positive sum, got {total:g}")
    return total


def read_contains_pixel(header: fits.Header) -> bool | None:
    """The :attr:`PSF.contains_pixel` that the card of a header states, or None without the card."""
    value = header.get(CONTAINS_PIXEL_CARD[0])
    return None if value is None else bool(value)


def write_contains_pixel(header: fits.Header, psf: PSF) -> None:
    """Write :attr:`PSF.contains_pixel` into ``header``, unless it is unknown or ``OVERSAMP`` implies it."""
    implied = None if psf.oversampling is None else psf.oversampling != 1
    if psf.contains_pixel is not None and psf.contains_pixel != implied:
        name, comment = CONTAINS_PIXEL_CARD
        header[name] = (psf.contains_pixel, comment)


@dataclass(eq=False, repr=False)
class PSF(StampCarrier):
    """A PSF kernel and its pixel scale.

    Build one with :meth:`from_fits`, :meth:`from_array`, :meth:`from_function` or :meth:`gaussian`.
    Operations return new instances and never write to ``data``, so a PSF can be shared between threads.
    Two PSFs are equal only if they are the same object; compare ``data`` to compare pixels.

    Parameters
    ----------
    data : ndarray, shape (H, W)
        The kernel, dimensionless. Kernels used for convolution sum to 1. The constructor does not
        enforce that, so a loader can hold raw values; :meth:`with_unit_sum` does.
    pixel_scale : float
        Pixel scale of ``data`` in arcsec.
    fwhm_arcsec : float, optional
        FWHM in arcsec, as given by the source of the kernel.
    oversampling : int, optional
        Oversampling of the kernel relative to the detector, as used to build it. 1 for a kernel that was
        not built from the pixels of an image.
    signed : bool, optional
        The kernel keeps negative pixels: its far wings are noise around a small true level. :meth:`rotated`
        and :meth:`elastic_warp` then do not set them to zero. Clipping such wings leaves only the positive
        half of the noise, which puts 3 to 4% of the light back into a false halo.
    contains_pixel : bool, optional
        True: the values are light in a detector pixel at that offset, as in a kernel measured on images.
        False: they are the PSF of the optics alone. By default ``oversampling`` decides, 1 for False and
        more for True; without it the answer is None, not known.
    """

    data: np.ndarray
    pixel_scale: float
    fwhm_arcsec: float | None = None
    oversampling: int | None = None
    signed: bool = False
    contains_pixel: bool | None = None

    PROV_FORMAT: ClassVar[Format] = Format.FITS

    def __post_init__(self) -> None:
        if self.contains_pixel is None and self.oversampling is not None:
            self.contains_pixel = self.oversampling != 1

    # The dataclass comparison would compare arrays, and the one inherited from StampCarrier only stamps.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        fwhm = "" if self.fwhm_arcsec is None else f", FWHM {self.fwhm_arcsec:.3g} arcsec"
        size = "x".join(str(n) for n in np.shape(self.data))
        return f"PSF({size} pixels, {self.pixel_scale:g} arcsec/pixel{fwhm})"

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def gaussian(
        cls,
        fwhm_arcsec: float,
        pixel_scale: float = DEFAULT_HR_PIXEL_SCALE,
        size: int | None = None,
    ) -> PSF:
        """A round Gaussian kernel with unit sum.

        Parameters
        ----------
        fwhm_arcsec : float
            Full width at half maximum in arcsec.
        pixel_scale : float, optional
            Pixel scale of the kernel in arcsec.
        size : int, optional
            Side of the kernel in pixels. An even side is raised by one, to have a middle pixel. By
            default the stamp reaches :data:`PSF_HALF_SUPPORT_FWHM_FACTOR` FWHM from its center.

        Returns
        -------
        PSF
        """
        _positive("fwhm_arcsec", fwhm_arcsec)
        _positive("pixel_scale", pixel_scale)
        if size is None:
            factor = float(PSF_HALF_SUPPORT_FWHM_FACTOR)
            half = max(int(PSF_MIN_HALF_PIXELS),
                       int(math.ceil(factor * fwhm_arcsec / pixel_scale)))
            size = 2 * half + 1
        elif size < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        elif size % 2 == 0:
            size += 1
        sigma_pix = fwhm_arcsec / pixel_scale / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        half = size // 2
        yy, xx = np.indices((size, size), dtype=np.float64) - half
        g = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma_pix * sigma_pix))
        g /= g.sum()
        return cls(
            data=g.astype(np.float32),
            pixel_scale=pixel_scale,
            fwhm_arcsec=fwhm_arcsec,
            oversampling=1,
        )

    @classmethod
    def from_array(cls, data: np.ndarray, pixel_scale: float, *, contains_pixel: bool | None = None) -> PSF:
        """A PSF from an image of it, scaled to unit sum.

        Parameters
        ----------
        data : array_like, shape (H, W)
            The PSF in any unit, background subtracted, centered in the stamp (see :meth:`recentred`).
        pixel_scale : float
            Pixel scale of ``data`` in arcsec.
        contains_pixel : bool, optional
            Whether the values already include the detector pixel, see :class:`PSF`.

        Returns
        -------
        PSF

        Raises
        ------
        ValueError
            If ``data`` is not 2-D, has non-finite values, or does not have a positive sum.
        """
        scale = _positive("pixel_scale", pixel_scale)
        values = np.asarray(data, dtype=np.float64)
        if values.ndim != 2 or values.size == 0:
            raise ValueError(f"a PSF must be a 2-D image, got shape {values.shape}")
        return cls(data=(values / _usable_sum(values, "the PSF")).astype(np.float32), pixel_scale=scale,
                   contains_pixel=contains_pixel)

    @classmethod
    def from_function(
        cls, function: Callable[[np.ndarray, np.ndarray], np.ndarray], pixel_scale: float, size: int,
        *, contains_pixel: bool | None = None,
    ) -> PSF:
        """A PSF from a formula, scaled to unit sum.

        The function is evaluated at pixel centers, not averaged over pixels. Include the pixel response
        in the function if the PSF is not well sampled.

        Parameters
        ----------
        function : callable
            ``function(x, y)`` returns the PSF, in any unit, at offsets from its center. ``x`` (columns)
            and ``y`` (rows) are arrays of shape ``(size, size)`` in arcsec.
        pixel_scale : float
            Pixel scale of the kernel in arcsec.
        size : int
            Side of the kernel in pixels. Must be odd, so that the center is a pixel.
        contains_pixel : bool, optional
            Whether the formula already includes the detector pixel, see :class:`PSF`. False for the optics
            alone.

        Returns
        -------
        PSF
        """
        scale = _positive("pixel_scale", pixel_scale)
        if size < 1 or size % 2 == 0:
            raise ValueError(f"size must be odd and positive, got {size}")
        y, x = (np.indices((size, size), dtype=np.float64) - size // 2) * scale
        values = np.asarray(function(x, y))
        if values.shape != (size, size):
            raise ValueError(f"function must return shape {(size, size)}, got {values.shape}")
        return cls.from_array(values, scale, contains_pixel=contains_pixel)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the pixels. A usable PSF has two axes; :class:`~euclid_polish.psf.PSFModel` checks it."""
        return tuple(self.data.shape)

    @property
    def total_flux(self) -> float:
        return float(np.asarray(self.data).sum())

    @property
    def peak(self) -> float:
        return float(np.asarray(self.data).max())

    # ------------------------------------------------------------------
    # Measurements (delegate to the standalone helpers so the same
    # code path runs for a PSF object and for a raw array)
    # ------------------------------------------------------------------

    def central_profile(self) -> np.ndarray:
        """Single-row slice through the brightest pixel."""
        cy = int(np.unravel_index(int(np.argmax(self.data)), self.data.shape)[0])
        return np.asarray(self.data[cy, :])

    def fwhm_pixels(self, method: str = "radial") -> float:
        """FWHM in pixels.

        ``method`` ∈
          * ``"row"``     — single row through the peak.
          * ``"radial"``  — azimuthally-averaged profile (default; best
                            for spike-bearing PSFs).
          * ``"area_eq"`` — 2× equivalent radius of the > peak/2 area.
        """
        d = np.asarray(self.data)
        if method == "row":
            return _meas.estimate_fwhm_pixels_1d(self.central_profile())
        if method == "radial":
            return _meas.fwhm_pixels_radial(d)
        if method == "area_eq":
            return _meas.fwhm_pixels_area_equivalent(d)
        raise ValueError(
            f"unknown FWHM method {method!r}; "
            f"choose row | radial | area_eq"
        )

    def measure_fwhm_arcsec(self) -> float | None:
        """FWHM in arcsec measured from the kernel (radial profile × pixel
        scale — how the ePSF extractor records each kernel's ``FWHM``).

        Ignores the cached ``fwhm_arcsec``. ``None`` when it can't be measured
        (no pixel scale, or a kernel with no positive peak).
        """
        fwhm = float(self.fwhm_pixels("radial")) * float(self.pixel_scale)
        return fwhm if np.isfinite(fwhm) and fwhm > 0 else None

    def flux_centroid(self) -> tuple[float, float]:
        return _meas.flux_centroid(self.data)

    def peak_offset_from_centre(self) -> tuple[float, float]:
        return _meas.peak_offset_from_centre(self.data)

    def radial_profile(self) -> tuple[np.ndarray, np.ndarray]:
        return _meas.radial_profile(self.data)

    # ------------------------------------------------------------------
    # Operations — each returns a NEW PSF
    # ------------------------------------------------------------------

    def with_unit_sum(self, name: str = "the PSF") -> PSF:
        """Return the kernel scaled to unit sum, or this object when the sum is 1 within rounding.

        ``name`` is what an error calls the kernel.

        Raises
        ------
        ValueError
            If a pixel is not finite or the sum is not positive.
        """
        s = _usable_sum(self.data, name)
        if abs(s - 1.0) < 1e-7:
            return self
        return replace(
            self,
            data=(self.data / s).astype(self.data.dtype, copy=False),
        )

    def background_cleaned(
        self,
        *,
        floor_percentile: float = PSF_FLOOR_PERCENTILE,
        taper_inner_frac: float = PSF_TAPER_INNER_FRAC,
        taper_outer_frac: float = PSF_TAPER_OUTER_FRAC,
    ) -> PSF:
        """Preserve the empirical wings while removing square stamp edges.

        An EPSFBuilder kernel carries residual stacking noise across the
        whole square stamp. A radial taper prevents the stamp boundary from
        being imprinted around a bright star without deleting faint flux.
        Two controls, each disabled by a value ≤ 0:

        * **floor**: a percentile below which pixels are cut. It is off by
          default because a cut at the 90th percentile erases real wings;
        * **radial taper**: a cosine roll-off takes the kernel smoothly to
          zero between ``taper_inner_frac`` and ``taper_outer_frac`` of the
          half-side, so no square boundary survives.

        The result is re-normalised to sum=1 (flux conservation in the
        forward convolution). Analytic Gaussian kernels pass through
        essentially unchanged (most of their stamp underflows to exactly 0,
        so the percentile threshold is 0 and the guard skips the cut).
        """
        data = np.asarray(self.data, dtype=np.float64).copy()
        if floor_percentile > 0:
            thr = float(np.percentile(data, floor_percentile))
            if thr > 0:
                data[data <= thr] = 0.0
        if 0 < taper_inner_frac < taper_outer_frac:
            H, W = data.shape
            half = min(H, W) / 2.0
            r_in, r_out = taper_inner_frac * half, taper_outer_frac * half
            yy, xx = np.indices(data.shape, dtype=np.float64)
            rr = np.hypot(yy - (H - 1) / 2.0, xx - (W - 1) / 2.0)
            w = 0.5 * (1.0 + np.cos(np.pi * np.clip(
                (rr - r_in) / max(r_out - r_in, 1e-9), 0.0, 1.0)))
            data *= w
        s = data.sum()
        if s > 0:
            data /= s
        return replace(self, data=data.astype(self.data.dtype, copy=False))

    def halo_matched(self, law: HaloLaw) -> PSF:
        """Subtract the flat pedestal under the wings, scaled to unit sum.

        The level is what remains of the wings after the halo of real stars
        (:func:`~euclid_polish.psf.wings.flat_level`). The result is :attr:`signed`. Apply it before
        :meth:`background_cleaned`, whose taper would bend the level.

        Parameters
        ----------
        law : HaloLaw
            The halo of real stars in the band of the kernel. Only its shape is used.

        Returns
        -------
        PSF

        Raises
        ------
        ValueError
            If the kernel is too small, or its wings do not contain the halo.
        """
        data = np.asarray(self.data, dtype=np.float64)
        usable = PSF_TAPER_INNER_FRAC * min(data.shape) / 2.0 * self.pixel_scale
        data = data - flat_level(data, self.pixel_scale, law, usable_arcsec=usable).level
        data = data / _usable_sum(data, "the kernel without its pedestal")
        return replace(self, data=data.astype(self.data.dtype, copy=False), signed=True)

    def resampled_to(self, target_pixel_scale: float) -> PSF:
        """Return the kernel on a grid with another pixel scale.

        The cubic spline through the kernel is read at the new pixel centers and scaled to unit sum, so
        widths in arcsec are preserved. The middle of the input stamp, at ``(K - 1) / 2`` pixels, becomes
        the middle pixel of an output with odd sides. This holds for even input sides too, where the
        middle lies between pixels. If the PSF peaks elsewhere, call :meth:`recentred` first.

        The output covers the stamp up to the centers of its outermost pixels. Kernels already within
        1e-6 arcsec of the target scale are returned unchanged, whatever their side; see
        :meth:`odd_sided`.

        Parameters
        ----------
        target_pixel_scale : float
            Pixel scale of the result in arcsec.

        Returns
        -------
        PSF

        Raises
        ------
        ValueError
            If either pixel scale is not positive.
        """
        target = _positive("target_pixel_scale", target_pixel_scale)
        if abs(self.pixel_scale - target) < _SCALE_ATOL:
            return self
        return self._on_odd_grid(target)

    def odd_sided(self) -> PSF:
        """Return the kernel with odd sides, its middle on the middle pixel.

        A kernel with an even side has its middle between pixels, so convolving with it shifts the image
        by half a pixel. This interpolates such a kernel by half a pixel and trims it by one. A kernel
        with odd sides is returned unchanged.
        """
        if all(n % 2 == 1 for n in self.shape):
            return self
        return self._on_odd_grid(self.pixel_scale)

    def _on_odd_grid(self, target: float) -> PSF:
        """The kernel on an odd-sided grid of ``target`` arcsec with the same middle, unit sum."""
        step = target / _positive("pixel_scale", self.pixel_scale)
        middle = [(n - 1) / 2.0 for n in self.shape]
        # The small allowance keeps the edge pixel when the division is just below a whole number.
        half = [int(math.floor(m / step + 1e-6)) for m in middle]
        # All positions are inside the stamp; "mirror" only matters for rounding at the very edge.
        out = affine_transform(
            np.asarray(self.data, dtype=np.float64), matrix=[step, step],
            offset=[m - h * step for m, h in zip(middle, half, strict=True)],
            output_shape=tuple(2 * h + 1 for h in half),
            order=3, mode="mirror",
        )
        total = float(out.sum())
        if total > 0:
            out = out / total
        return replace(self, data=out.astype(np.float32), pixel_scale=target)

    def radially_tapered(self, r_in_arcsec: float, r_out_arcsec: float, *,
                         crop: bool = True) -> PSF:
        """Cosine taper from ``r_in_arcsec`` (weight 1) to ``r_out_arcsec``
        (weight 0) about the stamp center, renormalized to sum 1.

        With ``crop`` the stamp is cut to the smallest odd side that holds the
        taper's support (never enlarged). Used to hand a kernel's outer light
        to an analytic far field (``sky/observation/far_field.py``) and to
        remove the flat outer pedestal of the NISP ePSFs.
        """
        if not 0.0 < r_in_arcsec < r_out_arcsec:
            raise ValueError("taper radii must satisfy 0 < r_in < r_out, got "
                             f"({r_in_arcsec!r}, {r_out_arcsec!r})")
        data = np.asarray(self.data, dtype=np.float64)
        H, W = data.shape
        yy, xx = np.indices(data.shape, dtype=np.float64)
        rr = np.hypot(yy - (H - 1) / 2.0, xx - (W - 1) / 2.0) * self.pixel_scale
        t = np.clip((rr - r_in_arcsec) / (r_out_arcsec - r_in_arcsec), 0.0, 1.0)
        data = data * (0.5 * (1.0 + np.cos(np.pi * t)))
        if crop and H % 2 == 1 and W % 2 == 1:
            side = 2 * int(np.ceil(r_out_arcsec / self.pixel_scale)) + 3
            if side < min(H, W):
                i0, j0 = (H - side) // 2, (W - side) // 2
                data = data[i0:i0 + side, j0:j0 + side]
        s = data.sum()
        if s > 0:
            data = data / s
        return replace(self, data=data.astype(self.data.dtype, copy=False))

    def centre_cropped_to(self, side: int, *, renormalise: bool = True) -> PSF:
        """Return a ``(side, side)`` PSF centered on the geometric
        center, padding with zeros if the input is smaller.

        ``side`` must be odd so the center pixel is unambiguous.
        ``renormalise=True`` (default) re-divides by the new sum
        so the cropped kernel still integrates to 1.
        """
        if side % 2 == 0:
            raise ValueError(f"side must be odd, got {side}")
        psf = np.asarray(self.data)
        H, W = psf.shape
        if side > H or side > W:
            pad_h = max(0, (side - H + 1) // 2)
            pad_w = max(0, (side - W + 1) // 2)
            psf = np.pad(psf, ((pad_h, pad_h), (pad_w, pad_w)),
                         mode="constant")
            H, W = psf.shape
        i0 = (H - side) // 2
        j0 = (W - side) // 2
        out = psf[i0 : i0 + side, j0 : j0 + side]
        if renormalise:
            s = float(out.sum())
            if s > 0:
                out = out / s
        return replace(self, data=out.astype(self.data.dtype, copy=False))

    def recentred(self, *, on: str = "peak", subpixel: bool = True) -> PSF:
        """Shift the kernel so its peak / flux centroid lands on the
        geometric center of the stamp.

        ``on`` ∈ {"peak", "centroid"}:
          * ``peak``     — integer-pixel argmax to center (fast, exact).
          * ``centroid`` — flux-weighted (sub-pixel).

        ``subpixel=True`` enables fractional-pixel ``scipy.ndimage.shift``
        with cubic spline (order=3). Set to False to round to the
        nearest integer pixel (cheaper, but leaves up to 0.5 px of
        residual offset).

        Loaders do not call this, because an offset may be real. Call it
        for a PSF that was cut from an image without centering; otherwise
        the offset shifts every image convolved with the kernel.
        """
        H, W = self.data.shape
        cy_geo = (H - 1) / 2.0
        cx_geo = (W - 1) / 2.0
        if on == "peak":
            pky, pkx = np.unravel_index(
                int(np.argmax(self.data)), self.data.shape,
            )
            dy = cy_geo - pky
            dx = cx_geo - pkx
        elif on == "centroid":
            cy, cx = _meas.flux_centroid(self.data)
            if not np.isfinite(cy) or not np.isfinite(cx):
                return self
            dy = cy_geo - cy
            dx = cx_geo - cx
        else:
            raise ValueError(
                f"unknown re-centring anchor {on!r}; choose peak | centroid"
            )
        if not subpixel:
            dy = round(dy)
            dx = round(dx)
        if dy == 0 and dx == 0:
            return self
        shifted = ndi_shift(
            self.data.astype(np.float64), shift=(dy, dx),
            order=3, mode="constant", cval=0.0,
        )
        s = float(shifted.sum())
        if s > 0:
            shifted = shifted / s
        return replace(
            self,
            data=shifted.astype(self.data.dtype, copy=False),
        )

    def rotated(
        self,
        angle_deg: float,
        *,
        order: int = 3,
        clip_negative: bool | None = None,
    ) -> PSF:
        """Rotate the kernel ``angle_deg`` degrees about its center.

        Models the telescope ROLL: the diffraction spikes are fixed in the
        instrument frame, but each Euclid pointing has a different roll, so
        the PSF appears rotated by that angle in the North-up MER mosaic.
        Convolving a North-up scene with a roll-θ-rotated kernel reproduces
        a given roll, so per-scene random rotation lets the model see the
        full roll family without ever blending two orientations into an
        unphysical multi-spike PSF.

        Direction matches ``scipy.ndimage.rotate`` (verified: a whole
        quarter-turn equals ``np.rot90(k=round(angle/90))``).

        Whole multiples of 90° take the **exact** ``np.rot90`` path — no
        interpolation, no flux loss, no ringing. Any other angle resamples
        onto the rotated grid with a spline (``order``: 3 = cubic, 1 =
        bilinear). The kernel is odd-sided and (after ``.recentred()``)
        centered, so rotation is about the true center pixel and the peak
        stays put.

        ``clip_negative`` zeroes the small negative pixels a
        cubic spline rings into the sharp spikes. By default it is on, except
        for a :attr:`signed` kernel. The result is then
        renormalized to sum=1 (interpolation does not conserve flux
        exactly). ``mode="constant"`` fills the rotated-in corners with 0
        (sky); rotation preserves radius-from-centre, so all energy within
        radius ``N/2`` stays in frame at every angle and the corner-clipped
        wing flux (typically <~1% at our kernel sizes) is absorbed by the
        renormalisation.
        """
        clip_negative = not self.signed if clip_negative is None else clip_negative
        angle = float(angle_deg) % 360.0
        if angle == 0.0:
            return self
        if angle % 90.0 == 0.0:
            # Exact quarter-turn: index remap, no interpolation.
            out = np.rot90(np.asarray(self.data), k=int(round(angle / 90.0)) % 4)
        else:
            interpolation_order = cast(_SplineOrder, int(order))
            out = ndi_rotate(
                self.data.astype(np.float64), angle,
                reshape=False, order=interpolation_order,
                mode="constant", cval=0.0,
            )
            if clip_negative:
                out = np.clip(out, 0.0, None)
        out = np.ascontiguousarray(out, dtype=np.float64)
        s = float(out.sum())
        if s > 0:
            out = out / s
        return replace(
            self,
            data=out.astype(self.data.dtype, copy=False),
        )

    def elastic_warp(
        self,
        alpha: float,
        sigma: float,
        *,
        seed: int | None = None,
        order: int = 1,
        clip_negative: bool | None = None,
        displacement: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> PSF:
        """Return a smoothly, randomly warped PSF kernel.

        This is the flux-preserving equivalent of the original POLISH
        ``elastic_transform`` augmentation: two independent uniform random
        displacement fields are Gaussian-smoothed by ``sigma`` pixels and
        scaled by ``alpha``, then the kernel is sampled at the displaced
        coordinates.  ``seed`` makes the coordinate deformation replayable;
        applying the same seed to same-shaped kernels gives every band the
        same geometric warp for one physical exposure.

        The operation is intended for forward-model augmentation, not for
        deforming an HR target.  Bilinear interpolation (``order=1``) matches
        the reference implementation, reflected boundaries avoid artificial
        zero seams, negative interpolation values are clipped (by default, except
        for a :attr:`signed` kernel), and the result
        is renormalized to unit sum so a warp cannot change source flux.
        ``alpha=0`` is an exact no-op.
        """
        clip_negative = not self.signed if clip_negative is None else clip_negative
        alpha = float(alpha)
        sigma = float(sigma)
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if int(order) < 0 or int(order) > 5:
            raise ValueError(f"order must be in [0, 5], got {order}")
        if alpha == 0.0:
            return self

        if np.ndim(self.data) != 2:
            raise ValueError(f"PSF data must be 2-D, got shape {np.shape(self.data)}")
        if displacement is None:
            dy, dx = self.elastic_displacement(
                np.shape(self.data), alpha, sigma, seed=seed,
            )
        else:
            dy, dx = displacement
            if dy.shape != np.shape(self.data) or dx.shape != np.shape(self.data):
                raise ValueError(
                    "elastic displacement shape must match PSF data: "
                    f"dy={dy.shape}, dx={dx.shape}, PSF={np.shape(self.data)}"
                )
        if int(order) == 1:
            # The forward model's bilinear warp: map_coordinates(order=1,
            # mode="reflect") as a GIL-free kernel in the PSF's own dtype.
            # numba takes native byte order only; a native array passes through uncopied.
            native = np.asarray(self.data, dtype=self.data.dtype.newbyteorder("="))
            out = bilinear_warp_reflect(native, dy, dx)
            if clip_negative:
                np.maximum(out, 0.0, out=out)
            total = float(out.sum(dtype=np.float64))
            if total > 0.0:
                out /= out.dtype.type(total)
            return replace(
                self,
                data=out.astype(self.data.dtype, copy=False),
                # A cached measurement from the unwarped kernel is no longer true.
                fwhm_arcsec=None,
            )
        data = np.asarray(self.data, dtype=np.float64)
        yy, xx = np.indices(data.shape, dtype=np.float64)
        interpolation_order = cast(_SplineOrder, int(order))
        out = map_coordinates(
            data, (yy + dy, xx + dx), order=interpolation_order, mode="reflect",
        )
        if clip_negative:
            out = np.clip(out, 0.0, None)
        out = np.ascontiguousarray(out, dtype=np.float64)
        total = float(out.sum())
        if total > 0.0:
            out /= total
        return replace(
            self,
            data=out.astype(self.data.dtype, copy=False),
            # A cached measurement from the unwarped kernel is no longer true.
            fwhm_arcsec=None,
        )

    @staticmethod
    def elastic_displacement(
        shape: tuple[int, int],
        alpha: float,
        sigma: float,
        *,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the replayable ``(dy, dx)`` field for an elastic warp.

        Keeping coordinate generation separate lets a multi-band exposure
        reuse one physical deformation for every same-shaped PSF kernel. That
        avoids repeating the two Gaussian filters four times while preserving
        exactly the same geometry across bands.
        """
        if len(shape) != 2:
            raise ValueError(f"shape must contain two positive sizes, got {shape}")
        validated_shape = (int(shape[0]), int(shape[1]))
        alpha = float(alpha)
        sigma = float(sigma)
        if any(v <= 0 for v in validated_shape):
            raise ValueError(
                f"shape must contain two positive sizes, got {validated_shape}"
            )
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        # The same draws as ever (record generation and resume replay their
        # random streams), smoothed in float32: half the memory traffic, and
        # sub-micro-pixel geometry differences.
        rng = np.random.default_rng(seed)
        scale = np.float32(alpha)
        dy = gaussian_filter(
            rng.uniform(-1.0, 1.0, size=validated_shape).astype(np.float32),
            sigma, mode="reflect",
        ) * scale
        dx = gaussian_filter(
            rng.uniform(-1.0, 1.0, size=validated_shape).astype(np.float32),
            sigma, mode="reflect",
        ) * scale
        return dy, dx

    def convolved_with(self, image: np.ndarray) -> np.ndarray:
        """``scipy.signal.fftconvolve(image, self.data, mode='same')``.

        Returns a numpy array, NOT a ``PSF`` — the result is an image
        rendered through this PSF, not another PSF. The kernel is
        defensively normalized to sum=1 here (so a convolution can't
        silently rescale flux), matching the contract every
        downstream consumer (pair-gen, trainer augmentations) already
        relies on.
        """
        k = self.with_unit_sum().data
        # Same numbers as fftconvolve(mode="same") on the shortest exact
        # circular FFT (1024² rather than 1536² for a 510² field and a
        # 1023² kernel).
        return same_convolve(
            np.asarray(image, dtype=np.float32), k,
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # I/O — FITS save / load
    # ------------------------------------------------------------------

    def save(
        self,
        output_dir: str,
        filename: str = DEFAULT_PSF_FITS_FILENAME,
    ) -> str:
        """Write the PSF to ``output_dir/filename`` and return the path.

        The pixels are written with unit sum. The header states the pixel scale and, when known, the
        FWHM, the oversampling and the provenance stamp.
        """
        os.makedirs(output_dir, exist_ok=True)
        fits_path = os.path.join(output_dir, filename)
        unit = self.with_unit_sum()
        hdu = fits.PrimaryHDU(data=unit.data.astype(np.float32))
        hdu.header["PXSCALE"] = (
            float(unit.pixel_scale), "Pixel scale (arcsec/pixel)",
        )
        if unit.oversampling is not None:
            hdu.header["OVERSAMP"] = (
                int(unit.oversampling), "EPSFBuilder oversampling factor",
            )
        if unit.fwhm_arcsec is not None:
            hdu.header["FWHM"] = (
                float(unit.fwhm_arcsec), "Measured FWHM (arcsec)",
            )
        if unit.signed:
            hdu.header["SIGNED"] = SIGNED_CARD
        write_contains_pixel(hdu.header, unit)
        # FITS header values are strict 7-bit ASCII — no em-dashes, no
        # smart quotes. Stick to plain ASCII text.
        hdu.header["COMMENT"] = (
            "Written by euclid_polish.psf.PSF.save -- sum=1 normalised."
        )
        if self.stamp is not None:
            write_stamp_cards(hdu.header, self.stamp)
        fits.HDUList([hdu]).writeto(fits_path, overwrite=True)
        return fits_path

    @classmethod
    def from_fits(
        cls,
        fits_path: str | os.PathLike[str],
        *,
        normalise: bool = True,
        pixel_scale: float | None = None,
        ext: int | str | None = None,
    ) -> PSF:
        """Read a PSF from a FITS image.

        Parameters
        ----------
        fits_path : path-like
            The file.
        normalise : bool, optional
            Scale the kernel to unit sum, as every convolution expects. False keeps the raw values.
        pixel_scale : float, optional
            Pixel scale in arcsec. It takes precedence over the header. By default it is read from
            ``PXSCALE`` or ``PIXSCALE`` of the extension, then of the primary header.
        ext : int or str, optional
            Extension number or name. By default the primary image, which in a file written by
            :meth:`PSFSet.save` is the mean of the set.

        Returns
        -------
        PSF

        Raises
        ------
        ValueError
            If the pixel scale is neither given nor in the header, or the kernel cannot be normalized.
        OSError
            If the extension has no image.
        """
        with fits.open(fits_path) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            hdu = primary if ext is None else cast(fits.ImageHDU, hdul[ext])
            if hdu.data is None:
                hint = "; pass ext= to read another extension" if ext is None and len(hdul) > 1 else ""
                raise OSError(f"PSF FITS has no image data: {fits_path}{hint}")
            data = np.asarray(hdu.data, dtype=np.float32)
            scale = resolve_pixel_scale(pixel_scale, str(fits_path), hdu.header, primary.header)
            header = hdu.header
            stamp = read_stamp_cards(primary.header)
        psf = cls(
            data=data,
            pixel_scale=scale,
            fwhm_arcsec=float(cast(Any, header["FWHM"])) if "FWHM" in header else None,
            oversampling=int(cast(Any, header["OVERSAMP"])) if "OVERSAMP" in header else None,
            signed=bool(header.get("SIGNED", False)),
            contains_pixel=read_contains_pixel(header),
        )
        if normalise:
            psf = psf.with_unit_sum(f"the PSF of {fits_path}")
        if stamp is not None:
            psf = psf.with_stamp(stamp)
        return psf
