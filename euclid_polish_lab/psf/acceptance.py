"""Whether a set of kernels has the shape of real stars: its width, its ripple and its wings.

The three checks catch the defects that extractions have had: NISP kernels 6 to 9% too narrow with a
checkerboard of a fifth of the peak (no smoothing between iterations), a VIS kernel 15% too wide (smoothing
it), and a pedestal that puts 6 to 9% of the light beyond 5.5 arcsec (no local sky).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import convolve1d, map_coordinates
from scipy.optimize import least_squares

from euclid_polish.instrument import EUCLID
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.wings import radius_map

#: Radius in arcsec of the pixels in the Moffat fit.
_FIT_RADIUS_ARCSEC = {"VIS": 0.5, "Y_E": 0.7, "J_E": 0.7, "H_E": 0.7}
#: Half side in pixels of the stamps that are fitted.
_STAMP_HALF_PX = 12
#: Half side in arcsec of the part of the kernel that is searched for ripple.
_RIPPLE_HALF_ARCSEC = 0.75
#: Fewest held-out stars that give a width.
MIN_STARS = 10


@dataclass(frozen=True)
class KernelLimits:
    """What a kernel set may differ from real stars.

    Parameters
    ----------
    width : float, optional
        Largest relative difference between the widths of the kernels and of the held-out stars.
    ripple : float, optional
        Largest ripple, as a share of the peak.
    ripple_bands : tuple of str, optional
        Bands in which the ripple is limited. The VIS core is about as narrow as the filter that isolates the
        ripple, so part of what it finds there is the star itself.
    wings : float, optional
        Largest relative difference of the light in the wings from the halo law, which is itself known to 25%.
    """

    width: float = 0.02
    ripple: float = 0.02
    ripple_bands: tuple[str, ...] = ("Y_E", "J_E", "H_E")
    wings: float = 0.25


@dataclass(frozen=True)
class KernelReport:
    """The measured shape of the kernels of one band, and why they fail."""

    band: str
    n_kernels: int
    kernel_fwhm_arcsec: float
    """Median over the kernels."""
    star_fwhm_arcsec: float
    """Median over the held-out stars."""
    star_fwhm_error: float
    """Standard error of that median, relative to it."""
    n_stars: int
    ripple: float
    """Median over the kernels."""
    light: dict[float, float]
    """Mean share of the light beyond each radius in arcsec."""
    expected_light: dict[float, float]
    """The same for a real star."""
    failures: list[str] = field(default_factory=list)

    @property
    def width_ratio(self) -> float:
        return self.kernel_fwhm_arcsec / self.star_fwhm_arcsec


def moffat_fwhm(stamp: np.ndarray, band: str) -> float:
    """Width of a star or a sampled kernel: FWHM of an elliptical Moffat (geometric mean).

    The fit is least squares over the pixels closer than 0.5 (VIS) or 0.7 arcsec (NISP) to the middle,
    weighted by ``1 / sqrt(value + 0.002 peak)``, with free center, amplitude, width, wing slope, ellipticity
    and background.

    Parameters
    ----------
    stamp : ndarray, shape (n, n), n odd
        The object within 3 pixels of the middle, on pixels of the delivered images.
    band : str

    Returns
    -------
    float
        FWHM in arcsec, or NaN if the fit fails.
    """
    scale = EUCLID.lr_scale_arcsec
    half = stamp.shape[0] // 2
    y, x = np.indices(stamp.shape) - half
    inside = np.hypot(y, x) * scale < _FIT_RADIUS_ARCSEC[band]
    y, x, values = y[inside], x[inside], np.asarray(stamp, dtype=np.float64)[inside]
    peak = values.max()
    if not (np.isfinite(values).all() and peak > 0):
        return math.nan
    values = values / peak
    weight = 1.0 / np.sqrt(np.maximum(values, 0.0) + 0.002)

    def residual(p: np.ndarray) -> np.ndarray:
        amplitude, y0, x0, core, slope, e1, e2, level = p
        dy, dx = y - y0, x - x0
        q = ((1 + e1) * dx * dx + (1 - e1) * dy * dy + 2 * e2 * dx * dy) / core ** 2
        return (amplitude * (1.0 + q) ** (-slope) + level - values) * weight

    near = np.maximum(values, 0.0) * (np.hypot(y, x) <= 3)
    start = [1.0, (near * y).sum() / near.sum(), (near * x).sum() / near.sum(),
             1.3 if band == "VIS" else 3.0, 2.5, 0.0, 0.0, 0.0]
    fit = least_squares(residual, start, bounds=([0, -3, -3, 0.2, 1.0, -0.6, -0.6, -1.0],
                                                 [100, 3, 3, 15, 20, 0.6, 0.6, 1.0]))
    core, slope, e1, e2 = fit.x[3:7]
    round_width = 2.0 * core * math.sqrt(2.0 ** (1.0 / slope) - 1.0) * scale
    return round_width * (1.0 - e1 ** 2 - e2 ** 2) ** -0.25 if fit.success else math.nan


def kernel_fwhm(psf: PSF, band: str) -> float:
    """:func:`moffat_fwhm` of a kernel read at the centers of the delivered pixels.

    An ePSF already holds the pixel response, so its values at the pixel centers are the image of a star. The
    result is the mean over four places of the star inside its pixel.
    """
    step = EUCLID.lr_scale_arcsec / psf.pixel_scale
    grid = np.arange(-_STAMP_HALF_PX, _STAMP_HALF_PX + 1) * step
    middle = (psf.data.shape[0] - 1) / 2.0
    widths = []
    for dy in (-0.25, 0.25):
        for dx in (-0.25, 0.25):
            rows, columns = np.meshgrid(middle + grid + dy * step, middle + grid + dx * step, indexing="ij")
            stamp = map_coordinates(psf.data.astype(np.float64), [rows, columns], order=3)
            widths.append(moffat_fwhm(stamp, band))
    return float(np.mean(widths))


def kernel_ripple(psf: PSF) -> float:
    """Largest departure of the core of a kernel from its smooth version, as a share of the peak.

    The smooth version is ``2 S - S(S)`` with ``S`` the binomial filter 1-2-1 in both directions. It removes
    the pattern that alternates from pixel to pixel and keeps slow changes.
    """
    half = int(round(_RIPPLE_HALF_ARCSEC / psf.pixel_scale))
    rows, columns = (side // 2 for side in psf.data.shape)
    core = psf.data[rows - half - 2:rows + half + 3, columns - half - 2:columns + half + 3].astype(np.float64)
    once = _binomial(core)
    ripple = np.abs(core - (2.0 * once - _binomial(once)))[2:-2, 2:-2]
    return float(ripple.max() / core.max())


def _binomial(image: np.ndarray) -> np.ndarray:
    weights = [0.25, 0.5, 0.25]
    return np.asarray(convolve1d(convolve1d(image, weights, axis=0), weights, axis=1))


def light_beyond(psf: PSF, radius_arcsec: float) -> float:
    """Share of the light of a kernel farther than ``radius_arcsec`` from the middle."""
    data = psf.data.astype(np.float64)
    return float(data[radius_map(data.shape, psf.pixel_scale) > radius_arcsec].sum() / data.sum())


def check_kernels(psf_set: PSFSet, band: str, star_stamps: Sequence[np.ndarray],
                  expected_light: Mapping[float, float], limits: KernelLimits = KernelLimits()
                  ) -> KernelReport:
    """Compare the kernels of one band with real stars.

    Parameters
    ----------
    psf_set : PSFSet
        The kernels as the simulation loads them, at the scale of the extraction (0.05 arcsec).
    band : str
    star_stamps : sequence of ndarray
        Unsaturated stars that did not go into the kernels, as :func:`moffat_fwhm` takes them.
    expected_light : mapping of float to float
        Radius in arcsec to the share of the light of a real star beyond it.
    limits : KernelLimits, optional

    Returns
    -------
    KernelReport
        Its ``failures`` are empty if the kernels pass.

    Raises
    ------
    ValueError
        If fewer than 10 stars can be fitted.
    """
    widths = np.array([moffat_fwhm(stamp, band) for stamp in star_stamps])
    widths = widths[np.isfinite(widths)]
    if len(widths) < MIN_STARS:
        raise ValueError(f"{band}: {len(widths)} star(s) could be fitted; the width needs {MIN_STARS}")
    star = float(np.median(widths))
    spread = 1.4826 * float(np.median(np.abs(widths - star)))
    report = KernelReport(
        band=band, n_kernels=psf_set.n,
        kernel_fwhm_arcsec=float(np.median([kernel_fwhm(psf, band) for psf in psf_set.psfs])),
        star_fwhm_arcsec=star, star_fwhm_error=1.2533 * spread / math.sqrt(len(widths)) / star,
        n_stars=len(widths),
        ripple=float(np.median([kernel_ripple(psf) for psf in psf_set.psfs])),
        light={r: float(np.mean([light_beyond(psf, r) for psf in psf_set.psfs])) for r in expected_light},
        expected_light=dict(expected_light))
    report.failures.extend(_failures(report, limits))
    return report


def _failures(report: KernelReport, limits: KernelLimits) -> list[str]:
    found = []
    if not abs(report.width_ratio - 1.0) <= limits.width:
        found.append(f"width is {report.width_ratio:.3f} of held-out stars, allowed "
                     f"{1 - limits.width:.2f} to {1 + limits.width:.2f}")
    if report.band in limits.ripple_bands and not report.ripple <= limits.ripple:
        found.append(f"ripple is {report.ripple:.1%} of the peak, allowed {limits.ripple:.0%}")
    for radius, expected in report.expected_light.items():
        ratio = report.light[radius] / expected
        if not abs(ratio - 1.0) <= limits.wings:
            found.append(f"light beyond {radius:g} arcsec is {ratio:.2f} of a real star, allowed "
                         f"{1 - limits.wings:.2f} to {1 + limits.wings:.2f}")
    return found


def format_reports(reports: Sequence[KernelReport]) -> str:
    """The reports as a table, with the reasons of every failure under it."""
    radii = list(reports[0].expected_light) if reports else []
    head = f"{'band':5} {'n':>3} {'FWHM':>7} {'stars':>7} {'ratio':>6} {'+-':>6} {'n*':>4} {'ripple':>7}"
    head += "".join(f" {f'>{r:g}as':>8} {'law':>6} {'ratio':>6}" for r in radii) + "  result"
    lines = [head]
    for r in reports:
        line = (f"{r.band:5} {r.n_kernels:3d} {r.kernel_fwhm_arcsec:7.4f} {r.star_fwhm_arcsec:7.4f} "
                f"{r.width_ratio:6.3f} {r.star_fwhm_error:6.3f} {r.n_stars:4d} {r.ripple:7.4f}")
        line += "".join(f" {r.light[q]:8.4f} {r.expected_light[q]:6.4f} "
                        f"{r.light[q] / r.expected_light[q]:6.2f}"
                        for q in radii)
        lines.append(line + ("  FAIL" if r.failures else "  pass"))
    lines += [f"{r.band}: {reason}" for r in reports for reason in r.failures]
    return "\n".join(lines)


__all__ = ["MIN_STARS", "KernelLimits", "KernelReport", "check_kernels", "format_reports", "kernel_fwhm",
           "kernel_ripple", "light_beyond", "moffat_fwhm"]
