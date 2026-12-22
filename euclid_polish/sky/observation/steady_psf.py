"""A PSF draw whose warp leaves the sources in place and whose kernels keep their negative pixels.

:class:`~euclid_polish.psf.EnsemblePSF` warps a kernel with a random displacement field. The field also moves
the core, so the observation is shifted against its target, by 6 mas per axis in VIS at a strength of 5 and by
24 mas at 20. It also clips negative pixels after the roll and after the warp. Measured kernels scatter around
zero in their wings, so clipping leaves the positive half and raises a halo. :class:`SteadyEnsemblePSF` can
avoid either.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.psf import PSF
from euclid_polish.psf.fast_ops import bilinear_warp_reflect
from euclid_polish.psf.model import ElasticWarp, EnsemblePSF
from euclid_polish.psf.psf_set import PSFSample, PSFSet

#: What a warp does to the position of a source: move it with the field, or keep the sharpest core in place.
WARP_CENTERS = ("free", "core")
#: What the roll and the warp do with negative pixels of a kernel.
NEGATIVE_PIXELS = ("clip", "keep")

# The core is weighed by a Gaussian of this sigma in HR pixels, about twice that of the VIS core, which leaves
# out the wings and their noise. The crop holds the weight out to 8 sigma.
_CORE_SIGMA = 3.0
_CORE_HALF = 24
# The bilinear warp follows a shift to first order, so each step removes nearly all of what is left.
_CORE_TOLERANCE = 1e-3
_CORE_STEPS = 20


def check_warp_center(center: str) -> None:
    """Raise ValueError unless ``center`` is one of :data:`WARP_CENTERS`."""
    if center not in WARP_CENTERS:
        raise ValueError(f"psf_warp_center must be one of {', '.join(WARP_CENTERS)}; got {center!r}")


def check_negative_pixels(negative: str) -> None:
    """Raise ValueError unless ``negative`` is one of :data:`NEGATIVE_PIXELS`."""
    if negative not in NEGATIVE_PIXELS:
        raise ValueError(f"psf_negative_pixels must be one of {', '.join(NEGATIVE_PIXELS)}; got {negative!r}")


@dataclass(frozen=True)
class _SteadySample(PSFSample):
    """A draw that keeps what its bands share: displacement fields by kernel shape, and the rolled kernels."""

    displacements: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False, compare=False)
    rolled: dict[str, PSF] = field(default_factory=dict, repr=False, compare=False)


class SteadyEnsemblePSF(EnsemblePSF):
    """An :class:`~euclid_polish.psf.EnsemblePSF` with corrections to its roll and warp.

    It draws the same members, angles and warps from a generator as its parent.

    Parameters
    ----------
    sets : mapping of str to PSFSet
        The kernels of every band.
    center : {"free", "core"}, optional
        ``"core"`` adds a constant to the displacement field, so that the core of the sharpest band keeps its
        centroid. All bands get the same constant and keep their registration.
    negative : {"clip", "keep"}, optional
        ``"keep"`` leaves the negative pixels that a kernel has or that the spline of the roll makes.
    unrotated_prob, warp, instrument
        As for the parent.
    """

    def __init__(
        self,
        sets: Mapping[str, PSFSet],
        *,
        center: str = "free",
        negative: str = "clip",
        unrotated_prob: float = 1.0,
        warp: ElasticWarp | None = None,
        instrument: Instrument = EUCLID,
    ) -> None:
        check_warp_center(center)
        check_negative_pixels(negative)
        super().__init__(sets, unrotated_prob=unrotated_prob, warp=warp, instrument=instrument)
        self.center = center
        self.negative = negative
        self._sharpest = min(instrument.bands, key=lambda band: band.psf_fwhm_arcsec).name

    def __repr__(self) -> str:
        return f"Steady{super().__repr__()[:-1]}, center={self.center!r}, negative={self.negative!r})"

    def sample(self, rng: np.random.Generator) -> PSFSample:
        """Draw the member, angle and warp of one scene."""
        drawn = super().sample(rng)
        return _SteadySample(**{name: getattr(drawn, name) for name in PSFSample.__dataclass_fields__})

    def kernel(self, band: str, sample: PSFSample | None) -> PSF:
        """The kernel of ``band`` for one draw, or the mean of its members for None."""
        if sample is None:
            return super().kernel(band, None)
        self.instrument.index(band)
        psf = self._rolled(band, sample)
        if sample.warp_seed is None or not sample.warp_alpha > 0.0:
            return psf
        height, width = psf.data.shape
        return psf.elastic_warp(
            sample.warp_alpha, sample.warp_sigma, seed=int(sample.warp_seed), order=1,
            clip_negative=self.negative == "clip", displacement=self._displacement((height, width), sample))

    def _rolled(self, band: str, sample: PSFSample) -> PSF:
        """The member of ``band`` that ``sample`` names, rolled."""
        memo = sample.rolled if isinstance(sample, _SteadySample) else {}
        if band not in memo:
            pset = self.sets[band]
            psf = pset.psfs[min(int(sample.index), pset.n - 1)]
            if sample.angle is not None:
                psf = psf.rotated(float(sample.angle), order=3, clip_negative=self.negative == "clip")
            memo[band] = psf
        return memo[band]

    def _displacement(self, shape: tuple[int, int], sample: PSFSample) -> tuple[np.ndarray, np.ndarray]:
        """The displacement field for kernels of ``shape``, with the constant that keeps the core."""
        memo = sample.displacements if isinstance(sample, _SteadySample) else {}
        if shape not in memo:
            assert sample.warp_seed is not None
            dy, dx = PSF.elastic_displacement(
                shape, sample.warp_alpha, sample.warp_sigma, seed=int(sample.warp_seed))
            if self.center == "core":
                shift_y, shift_x = core_shift(np.asarray(self._rolled(self._sharpest, sample).data), dy, dx)
                dy, dx = dy + np.float32(shift_y), dx + np.float32(shift_x)
            memo[shape] = dy, dx
        return memo[shape]

    def fingerprint(self) -> str:
        """A short hash of every kernel, of the settings of the draw and of the two corrections."""
        parent = super().fingerprint()
        return hashlib.sha256(f"{parent} {self.center} {self.negative}".encode()).hexdigest()[:len(parent)]


def _core(image: np.ndarray, half: int) -> np.ndarray:
    """The middle of an image with odd sides."""
    middle_y, middle_x = (n // 2 for n in image.shape)
    return image[middle_y - half:middle_y + half + 1, middle_x - half:middle_x + half + 1]


def core_centroid(kernel: np.ndarray) -> tuple[float, float]:
    """Centroid of the core under a fixed Gaussian weight, ``(y, x)`` in pixels from the middle."""
    half = min(_CORE_HALF, *(n // 2 for n in kernel.shape))
    core = _core(kernel, half).astype(np.float64)
    offset = np.arange(-half, half + 1)
    weight = np.exp(-0.5 * (offset / _CORE_SIGMA) ** 2)
    weighted = core * weight[:, None] * weight
    total = weighted.sum()
    return float((weighted.sum(1) * offset).sum() / total), float((weighted.sum(0) * offset).sum() / total)


def core_shift(kernel: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> tuple[float, float]:
    """Constants to add to a displacement field so that it leaves the core of ``kernel`` in place.

    Parameters
    ----------
    kernel : ndarray
        Kernel of the sharpest band, before the warp.
    dy, dx : ndarray
        The field in pixels, for this kernel or for one of another shape. The middles are matched.

    Returns
    -------
    tuple of float
        Constants for ``dy`` and ``dx``.

    Raises
    ------
    RuntimeError
        If the core cannot be put back to within a thousandth of a pixel.
    """
    half = min(_CORE_HALF, *(n // 2 for n in kernel.shape), *(n // 2 for n in dy.shape))
    core = np.asarray(_core(kernel, half), np.float32)
    core_dy, core_dx = _core(dy, half), _core(dx, half)
    target_y, target_x = core_centroid(core)
    shift_y = shift_x = 0.0
    off_y = off_x = math.inf
    for _ in range(_CORE_STEPS):
        warped = bilinear_warp_reflect(
            np.ascontiguousarray(core), core_dy + np.float32(shift_y), core_dx + np.float32(shift_x))
        y, x = core_centroid(warped)
        # The warp reads the kernel at the displaced place, so a larger displacement moves the core back.
        off_y, off_x = y - target_y, x - target_x
        if max(abs(off_y), abs(off_x)) < _CORE_TOLERANCE:
            return shift_y, shift_x
        shift_y += off_y
        shift_x += off_x
    raise RuntimeError(f"the core is still {max(abs(off_y), abs(off_x)):.3g} HR pixels off after "
                       f"{_CORE_STEPS} steps of the warp correction")


def with_kernels(psf: EnsemblePSF, sets: Mapping[str, PSFSet]) -> EnsemblePSF:
    """``psf`` with other kernels and the same draw."""
    if isinstance(psf, SteadyEnsemblePSF):
        return SteadyEnsemblePSF(sets, center=psf.center, negative=psf.negative, instrument=psf.instrument,
                                 warp=psf.warp, unrotated_prob=psf.unrotated_prob)
    return EnsemblePSF(sets, instrument=psf.instrument, warp=psf.warp, unrotated_prob=psf.unrotated_prob)
