"""PSF models: what the forward model convolves each band of a scene with.

A :class:`PSFModel` splits the work in two. :meth:`PSFModel.sample` makes one random draw per scene, and
:meth:`PSFModel.kernel` turns that draw into the kernel of a band. Because all bands use the same draw,
they see the same pointing.

:class:`EnsemblePSF` draws from measured kernels, :class:`CallablePSF` from a function.
:func:`as_psf_model` makes a model from whatever is at hand::

    model = as_psf_model({"VIS": "vis.fits", "Y_E": PSF.gaussian(0.4), "J_E": ..., "H_E": ...})
    kernel = model.kernel("VIS", model.sample(rng))
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_set import PSFSample, PSFSet

# Kernels that sum to 1 within this are kept bit for bit. Single-precision kernels miss 1 by rounding, and
# the convolution divides by the sum anyway; scaling twice would only change the last bit of every pixel.
_UNIT_SUM_TOL = 1e-4

_FINGERPRINT_CHARS = 12
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ElasticWarp:
    """Random smooth deformation of the kernels of a scene, the same in every band.

    See :meth:`euclid_polish.psf.PSF.elastic_warp`.

    Parameters
    ----------
    prob : float
        Probability that a scene is warped, in [0, 1].
    alpha_max : float
        Largest amplitude of the displacement field in HR pixels, before smoothing. The amplitude of a
        scene is uniform between 0 and this.
    sigma : float, optional
        Smoothing length of the displacement field in HR pixels.
    """

    prob: float
    alpha_max: float
    sigma: float = 3.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {self.prob!r}")
        if not (math.isfinite(self.alpha_max) and self.alpha_max >= 0.0):
            raise ValueError(f"alpha_max must be finite and at least 0, got {self.alpha_max!r}")
        if not (math.isfinite(self.sigma) and self.sigma > 0.0):
            raise ValueError(f"sigma must be finite and positive, got {self.sigma!r}")


class PSFModel(ABC):
    """The PSF of every band of an instrument, drawn once per scene.

    A subclass sets :attr:`instrument` and implements :meth:`sample` and :meth:`kernel`. Kernels should be
    on the HR grid of the instrument, have odd sides with the PSF in the middle, and sum to 1. The forward
    models pass every kernel through :func:`on_hr_grid`, which corrects one that is not, and leaves the
    others as they are.

    Attributes
    ----------
    instrument : Instrument
        The bands the model covers and the grid of its kernels.
    """

    instrument: Instrument

    @property
    def band_names(self) -> tuple[str, ...]:
        """Names of the bands the model covers, in channel order."""
        return self.instrument.band_names

    @abstractmethod
    def sample(self, rng: np.random.Generator) -> Any:
        """Draw what is random about the PSF of one scene. Pass the result to :meth:`kernel`."""

    @abstractmethod
    def kernel(self, band: str, sample: Any) -> PSF:
        """The kernel of ``band`` for one draw. Raises ValueError for an unknown band."""

    def fingerprint(self) -> str:
        """A short hash that identifies the model in records and logs.

        This default hashes the kernels of one draw with a fixed seed. Models that differ only in how
        often they draw each kernel can therefore share a fingerprint.
        """
        sample = self.sample(np.random.default_rng(0))
        return _fingerprint(
            type(self).__name__, self.instrument,
            (self.kernel(name, sample) for name in self.band_names),
        )

    @staticmethod
    def gaussian(instrument: Instrument = EUCLID) -> EnsemblePSF:
        """Round Gaussians with the nominal ``psf_fwhm_arcsec`` of each band."""
        scale = instrument.hr_scale_arcsec
        return EnsemblePSF(
            {band.name: PSFSet.from_psfs([PSF.gaussian(band.psf_fwhm_arcsec, scale)])
             for band in instrument.bands},
            instrument=instrument,
        )


@dataclass(frozen=True)
class _EnsembleSample(PSFSample):
    """A :class:`PSFSample` that keeps its displacement fields, one per kernel shape.

    Making a field costs more than applying it. Bands with kernels of the same shape share one, and it
    is freed with the sample.
    """

    displacements: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False, compare=False)


class EnsemblePSF(PSFModel):
    """Draws one kernel per scene from a set of measured kernels in each band.

    Each draw picks one member, with probability proportional to its star count, and may rotate and warp
    it. Member ``i`` should be the same place in the field in every band, because all bands use the same
    index, angle and warp. The index is drawn from the band with the most members. A band with one
    member has a fixed PSF. A band with several members but fewer than that uses its last one for the
    indices it lacks, so that some scenes combine different places of the field; a warning says so.

    Parameters
    ----------
    sets : mapping of str to PSFSet
        The kernels of every band of ``instrument``. They are resampled to its HR grid, given odd sides
        and scaled to unit sum where needed. Kernels that already comply are used bit for bit.
    unrotated_prob : float, optional
        Probability that a scene uses the kernel as it is. Otherwise it is rotated by a random whole
        number of degrees, for the roll angle of the telescope.
    warp : ElasticWarp, optional
        Random deformation. None means no deformation.
    instrument : Instrument, optional
        The bands and the HR grid.

    Raises
    ------
    ValueError
        If ``sets`` does not name exactly the bands of ``instrument``, or a kernel cannot be normalized.
    """

    def __init__(
        self,
        sets: Mapping[str, PSFSet],
        *,
        unrotated_prob: float = 1.0,
        warp: ElasticWarp | None = None,
        instrument: Instrument = EUCLID,
    ) -> None:
        _check_bands(sets, instrument)
        if not 0.0 <= unrotated_prob <= 1.0:
            raise ValueError(f"unrotated_prob must be in [0, 1], got {unrotated_prob!r}")
        self.instrument = instrument
        self.unrotated_prob = float(unrotated_prob)
        self.warp = warp
        self._sets = {name: _set_on_grid(pset, instrument, name) for name, pset in sets.items()}
        self._reference = max(self._sets.values(), key=lambda pset: pset.n)
        if any(1 < pset.n < self._reference.n for pset in self._sets.values()):
            counts = ", ".join(f"{name} {self._sets[name].n}" for name in self.band_names)
            _LOGGER.warning("The bands have different numbers of PSFs (%s). A band with fewer uses its last "
                            "PSF for the places it lacks, so some scenes combine PSFs of different places "
                            "in the field. Extract the PSFs of all bands from the same clusters of stars.",
                            counts)
        self._hash: str | None = None

    def __repr__(self) -> str:
        counts = ", ".join(f"{name}: {self._sets[name].n}" for name in self.band_names)
        return f"EnsemblePSF({counts}, unrotated_prob={self.unrotated_prob:g}, warp={self.warp})"

    @property
    def sets(self) -> Mapping[str, PSFSet]:
        """The kernels of every band on the HR grid. Read only."""
        return MappingProxyType(self._sets)

    def sample(self, rng: np.random.Generator) -> PSFSample:
        """Draw the member, angle and warp of one scene."""
        warp = self.warp or ElasticWarp(prob=0.0, alpha_max=0.0)
        drawn = self._reference.draw_sample(
            rng, use_unrotated_prob=self.unrotated_prob,
            warp_prob=warp.prob, warp_alpha_max=warp.alpha_max, warp_sigma=warp.sigma,
        )
        return _EnsembleSample(**vars(drawn))

    def kernel(self, band: str, sample: PSFSample | None) -> PSF:
        """The kernel of ``band`` for one draw.

        Parameters
        ----------
        band : str
            Name of the band.
        sample : PSFSample or None
            A draw from :meth:`sample`. None gives the mean of the members, neither rotated nor warped.

        Returns
        -------
        PSF
        """
        self.instrument.index(band)
        pset = self._sets[band]
        if sample is None:
            return pset.mean()
        displacement = None
        if (isinstance(sample, _EnsembleSample) and sample.warp_seed is not None
                and sample.warp_alpha > 0.0):
            height, width = pset.shape
            displacement = sample.displacements.get((height, width))
            if displacement is None:
                displacement = PSF.elastic_displacement(
                    (height, width), sample.warp_alpha, sample.warp_sigma, seed=sample.warp_seed)
                sample.displacements[height, width] = displacement
        return pset.apply_sample(sample, warp_displacement=displacement)

    def fingerprint(self) -> str:
        """A short hash of every kernel and of the settings of the draw."""
        if self._hash is None:
            settings = (type(self).__name__, self.unrotated_prob, self.warp,
                        [self._sets[name].n for name in self.band_names], self._reference.n_stars)
            signed = [name for name in self.band_names if self._sets[name].signed]
            self._hash = _fingerprint(
                repr(settings) + (f" signed {signed}" if signed else ""), self.instrument,
                (psf for name in self.band_names for psf in self._sets[name].psfs),
            )
        return self._hash


class CallablePSF(PSFModel):
    """A PSF made by a function, for example an optical model with random focus.

    Parameters
    ----------
    function : callable
        ``function(rng)`` returns a dict with one :class:`~euclid_polish.psf.PSF` for every band of
        ``instrument``. It is called once per scene and should take all its randomness from ``rng``. The
        kernels are resampled to the HR grid, given odd sides and scaled to unit sum where needed.
    instrument : Instrument, optional
        The bands and the HR grid.
    """

    def __init__(
        self,
        function: Callable[[np.random.Generator], Mapping[str, PSF]],
        instrument: Instrument = EUCLID,
    ) -> None:
        if not callable(function):
            raise TypeError(f"function must be callable, got {type(function).__name__}")
        self.function = function
        self.instrument = instrument

    def sample(self, rng: np.random.Generator) -> dict[str, PSF]:
        """Call the function and put its kernels on the HR grid."""
        kernels = self.function(rng)
        if not isinstance(kernels, Mapping):
            raise TypeError(
                f"a PSF function must return a dict of band name to PSF, got {type(kernels).__name__}")
        _check_bands(kernels, self.instrument)
        return {name: on_hr_grid(kernels[name], self.instrument, name) for name in self.band_names}

    def kernel(self, band: str, sample: Mapping[str, PSF]) -> PSF:
        """The kernel of ``band`` for one draw."""
        self.instrument.index(band)
        return sample[band]


def as_psf_model(source: Any, instrument: Instrument = EUCLID) -> PSFModel:
    """Make a :class:`PSFModel` from a PSF in any supported form.

    Parameters
    ----------
    source : PSF, PSFSet, path, dict, callable or PSFModel
        * A dict gives a :class:`~euclid_polish.psf.PSF`, a :class:`~euclid_polish.psf.PSFSet` or the
          path of a FITS file for every band.
        * A single PSF, set or path is used for every band. This is right for one band, and for several
          only if they really share a PSF.
        * A callable is wrapped in :class:`CallablePSF`.
        * A model is returned as it is.

        Files are read as they are. The taper that the Euclid loaders apply to the edges of measured
        kernels (:meth:`PSF.background_cleaned`) is not applied.
    instrument : Instrument, optional
        The bands and the HR grid.

    Returns
    -------
    PSFModel

    Raises
    ------
    ValueError
        If a dict does not name exactly the bands of ``instrument``, or a model was made for other bands
        or another HR grid.
    TypeError
        If ``source`` has none of these forms.
    """
    if isinstance(source, PSFModel):
        made_for = source.instrument
        if (made_for.band_names != instrument.band_names
                or not math.isclose(made_for.hr_scale_arcsec, instrument.hr_scale_arcsec, rel_tol=1e-6)):
            raise ValueError(f"the PSF model was made for {made_for}, not for {instrument}")
        return source
    if isinstance(source, Mapping):
        _check_bands(source, instrument)
        sets = {name: _as_set(value, f"the PSF of band {name!r}") for name, value in source.items()}
        return EnsemblePSF(sets, instrument=instrument)
    if callable(source):
        return CallablePSF(cast(Callable[[np.random.Generator], Mapping[str, PSF]], source), instrument)
    shared = _as_set(source, "the PSF", "a dict of these per band, a callable or a PSFModel")
    return EnsemblePSF(dict.fromkeys(instrument.band_names, shared), instrument=instrument)


def _as_set(value: Any, what: str, *more: str) -> PSFSet:
    if isinstance(value, PSFSet):
        return value
    if isinstance(value, PSF):
        unit = value.with_unit_sum(what)
        return PSFSet(psfs=[unit], pixel_scale=float(unit.pixel_scale), oversampling=unit.oversampling)
    if isinstance(value, (str, os.PathLike)):
        return PSFSet.from_fits(value)
    forms = ", ".join(("a PSF", "a PSFSet", "the path of a FITS file", *more))
    raise TypeError(f"{what} must be one of: {forms}; got {type(value).__name__}")


def _check_bands(names: Iterable[str], instrument: Instrument) -> None:
    given, expected = list(names), instrument.band_names
    missing = [name for name in expected if name not in given]
    unknown = [name for name in given if name not in expected]
    if missing or unknown:
        raise ValueError(
            f"PSFs must be given for exactly the bands of {instrument.name} {list(expected)}; "
            f"missing: {missing}, unknown: {unknown}. "
            "For a Gaussian, ask for one with PSF.gaussian(fwhm_arcsec)")


def on_hr_grid(psf: PSF, instrument: Instrument, band: str) -> PSF:
    """``psf`` on the HR grid of ``instrument``, with odd sides and unit sum.

    Returns the same object when it already complies.

    Raises
    ------
    TypeError
        If ``psf`` is not a PSF.
    ValueError
        If it is not 2-D, or its sum is not finite and positive.
    """
    if not isinstance(psf, PSF):
        raise TypeError(f"the PSF of band {band!r} must be a PSF, got {type(psf).__name__}")
    if np.ndim(psf.data) != 2:
        raise ValueError(f"the PSF of band {band!r} must be 2-D, got shape {np.shape(psf.data)}")
    placed = psf.resampled_to(instrument.hr_scale_arcsec).odd_sided()
    total = float(np.sum(placed.data, dtype=np.float64))
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError(f"the PSF of band {band!r} must have a finite, positive sum, got {total:g}")
    return placed if abs(total - 1.0) <= _UNIT_SUM_TOL else placed.with_unit_sum()


def _set_on_grid(pset: PSFSet, instrument: Instrument, band: str) -> PSFSet:
    if not isinstance(pset, PSFSet):
        raise TypeError(f"the PSFs of band {band!r} must be a PSFSet, got {type(pset).__name__}; "
                        "as_psf_model() also accepts single PSFs and files")
    placed = [on_hr_grid(psf, instrument, band) for psf in pset.psfs]
    if all(new is old for new, old in zip(placed, pset.psfs, strict=True)):
        return pset
    return replace(pset, psfs=placed, pixel_scale=placed[0].pixel_scale)


def _fingerprint(label: str, instrument: Instrument, kernels: Iterable[PSF]) -> str:
    digest = hashlib.sha256(f"{label}|{instrument.band_names}|{instrument.hr_scale_arcsec:g}".encode())
    for psf in kernels:
        digest.update(f"|{psf.shape}".encode())
        digest.update(np.ascontiguousarray(psf.data, dtype="<f4"))
    return digest.hexdigest()[:_FINGERPRINT_CHARS]
