"""
OOP PSF Extractor module for Euclid data.

This module provides an object-oriented interface for extracting effective PSF
from Euclid FITS cutouts using photutils.
"""

from __future__ import annotations

import dataclasses
import glob
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import partial
from multiprocessing import get_context
from typing import Any, Protocol, cast

import numpy as np
from astropy.io import fits
from photutils.psf import EPSFBuilder, EPSFStar, EPSFStars
from tqdm import tqdm

from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF
from euclid_polish_lab.image.saturation_hole import CORE_SIDE_PX, core_is_saturated
from euclid_polish_lab.psf.fast_epsf import FastEPSFBuilder
from euclid_polish_lab.psf.local_background import LocalBackground, NoLocalBackground

#: The smoothing kernels of photutils' ``EPSFBuilder``; None switches the smoothing off.
SMOOTHING_KERNELS = (None, "quartic", "quadratic")
#: Cutouts that a worker of the check takes at once.
_CUTOUTS_PER_TASK = 32


class Rejection(Enum):
    """Why a cutout gives no star; the value is the reason that is printed."""

    SATURATED = "clipped, saturated core"
    TOO_SMALL = "cutout smaller than the stamp"
    NO_FLUX = "flux sum not positive"
    NO_BACKGROUND = "sky annulus too crowded or outside the cutout"
    UNREADABLE = "FITS load error"


class StarRejected(Exception):
    """A cutout without a usable star."""

    def __init__(self, reason: Rejection) -> None:
        super().__init__(reason.value)
        self.reason = reason


class _NormalizedStar(EPSFStar):
    """A star whose light is already divided by its flux.

    Photutils estimates the flux as the sum of the stamp, with the masked pixels interpolated over a
    triangulation of all others. That takes seconds per star, and the flux is known.
    """

    def estimate_flux(self) -> float:
        return 1.0


class _EPSFImageModel(Protocol):
    """Photutils ePSF attributes consumed by this module."""

    data: np.ndarray
    oversampling: Any


def odd_output_size(output_size: int | None) -> int | None:
    """The ePSF side actually built for a requested ``output_size``: an even
    value is bumped down to the nearest odd one (``1024 → 1023``) so the
    kernel keeps a central pixel; odd values and ``None`` pass through."""
    if output_size is None:
        return None
    return output_size if output_size % 2 == 1 else output_size - 1


@dataclass
class PSFExtractionConfig:
    """Configuration for PSF extraction.

    ``psf_size``      controls the *input* cutout extracted from each star
                      stamp (native pixels, must be odd).
    ``output_size``   controls the *output* PSF shape (in oversampled
                      pixels). ``None`` → photutils' default for the
                      ``oversampling`` setting (typically
                      ``psf_size × oversampling + 1``). When set, the
                      output PSF is ``output_size × output_size``, with an
                      even value bumped down to the nearest odd
                      (``1024 → 1023``; see :func:`odd_output_size`).
    ``smoothing_kernel``  smooths the ePSF after every iteration: ``"quadratic"``,
                      ``"quartic"`` or None. Without it the NISP kernels gain
                      a checkerboard of a fifth of their peak in 10
                      iterations and come out 6 to 9% too narrow;
                      ``"quadratic"`` makes VIS 15% too wide.
    ``local_background``  subtracts the sky around each star and masks its
                      neighbors. None divides each stamp by its sum, which
                      leaves a flat pedestal of 4 to 7% of the light beyond
                      10 arcsec.
    ``fwhm``, ``threshold``  have no effect on the PSF: the stars come from the
                      catalog, and nothing is detected here.

    ``smoothing_kernel`` and ``local_background`` change the kernel and are off
    by default; the sets of values that belong together are in
    :mod:`euclid_polish_lab.sky.observation.psf_extraction`.
    """
    psf_size: int = 255                 # pixels
    fwhm: float = 3.0                   # without effect on the PSF
    threshold: float = 50.0             # without effect on the PSF
    max_iters: int = 10
    accuracy: float = 0.001
    progress_bar: bool = True
    oversampling: int = EUCLID.rebin
    output_size: int | None = None
    # True: FastEPSFBuilder (gridded-spline residual resampling), 2-3x faster than photutils' EPSFBuilder
    # with the same numbers. False: photutils.
    fast_builder: bool = True
    # A star is rejected when the central square of this side says that it is
    # saturated (image/saturation_hole.py). 0 disables.
    saturation_core_size: int = CORE_SIDE_PX
    smoothing_kernel: str | None = None
    local_background: LocalBackground | None = None

    def validate(self) -> tuple[bool, str | None]:
        """Validate configuration."""
        if self.psf_size <= 0 or self.psf_size % 2 == 0:
            return False, "PSF size must be a positive odd integer"
        if self.fwhm <= 0:
            return False, "FWHM must be positive"
        if self.threshold <= 0:
            return False, "Threshold must be positive"
        if self.max_iters <= 0:
            return False, "Max iterations must be positive"
        if self.accuracy <= 0:
            return False, "Accuracy must be positive"
        if self.output_size is not None and self.output_size <= 0:
            return False, "output_size must be positive when set"
        if self.smoothing_kernel not in SMOOTHING_KERNELS:
            return False, f"smoothing_kernel must be one of {SMOOTHING_KERNELS}, " \
                          f"got {self.smoothing_kernel!r}"
        return True, None

    @property
    def effective_output_size(self) -> int | None:
        """Force-odd the output_size (1024 → 1023). ``None`` if unset."""
        return odd_output_size(self.output_size)


class PSFExtractor:
    """
    Extract effective PSF from Euclid FITS cutouts.

    This class encapsulates the PSF extraction workflow, including:
    - Loading and validating FITS cutouts
    - Extracting PSF stars from cutouts
    - Building effective PSF using photutils
    - Saving results
    """

    def __init__(self, config: PSFExtractionConfig | None = None):
        """
        Initialize the PSF extractor.

        Parameters:
        -----------
        config : PSFExtractionConfig, optional
            Configuration for PSF extraction. Uses defaults if not provided.
        """
        self.config = config or PSFExtractionConfig()
        valid, msg = self.config.validate()
        if not valid:
            raise ValueError(f"Invalid PSFExtractionConfig: {msg}")
        self.epsf: _EPSFImageModel | None = None
        self.fitted_stars: EPSFStars | None = None
        #: How many cutouts of the last extraction were rejected, by reason.
        self.rejected: Counter[Rejection] = Counter()

    def _epsf_builder_cls(self) -> type[EPSFBuilder]:
        """The ePSF builder class selected by ``config.fast_builder``."""
        return FastEPSFBuilder if self.config.fast_builder else EPSFBuilder

    def get_cutout_files(
        self,
        cutout_dir: str,
        cutout_size: int | None = None,
    ) -> list[tuple[int, str]]:
        """
        Get FITS cutout files from directory, sorted by index.

        Parameters:
        -----------
        cutout_dir : str
            Directory containing cutout files.
        cutout_size : int, optional
            If given, only return files whose filename encodes this cutout
            size (``star_XXXX_<size>.fits``). PSF extraction must run on a
            single cutout size since the assumed image dimensions feed into
            the centered-crop math in :meth:`extract_psf_star_from_cutout`.

        Returns:
        --------
        list of tuple
            List of (index, filepath) tuples sorted by index.
        """
        # ``[0-9]*`` (not a fixed 4 brackets) so 5+ digit IDs (stars ≥ 10000,
        # rendered by ``{id:04d}``) are not silently skipped.
        pattern = (f"star_[0-9]*_{cutout_size}.fits"
                   if cutout_size is not None else "*.fits")
        fits_files = glob.glob(os.path.join(cutout_dir, pattern))

        file_info = []
        for filepath in fits_files:
            filename = os.path.basename(filepath)
            try:
                # Filename: "star_XXXX_SIZE.fits"
                parts = filename.split('_')
                if len(parts) >= 2 and parts[0] == 'star':
                    index = int(parts[1])
                    file_info.append((index, filepath))
            except (ValueError, IndexError):
                continue

        file_info.sort(key=lambda x: x[0])
        return file_info

    def select_files(
        self,
        all_files: list[tuple[int, str]],
        indices: list[int] | None = None,
        num_stars: int | None = None
    ) -> list[tuple[int, str]]:
        """
        Select files for PSF extraction.

        Parameters:
        -----------
        all_files : list of tuple
            All available (index, filepath) tuples.
        indices : list of int, optional
            Specific star indices to use.
        num_stars : int, optional
            Maximum number of stars to use.

        Returns:
        --------
        list of tuple
            Selected (index, filepath) tuples.
        """
        if indices is not None:
            selected = []
            for idx in indices:
                for file_idx, filepath in all_files:
                    if file_idx == idx:
                        selected.append((file_idx, filepath))
                        break
            return selected
        elif num_stars is not None:
            return all_files[:num_stars]
        else:
            return all_files

    def load_cutout(self, filepath: str) -> np.ndarray:
        """The first image of a FITS file; a ValueError when it has none."""
        with fits.open(filepath) as hdul:
            for raw_hdu in hdul:
                hdu = cast(fits.PrimaryHDU | fits.ImageHDU, raw_hdu)
                if hdu.data is not None:
                    return np.asarray(hdu.data)
        raise ValueError("the file has no image")

    def extract_psf_star_from_cutout(self, image_data: np.ndarray) -> EPSFStar:
        """The star in the middle of a cutout, on a stamp of ``psf_size`` pixels.

        The stamp has unit sum or, with a local background, the sky subtracted and the star's flux set to 1.

        Raises
        ------
        StarRejected
            If the star is saturated, the cutout is smaller than the stamp, the stamp has no flux, or the sky
            around the star cannot be measured.
        """
        psf_size = self.config.psf_size
        ny, nx = image_data.shape
        if core_is_saturated(image_data, self.config.saturation_core_size):
            raise StarRejected(Rejection.SATURATED)
        half_size = psf_size // 2
        y_min, x_min = ny // 2 - half_size, nx // 2 - half_size
        if y_min < 0 or y_min + psf_size > ny or x_min < 0 or x_min + psf_size > nx:
            raise StarRejected(Rejection.TOO_SMALL)
        stamp = np.s_[y_min:y_min + psf_size, x_min:x_min + psf_size]
        cutout = image_data[stamp]
        if self.config.local_background is not None:
            try:
                star = self.config.local_background.measure(image_data)
            except NoLocalBackground as exc:
                raise StarRejected(Rejection.NO_BACKGROUND) from exc
            if not star.flux > 0:
                raise StarRejected(Rejection.NO_FLUX)
            return _NormalizedStar(
                data=(cutout - star.sky) / star.flux, weights=star.free[stamp].astype(float),
                cutout_center=(half_size, half_size))
        cutout_sum = np.sum(cutout)
        if not cutout_sum > 0:
            raise StarRejected(Rejection.NO_FLUX)
        return EPSFStar(data=cutout / cutout_sum, cutout_center=(half_size, half_size))

    def _read_star(self, filepath: str) -> tuple[EPSFStar | Rejection, str]:
        """The star of a cutout, or why there is none; with what to say about a file that cannot be read."""
        try:
            return self.extract_psf_star_from_cutout(self.load_cutout(filepath)), ""
        except StarRejected as rejected:
            return rejected.reason, ""
        except Exception as exc:
            return (Rejection.UNREADABLE,
                    f"  Warning: Could not load {filepath}: {type(exc).__name__}: {exc}")

    def _counted[Found](
        self, cutout_files: list[tuple[int, str]], outcomes: Iterable[tuple[Found | Rejection, str]],
    ) -> Iterator[tuple[int, str, Found]]:
        """Index, path and outcome of every usable cutout, in order; counts and prints the others."""
        self.rejected = Counter()
        progress = tqdm(zip(cutout_files, outcomes, strict=True), total=len(cutout_files),
                        desc="Processing cutouts", disable=not self.config.progress_bar)
        for (index, filepath), (found, warning) in progress:
            if isinstance(found, Rejection):
                self.rejected[found] += 1
                if warning:
                    print(warning)
                continue
            yield index, filepath, found
        for reason in Rejection:
            if self.rejected[reason]:
                print(f"  rejected {self.rejected[reason]} stars ({reason.value})")

    def _accepted(self, cutout_files: list[tuple[int, str]]) -> Iterator[tuple[int, str, EPSFStar]]:
        """Index, path and star of every usable cutout, read one at a time."""
        return self._counted(cutout_files, (self._read_star(filepath) for _, filepath in cutout_files))

    def extract_accepted_stars(
        self,
        cutout_files: list[tuple[int, str]]
    ) -> list[tuple[int, EPSFStar]]:
        """Extract accepted PSF stars, **keeping each star's index**."""
        return [(index, star) for index, _, star in self._accepted(cutout_files)]

    def extract_accepted_files(
        self,
        cutout_files: list[tuple[int, str]],
        max_procs: int = 1,
    ) -> list[tuple[int, str]]:
        """Index and path of every usable cutout.

        The pixels of a cutout are released before the next one is kept, so that all bands can be checked
        before the stars are assigned to PSFs. With ``max_procs`` above 1 that many processes check the
        cutouts; only the outcome comes back from them, and the result and what is printed are the same.
        """
        if max_procs <= 1:
            return [(index, filepath) for index, filepath, _ in self._accepted(cutout_files)]
        with ProcessPoolExecutor(max_workers=max_procs, mp_context=get_context("spawn")) as pool:
            outcomes = pool.map(partial(_check_cutout, self.config), [path for _, path in cutout_files],
                                chunksize=_CUTOUTS_PER_TASK)
            return [(index, filepath) for index, filepath, _ in self._counted(cutout_files, outcomes)]

    def extract_psf_stars_from_files(
        self,
        cutout_files: list[tuple[int, str]]
    ) -> list[EPSFStar]:
        """Accepted PSF stars without their indices (thin wrapper around
        :meth:`extract_accepted_stars` for callers that don't cluster)."""
        return [star for _, star in self.extract_accepted_stars(cutout_files)]

    def build_epsf(
        self,
        cutout_files: list[tuple[int, str]]
    ) -> tuple[_EPSFImageModel, EPSFStars]:
        """
        Build effective PSF from cutout files.

        Parameters:
        -----------
        cutout_files : list of tuple
            List of (index, filepath) tuples.

        Returns:
        --------
        tuple
            (ImagePSF, EPSFStars) - The built ePSF and fitted stars.
        """
        # Extract PSF stars from cutouts
        all_epsf_stars = self.extract_psf_stars_from_files(cutout_files)
        self.epsf, self.fitted_stars = self.build_epsf_from_stars(all_epsf_stars)
        return self.epsf, self.fitted_stars

    def build_epsf_from_stars(
        self,
        epsf_stars: list[EPSFStar],
    ) -> tuple[_EPSFImageModel, EPSFStars]:
        """Run EPSFBuilder on already-extracted ``EPSFStar`` objects.

        Split out of :meth:`build_epsf` so the per-cluster extraction
        path (cluster the accepted stars, then build one ePSF per group)
        can reuse the builder step without re-loading FITS. Sets
        ``self.epsf`` / ``self.fitted_stars`` to the most recent build.
        """
        if len(epsf_stars) == 0:
            raise ValueError("No valid PSF stars extracted from cutouts")

        print(f"Extracted {len(epsf_stars)} PSF stars from cutouts")

        # Build ePSF
        epsf_star_container = EPSFStars(list(epsf_stars))

        print("Building effective PSF...")
        builder_kwargs = {
            "oversampling": self.config.oversampling,
            "maxiters": self.config.max_iters,
            "progress_bar": self.config.progress_bar,
            "center_accuracy": self.config.accuracy,
            "smoothing_kernel": self.config.smoothing_kernel,
        }
        out_side = self.config.effective_output_size
        if out_side is not None:
            # Photutils accepts ``shape=(H, W)`` in *oversampled* pixels.
            builder_kwargs["shape"] = (out_side, out_side)
            print(f"  requesting output PSF shape {out_side}×{out_side}")
        epsf_builder = self._epsf_builder_cls()(**builder_kwargs)

        epsf, fitted_stars = epsf_builder(epsf_star_container)

        return cast(_EPSFImageModel, epsf), cast(EPSFStars, fitted_stars)

    @staticmethod
    def psf_from_epsf(epsf: _EPSFImageModel, pixel_scale: float) -> PSF:
        """Wrap an ``ImagePSF`` in a typed :class:`PSF` (FWHM measured).

        Parametrized on ``epsf`` so the per-cluster loop can wrap each
        cluster's model; :meth:`to_psf` uses ``self.epsf``.

        ``pixel_scale`` is the oversampled-grid scale (native /
        oversampling) — e.g. 0.10/2 = 0.05″/pix for VIS at the default ovs=2.
        """
        oversamp_val = (
            epsf.oversampling[0]
            if hasattr(epsf.oversampling, '__iter__')
            else epsf.oversampling
        )
        psf = PSF(
            data=epsf.data.astype(np.float32),
            pixel_scale=pixel_scale,
            oversampling=int(oversamp_val),
        )
        return dataclasses.replace(psf, fwhm_arcsec=psf.fwhm_pixels() * pixel_scale)

    def cluster_psf(self, epsf: _EPSFImageModel, pixel_scale: float) -> PSF:
        """:meth:`psf_from_epsf`, with the level of the local background and marked as signed if there is one.

        Without its pedestal a kernel scatters around zero in the far wings.
        """
        psf = self.psf_from_epsf(epsf, pixel_scale)
        background = self.config.local_background
        if background is None:
            return psf
        data = background.with_annulus_level(psf.data, pixel_scale).astype(psf.data.dtype, copy=False)
        return dataclasses.replace(psf, data=data, signed=True)

    def to_psf(self, pixel_scale: float) -> PSF:
        """Wrap the most-recently-built ePSF (``self.epsf``) in a PSF."""
        if self.epsf is None:
            raise ValueError("No PSF has been built yet. Call build_epsf() first.")
        return self.cluster_psf(self.epsf, pixel_scale)

    def get_summary(self) -> dict:
        """
        Get summary of the PSF extraction.

        Returns:
        --------
        dict
            Summary information.
        """
        if self.epsf is None:
            return {
                'status': 'No PSF built yet',
            }

        return {
            'status': 'success',
            'shape': self.epsf.data.shape,
            'oversampling': self.epsf.oversampling,
            'data_type': str(self.epsf.data.dtype),
        }


def _check_cutout(config: PSFExtractionConfig, filepath: str) -> tuple[Rejection | bool, str]:
    """Whether a cutout is usable, else why not; in a worker process, without sending the pixels back."""
    found, warning = PSFExtractor(config)._read_star(filepath)
    return (found if isinstance(found, Rejection) else True), warning
