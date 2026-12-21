"""Native donor images: read ahead, cached, with the numbers that follow from their pixels alone."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from euclid_polish.tng._checks import four_floats
from euclid_polish.tng._image import (
    ViewRead,
    centered_rotation_crop_slices,
    radius_int_grid,
    start_view_read,
)
from euclid_polish.tng._lru import LRUByteCache
from euclid_polish.tng.image import TNGSurfaceBrightnessImage
from euclid_polish.tng.settings import TNGSettings
from euclid_polish.tng.types import NativePhotometry, TNGView

#: The side of a rotation crop over that of the square that encloses the light.
ROTATION_CROP_PADDING = 1.05
#: Threads reading donor FITS files: one view's eight, plus a prefetched one's.
_READ_THREADS = 16


@dataclass(frozen=True)
class NativeSource:
    """The pixels of one donor view, and the key of everything cached about it."""

    key: tuple
    image: TNGSurfaceBrightnessImage


def _source_key(view: TNGView) -> tuple:
    return (
        str(view.galaxy_dir.resolve()),
        view.subhalo_id,
        view.orientation,
        view.radius_manifest_fingerprint,
        view.file_identity(),
    )


class NativeSources:
    """Loads donor views on a thread pool of the process that renders.

    Parameters
    ----------
    max_bytes : int
        Bound of the cache of native images.
    tng : TNGSettings
        Whether the views are star-masked, and whether their dust-free twins must be there.
    """

    def __init__(self, max_bytes: int, tng: TNGSettings) -> None:
        self.tng = tng
        self.images: LRUByteCache[TNGSurfaceBrightnessImage] = LRUByteCache(max_bytes)
        self.photometries: dict[tuple, NativePhotometry] = {}
        # Small, so they stay after the (large) image itself is evicted.
        self._rotation_crops: dict[tuple, tuple[slice, slice]] = {}
        # Made on first use: a forked worker cannot use the threads of its parent.
        self._reader: ThreadPoolExecutor | None = None
        self._reader_pid = 0
        self._prefetched: dict[tuple, ViewRead] = {}
        self.prefetch_hits = 0
        self.prefetch_misses = 0

    def prefetch(self, view: TNGView) -> None:
        """Start reading the files of ``view``, which a later :meth:`load` takes.

        A view has the same pixels with and without it, so a wrong guess costs one wasted read.
        """
        if any(key[1:3] == (view.subhalo_id, view.orientation) for key in self.images):
            return                      # (almost surely) still loaded
        paths = view.fits_paths()
        if paths in self._prefetched:
            return
        pool = self._read_pool()
        self._prefetched[paths] = start_view_read(paths, pool, star_mask=self.tng.star_mask)
        # Two reads can be useful: the current galaxy's, asked for one galaxy earlier, and the next one's.
        # Older guesses were wrong.
        while len(self._prefetched) > 2:
            del self._prefetched[next(iter(self._prefetched))]

    def load(self, view: TNGView) -> NativeSource:
        key = _source_key(view)
        cached = self.images.get(key)
        if cached is not None:
            return NativeSource(key, cached)
        paths = view.fits_paths()
        read = self._prefetched.pop(paths, None)
        if read is None:
            self.prefetch_misses += 1
            read = start_view_read(paths, self._read_pool(), star_mask=self.tng.star_mask)
        else:
            self.prefetch_hits += 1
        image = view.load_surface_brightness(read, tng=self.tng)
        self._remember(key, image)
        return NativeSource(key, image)

    def photometry(self, view: TNGView) -> NativePhotometry:
        """VIS radial profile and four-band sums."""
        cached = self.photometries.get(_source_key(view))
        if cached is not None:
            return cached
        source = self.load(view)
        vis = np.asarray(source.image.plane("VIS"), dtype=np.float64)
        radii = radius_int_grid(vis.shape)
        flux = np.bincount(radii.ravel(), weights=vis.ravel())
        count = np.bincount(radii.ravel()).astype(np.float64)
        photometry = NativePhotometry(
            vis_mean_profile_mjy_sr=flux / np.maximum(count, 1.0),
            band_sums_mjy_sr=four_floats(
                float(np.sum(source.image.plane(band), dtype=np.float64)) for band in source.image.bands
            ),
        )
        self.photometries[source.key] = photometry
        return photometry

    def rotation_crop(self, source: NativeSource) -> tuple[slice, slice]:
        """The centered square with 99.9% of the VIS light, which the observed-radius render rotates."""
        crop = self._rotation_crops.get(source.key)
        if crop is None:
            crop = centered_rotation_crop_slices(
                source.image, 1, band="VIS", enclosed_fraction=0.999, padding=ROTATION_CROP_PADDING
            )
            self._rotation_crops[source.key] = crop
        return crop

    def _remember(self, key: tuple, image: TNGSurfaceBrightnessImage) -> None:
        nbytes = image.data.nbytes
        if nbytes > self.images.max_bytes:
            return
        # The same view with changed files replaces the old one.
        outdated = [old for old in self.images if old[:3] == key[:3]]
        for old in outdated:
            self.images.discard(old)
        for old in outdated + self.images.put(key, image, nbytes):
            self.photometries.pop(old, None)

    def _read_pool(self) -> ThreadPoolExecutor:
        if self._reader is None or self._reader_pid != os.getpid():
            self._reader = ThreadPoolExecutor(max_workers=_READ_THREADS, thread_name_prefix="tng-read")
            self._reader_pid = os.getpid()
            self._prefetched = {}
        return self._reader
