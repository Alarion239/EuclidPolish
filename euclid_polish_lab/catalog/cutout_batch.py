"""Download one band for a whole catalog, and keep its per-object status flags up to date."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterable
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from typing import Any

from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.settings import ContextThreadPool
from euclid_polish_lab.catalog.catalog_object import CatalogObject
from euclid_polish_lab.catalog.downloader import (
    ArchiveError,
    DownloadConfig,
    download_one_cutout,
    positions_match,
    resolve_mosaics,
    scan_cutouts,
)
from euclid_polish_lab.catalog.validator import FitsValidator
from euclid_polish_lab.image.saturation_hole import core_is_saturated
from euclid_polish_lab.io.archive_values import number_of

#: Called with the number of finished cutouts, their total and a label.
Progress = Callable[[int, int, str], None]


def _has_position(star: CatalogObject) -> bool:
    """Whether the archive can be asked for ``star``. Rows made from orphan files can lack coordinates."""
    return star.id is not None and number_of(star.ra) is not None and number_of(star.dec) is not None


def _remove(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


@dataclass
class CutoutBatch:
    """The cutouts of ``objects`` in one band and size, under ``output_dir``.

    The flags of the objects change in place. The catalog file is written after each step that changes them,
    so an interrupted download keeps what it learned.
    """

    objects: list[CatalogObject]
    output_dir: str
    config: DownloadConfig
    validator: FitsValidator = field(default_factory=FitsValidator)

    @property
    def band(self) -> str:
        return self.config.band

    @property
    def size(self) -> int:
        return self.config.cutout_size

    @property
    def cutout_dir(self) -> str:
        return Config.cutout_dir_for_band(
            self.band, root=os.path.join(self.output_dir, Config.CUTOUTS_SUBDIR)
        )

    def download(
        self,
        *,
        relogin: Callable[[], bool],
        ids: Iterable[int] | None = None,
        retry_failed: bool = False,
        show_progress: bool = True,
        progress_cb: Progress | None = None,
    ) -> dict[str, Any]:
        """Download what is missing. ``EuclidCatalog.download_cutouts`` describes arguments and result."""
        os.makedirs(self.cutout_dir, exist_ok=True)
        cleared = self._clear_failed_flags() if retry_failed else []
        on_disk = self._adopt_files_on_disk()
        needed = self._needed(on_disk, ids)
        self._write_catalog()
        if not needed:
            return self._nothing_to_do()

        resolvable = [star for star in needed if _has_position(star)]
        without_position = [star for star in needed if not _has_position(star)]
        if without_position:
            print(
                f"  ⚠️  {len(without_position)} stars have a missing id or non-finite RA/Dec — "
                f"skipping and marking failed for {self.band} size {self.size}"
            )
        print(f"  Resolving mosaic tiles for {len(resolvable)} stars...")
        try:
            mosaics = resolve_mosaics(resolvable, self.config, relogin=relogin)
        except ArchiveError as exc:
            return self._archive_is_silent(exc, cleared)
        uncovered = {star.id for star in resolvable if star.id is not None and star.id not in mosaics}
        if uncovered:
            print(f"  ⚠️  {len(uncovered)} stars not covered by any {self.band} tile — marking failed")

        covered = [star for star in needed if star.id in mosaics]
        rejected = self._fetch_all(covered, mosaics, show_progress, progress_cb)
        downloaded = [star.id for star in covered if star.id not in rejected]
        self._flag(downloaded, rejected, failed=uncovered, without_position=without_position)
        self._write_catalog()
        counts = self._flag_counts()
        return {
            "downloaded": len(downloaded),
            **counts,
            "rejected_ids": rejected,
            "unmatched_ids": sorted(uncovered),
            "invalid_coordinate_ids": sorted(star.id for star in without_position if star.id is not None),
            "cutout_size": self.size,
            "band": self.band,
        }

    # -- what is there, and what is missing ------------------------------------------------------------------

    def _clear_failed_flags(self) -> list[CatalogObject]:
        """Put the objects that failed earlier back among those to download."""
        failed = [star for star in self.objects if star.is_download_failed(self.size, band=self.band)]
        for star in failed:
            star.clear_download_failed(self.size, band=self.band)
        if failed:
            print(
                f"  retry-failed: cleared {len(failed)} download_failed flags "
                f"for {self.band} (size {self.size})"
            )
        return failed

    def _adopt_files_on_disk(self) -> set[int]:
        """Flag the files that exist, of every size, and delete the broken ones.

        Returns the ids with a valid cutout of the requested size.
        """
        files_by_id, corrupted = scan_cutouts(self.cutout_dir, self.validator)
        stars = {star.id: star for star in self.objects}
        for star_id, size, path in corrupted:
            star = stars.get(star_id)
            if star is not None and size is not None:
                star.set_corrupted(size, band=self.band)
            _remove(path)
        if corrupted:
            self._write_catalog()

        complete: set[int] = set()
        for star_id, files in files_by_id.items():
            star = stars.get(star_id)
            if star is None:
                continue
            for ra, dec, size, _ in files:
                if not positions_match(ra, dec, star.ra, star.dec, self.config.position_tolerance):
                    continue
                if not star.is_valid(size, band=self.band):
                    star.set_valid(size, band=self.band)
                if abs(size - self.size) <= self.config.size_tolerance:
                    complete.add(star_id)
        return complete

    def _needed(self, on_disk: set[int], ids: Iterable[int] | None) -> list[CatalogObject]:
        """Objects without a cutout, except those flagged corrupted or failed."""
        wanted = None if ids is None else set(ids)
        return [
            star
            for star in self.objects
            if not star.is_corrupted(self.size, band=self.band)
            and not star.is_download_failed(self.size, band=self.band)
            and (wanted is None or star.id in wanted)
            and (star.id not in on_disk or not star.is_valid(self.size, band=self.band))
        ]

    # -- the download ----------------------------------------------------------------------------------------

    def _fetch_all(
        self,
        stars: list[CatalogObject],
        mosaics: dict[int, dict[str, Any]],
        show_progress: bool,
        progress_cb: Progress | None,
    ) -> list[int]:
        """Download in parallel; returns the ids whose cutout was rejected, in the order they finished."""
        rejected: list[int] = []
        if not stars:
            return rejected
        with ContextThreadPool(max_workers=self.config.max_workers) as pool:
            futures = {
                pool.submit(self._fetch, star, star_id, mosaics[star_id]): star_id
                for star in stars
                if (star_id := star.id) is not None
            }
            progress = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Downloading (size {self.size}, {self.config.max_workers}x)",
                disable=not show_progress,
            )
            for done, future in enumerate(progress, start=1):
                star_id = futures[future]
                if not future.result():
                    rejected.append(star_id)
                if progress_cb is not None:
                    progress_cb(done, len(futures), f"star_{star_id:04d}")
        return rejected

    def _fetch(self, star: CatalogObject, star_id: int, mosaic: dict[str, Any]) -> bool:
        """Download and check one cutout, twice at most. A rejected file is deleted."""
        path = os.path.join(self.cutout_dir, f"star_{star_id:04d}_{self.size}.fits")
        radius_arcmin = (self.size / 2.0) * (self.config.pixel_scale_arcsec / 60.0)
        for _ in range(2):
            if not download_one_cutout(star.ra, star.dec, self.config, radius_arcmin, path, mosaic):
                continue
            centered, _ = self.validator.validate_cutout(
                path, star.ra, star.dec, self.config.position_tolerance
            )
            if centered:
                if self._has_usable_core(path):
                    return True
                # The same pixels would come back, so a second download cannot help.
                _remove(path)
                return False
            _remove(path)
        return False

    def _has_usable_core(self, path: str) -> bool:
        """MER sets the peak of bright stars to zero; the PSF extractor applies the same check."""
        data = self.validator.get_data(path)
        return data is not None and not core_is_saturated(data, self.config.saturation_core_size)

    # -- flags and summary -----------------------------------------------------------------------------------

    def _flag(
        self,
        downloaded: list[int | None],
        rejected: list[int],
        *,
        failed: set[int],
        without_position: list[CatalogObject],
    ) -> None:
        for star in without_position:
            star.set_download_failed(self.size, band=self.band)
        for star in self.objects:
            if star.id in downloaded:
                star.set_valid(self.size, band=self.band)
            if star.id in rejected:
                star.set_corrupted(self.size, band=self.band)
            if star.id in failed:
                star.set_download_failed(self.size, band=self.band)

    def _flag_counts(self) -> dict[str, int]:
        return {
            "valid": sum(star.is_valid(self.size, band=self.band) for star in self.objects),
            "corrupted": sum(star.is_corrupted(self.size, band=self.band) for star in self.objects),
            "failed": sum(star.is_download_failed(self.size, band=self.band) for star in self.objects),
        }

    def _nothing_to_do(self) -> dict[str, Any]:
        counts = self._flag_counts()
        if counts["failed"]:
            print(
                f"  {self.band}: nothing pending, but {counts['failed']} stars are flagged download_failed "
                "— rerun with --retry-failed."
            )
        return {"downloaded": 0, **counts, "cutout_size": self.size, "band": self.band}

    def _archive_is_silent(self, error: ArchiveError, cleared: list[CatalogObject]) -> dict[str, Any]:
        """An unanswered query says nothing about coverage, so every flag goes back to what it was."""
        print(f"  ✗ {self.band}: {error} — no star was flagged, run again later")
        for star in cleared:
            star.set_download_failed(self.size, band=self.band)
        self._write_catalog()
        return {
            "downloaded": 0,
            **self._flag_counts(),
            "cutout_size": self.size,
            "band": self.band,
            "error": str(error),
        }

    def _write_catalog(self) -> None:
        CatalogObject.write(self.objects, os.path.join(self.output_dir, Config.CATALOG_FILE))
