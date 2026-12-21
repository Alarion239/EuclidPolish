"""Cutout-download primitives for the Euclid archive.

Stateless helpers that :class:`~euclid_polish_lab.catalog.cutout_batch.CutoutBatch`
composes: mosaic-tile resolution, the on-disk cutout scan,
position matching and a single ``get_cutout`` call.
``fetch_cutout_at`` is the standalone single-position fetch used by ad-hoc
inference (it bypasses any catalog).
"""

from __future__ import annotations

import contextlib
import glob
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish_lab.catalog import archives
from euclid_polish_lab.catalog.validator import FitsValidator, angular_separation_arcsec
from euclid_polish_lab.image.saturation_hole import CORE_SIDE_PX

#: Matches ``star_<id>_<size>.fits``; ``:04d`` is a *minimum* width so IDs ≥ 10000
#: render with 5+ digits — ``\d+`` matches any digit count.
CUTOUT_FILE_NAME = re.compile(r"star_(\d+)_(\d+)\.fits$")

#: Serialises the TAP mosaic-tile query across threads. ``astroquery``'s
#: ``Euclid`` is a process-wide singleton wrapping one TAP session; firing
#: several ``launch_job_async`` jobs at once (parallel band downloads each
#: resolving their tiles) shares that session's connection/job state and is not
#: thread-safe. The query is ~50 s vs a ~20 min download phase, so serialising
#: it costs nothing while removing the race.
_TAP_QUERY_LOCK = threading.Lock()


class ArchiveError(RuntimeError):
    """The Euclid archive did not answer a request (network, session or server)."""


def query_mosaic_tiles(query: str, *, retries: int = 2,
                       relogin: Callable[[], bool] | None = None):
    """Run a ``sedm.mosaic_product`` ADQL query, tolerant of a dropped session.

    ``Euclid.launch_job_async`` can return ``None`` (e.g. the TAP session expired
    after a long download) — calling ``.get_results()`` on it then raised a
    confusing ``AttributeError: 'NoneType'``. This guards that, and **retries**
    so a session that lapsed between bands self-heals. When ``relogin`` is given,
    it is invoked between attempts to refresh the session.

    The TAP call is serialized by ``_TAP_QUERY_LOCK`` so concurrent band
    downloads don't run several async jobs on the shared session at once.

    Returns ``(results_or_None, error_message)``.
    """
    last = ""
    for attempt in range(max(1, retries)):
        try:
            with _TAP_QUERY_LOCK:
                job = archives.euclid().launch_job_async(query)
                results = job.get_results() if job is not None else None
            if results is not None:
                return results, ""
            last = "launch_job_async returned None (TAP session expired?)"
        except Exception as e:                       # noqa: BLE001 — surfaced below
            last = f"{type(e).__name__}: {e}"
        if attempt + 1 < retries:
            if relogin is not None:
                with contextlib.suppress(Exception):
                    relogin()
            time.sleep(3.0)
    return None, last


@dataclass
class DownloadConfig:
    """Configuration for cutout downloading (one band at a time).

    Driven by a :class:`euclid_polish.config.BandConfig`. The ``band``
    attribute selects:

      * which catalog flag slot to write (per-band valid/corrupted/failed)
      * which on-disk subdirectory to use (``cutouts/<band_name>/``)
      * which Euclid archive instrument + filter to query
      * which pixel scale to use for the cutout-radius calculation.

    :meth:`for_band` fills all fields from the :class:`BandConfig` of a band.
    Without it the fields that depend on the band keep the values of VIS.
    """
    cutout_size: int = Config.DEFAULT_CUTOUT_SIZE
    position_tolerance: float = Config.Matching.DOWNLOAD_POSITION_TOL_ARCSEC
    size_tolerance: int = Config.Matching.DOWNLOAD_SIZE_TOL_PIXELS
    max_workers: int = 8  # parallel cutout HTTPS fetches
    band: str = "VIS"
    instrument: str = "VIS"
    filter_name: str | None = None
    pixel_scale_arcsec: float = EUCLID.lr_scale_arcsec
    # A cutout is rejected when its star is saturated by the check of the PSF
    # extractor (image/saturation_hole.py) on a square of this side. 0 disables.
    saturation_core_size: int = CORE_SIDE_PX

    @classmethod
    def for_band(
        cls,
        band_name: str,
        *,
        cutout_size_vis_pixels: int | None = None,
        cutout_size: int | None = None,
        **overrides,
    ) -> DownloadConfig:
        """Build a download config from a band name.

        Cutout size can be specified two ways:

        * ``cutout_size_vis_pixels`` (preferred): the *reference* size in
          VIS pixels at 0.10″/pix. Each band's native cutout size is
          derived so every band covers the same angular field. Example:
          ``cutout_size_vis_pixels=512`` → 51.2″ on a side → 512 px in
          every band (VIS and NISP archive mosaics are all 0.10″/pix).
        * ``cutout_size``: explicit native pixel count for this band
          (bypasses the conversion; useful for band-by-band control).

        Pulls instrument / filter / archive pixel scale from the band's
        :class:`BandConfig`; remaining knobs default unless overridden.
        """
        b = Config.get_band(band_name)

        if cutout_size is not None and cutout_size_vis_pixels is not None:
            raise ValueError(
                "Pass either cutout_size or cutout_size_vis_pixels, not both."
            )
        if cutout_size_vis_pixels is not None:
            arcsec_side = (
                int(cutout_size_vis_pixels)
                * Config.BAND_VIS.pixel_scale_lr_arcsec
            )
            cutout_size = b.cutout_size_for_arcsec(arcsec_side)

        defaults = {
            "band": b.name,
            "instrument": b.archive_instrument,
            "filter_name": b.archive_filter or None,
            "pixel_scale_arcsec": b.pixel_scale_lr_arcsec,
        }
        if cutout_size is not None:
            defaults["cutout_size"] = int(cutout_size)
        defaults.update(overrides)
        return cls(**defaults)

    def validate(self) -> tuple[bool, str | None]:
        """Validate configuration."""
        if self.cutout_size <= 0:
            return False, "Cutout size must be positive"
        if self.position_tolerance <= 0:
            return False, "Position tolerance must be positive"
        if self.max_workers <= 0:
            return False, "max_workers must be positive"
        if self.instrument not in ("VIS", "NISP"):
            return False, f"instrument must be VIS or NISP, got {self.instrument!r}"
        if self.instrument == "NISP" and not self.filter_name:
            return False, "NISP downloads require a filter_name (e.g. 'NIR_Y')"
        if self.pixel_scale_arcsec <= 0:
            return False, "pixel_scale_arcsec must be positive"
        return True, None


def positions_match(ra1: float, dec1: float, ra2: float, dec2: float,
                    tol_arcsec: float) -> bool:
    """True if two sky positions agree within ``tol_arcsec``."""
    return angular_separation_arcsec(ra1, dec1, ra2, dec2) < tol_arcsec


def scan_cutouts(
    cutout_dir: str, validator: FitsValidator | None = None,
) -> tuple[
    dict[int, list[tuple[float, float, int, str]]],
    list[tuple[int, int | None, str]],
]:
    """Scan ``cutout_dir`` for ``star_<id>_<size>.fits`` and read the sky position of each center.

    A single star can have multiple cutouts at different sizes
    (e.g. ``star_0042_256.fits`` and ``star_0042_512.fits``); all are returned.

    Returns ``(positions, corrupted)`` where
    ``positions = {id: [(ra, dec, size, path), ...]}`` and
    ``corrupted = [(id, size_or_None, path), ...]``. A file that cannot be read, or
    has no celestial WCS, counts as corrupted.
    """
    validator = validator or FitsValidator()
    positions: dict[int, list[tuple[float, float, int, str]]] = {}
    corrupted: list[tuple[int, int | None, str]] = []

    fits_files = glob.glob(os.path.join(cutout_dir, "star_[0-9]*_*.fits"))

    for filepath in fits_files:
        filename = os.path.basename(filepath)
        m = CUTOUT_FILE_NAME.search(filename)
        if m is None:
            print(f"Warning: unexpected cutout filename {filename!r}")
            continue
        star_id = int(m.group(1))
        size = int(m.group(2))
        center = validator.get_center(filepath)
        if center is None:
            corrupted.append((star_id, size, filepath))
        else:
            positions.setdefault(star_id, []).append((*center, size, filepath))

    return positions, corrupted


#: A position farther than this from all tile centers is not covered; tiles are about 0.5 degrees wide.
_MAX_TILE_SEPARATION_DEG = 0.5


def _nearest_tiles(
    ra: list[float], dec: list[float], config: DownloadConfig,
    relogin: Callable[[], bool] | None = None,
) -> list[tuple[dict[str, Any], float]]:
    """The tile of the band with the nearest center for every position, and its distance in degrees.

    One query asks for all tiles of the band. The list is empty when the archive has none. An
    :class:`ArchiveError` is raised when the query fails.
    """
    where = [f"instrument_name = '{config.instrument}'"]
    if config.filter_name:
        where.append(f"filter_name = '{config.filter_name}'")
    mosaics, error = query_mosaic_tiles(
        "SELECT file_path, file_name, tile_index, ra, dec "
        "FROM sedm.mosaic_product "
        f"WHERE {' AND '.join(where)}", relogin=relogin)
    if mosaics is None:
        raise ArchiveError(f"mosaic lookup failed: {error}")
    if len(mosaics) == 0:
        return []
    centers = SkyCoord(ra=np.asarray(mosaics["ra"]) * u.degree, dec=np.asarray(mosaics["dec"]) * u.degree,
                       frame="icrs")
    positions = SkyCoord(ra=np.asarray(ra) * u.degree, dec=np.asarray(dec) * u.degree, frame="icrs")
    nearest, separation, _ = positions.match_to_catalog_sky(centers)
    rows = (mosaics[int(index)] for index in nearest)
    return [({"file_path": f"{row['file_path']}/{row['file_name']}",
              "tile_index": int(np.asarray(row["tile_index"]).item())}, float(distance))
            for row, distance in zip(rows, np.asarray(separation.to_value(u.degree)), strict=True)]


def resolve_mosaics(
    objects: list[Any], config: DownloadConfig, *,
    relogin: Callable[[], bool] | None = None,
) -> dict[int, dict[str, Any]]:
    """Map every object to the mosaic tile that contains it, in a single ADQL query.

    Returns ``{id: {'file_path': '<path>/<name>', 'tile_index': int}}``; objects
    not covered by any tile are absent.

    Raises
    ------
    ArchiveError
        If the tile query itself fails, so a lost session is never mistaken
        for missing sky coverage.
    """
    if not objects:
        return {}
    nearest = _nearest_tiles([o.ra for o in objects], [o.dec for o in objects], config, relogin)
    if not nearest:
        print(f"  Mosaic lookup returned 0 tiles for "
              f"instrument={config.instrument} "
              f"filter={config.filter_name or '-'}")
        return {}
    return {obj.id: tile for obj, (tile, distance) in zip(objects, nearest, strict=True)
            if obj.id is not None and distance <= _MAX_TILE_SEPARATION_DEG}


def _download(ra: float, dec: float, config: DownloadConfig, cutout_radius_arcmin: float, output_file: str,
              mosaic: dict[str, Any]) -> None:
    """Write the cutout of one tile to ``output_file``; an :class:`ArchiveError` says why there is none."""
    try:
        archives.euclid().get_cutout(
            file_path=mosaic["file_path"],
            instrument=config.instrument,
            id=mosaic["tile_index"],
            coordinate=SkyCoord(ra=ra, dec=dec, unit=(u.degree, u.degree), frame="icrs"),
            radius=cutout_radius_arcmin * u.arcmin,
            output_file=output_file,
        )
    except Exception as e:
        raise ArchiveError(f"{type(e).__name__}: {e}") from e
    if not (os.path.exists(output_file) and os.path.getsize(output_file) > 0):
        raise ArchiveError("the downloaded file is empty")


def download_one_cutout(
    ra: float, dec: float, config: DownloadConfig,
    cutout_radius_arcmin: float, output_file: str, mosaic: dict[str, Any],
) -> bool:
    """Download the cutout at ``(ra, dec)`` from a tile of :func:`resolve_mosaics`.

    Returns whether there is a cutout; the reason of a failure is printed.
    """
    try:
        _download(ra, dec, config, cutout_radius_arcmin, output_file, mosaic)
    except ArchiveError as error:
        tqdm.write(f"  get_cutout failed for ({ra:.4f}, {dec:.4f}): {error}")
        return False
    return True


def fetch_cutout_at(
    ra: float,
    dec: float,
    band_name: str,
    output_file: str,
    cutout_size_vis_pixels: int = 512,
) -> tuple[bool, str | None]:
    """Fetch a single Euclid cutout at one (ra, dec) for one band.

    Bypasses the on-disk star catalog — meant for ad-hoc inference where the
    caller just wants the four-band cube at a given sky position.

    Parameters
    ----------
    ra, dec : float
        ICRS coordinates in degrees.
    band_name : str
        One of ``"VIS" / "Y_E" / "J_E" / "H_E"``.
    output_file : str
        Where to write the FITS. Parent dir must exist.
    cutout_size_vis_pixels : int
        Reference cutout size in VIS pixels at 0.10″/pix. Each band's native
        cutout count is derived so every band covers the same angular field
        (~51.2″ for the default 512 px).

    Returns
    -------
    (ok, error_message) :
        ``ok=True`` on success (file exists and is non-empty); ``ok=False`` with
        an explanation otherwise. Failures are reported without raising.
    """
    cfg = DownloadConfig.for_band(
        band_name, cutout_size_vis_pixels=cutout_size_vis_pixels,
    )
    ok, err = cfg.validate()
    if not ok:
        return False, err

    arcsec_side = cfg.cutout_size * cfg.pixel_scale_arcsec
    cutout_radius_arcmin = (arcsec_side / 2.0) / 60.0

    try:
        nearest = _nearest_tiles([ra], [dec], cfg)
    except ArchiveError as error:
        return False, str(error)
    if not nearest:
        return False, "no mosaic tiles matched the band query"
    tile, distance = nearest[0]
    if distance > _MAX_TILE_SEPARATION_DEG:
        return False, (f"closest {band_name} tile is {distance:.2f}° away "
                       f"— position likely outside Euclid Q1 coverage")
    try:
        _download(ra, dec, cfg, cutout_radius_arcmin, output_file, tile)
    except ArchiveError as error:
        return False, f"get_cutout failed: {error}"
    return True, None
