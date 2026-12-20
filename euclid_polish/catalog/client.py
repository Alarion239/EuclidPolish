"""``EuclidCatalog`` — the authenticated client for all Euclid archive operations.

Construction authenticates eagerly::

    cat = EuclidCatalog(login="user", password="pw")   # explicit
    cat = EuclidCatalog()                               # EUCLID_USER / EUCLID_PASSWORD

and raises :class:`EuclidAuthError` if no credentials are available or the login
fails. The instance owns the session (astroquery's ``Euclid`` is a process-global
singleton; a class-level lock serialises (re)login). Queries return
:class:`~euclid_polish.catalog.catalog_object.CatalogObject` lists; downloads
return cutout FITS / a multi-band :class:`~euclid_polish.image.Image`.
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from typing import Any

from astroquery.esa.euclid import Euclid

from euclid_polish.catalog.catalog_object import CatalogObject
from euclid_polish.catalog.cutout_batch import CutoutBatch
from euclid_polish.catalog.downloader import ArchiveError, DownloadConfig, fetch_cutout_at
from euclid_polish.catalog.validator import FitsValidator
from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.euclid import read_euclid_cutouts
from euclid_polish.io.archive_values import number_of
from euclid_polish.photometry import ab_mag_to_uJy, uJy_to_ab_mag
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.records import Stamp


class EuclidAuthError(RuntimeError):
    """Raised when Euclid authentication cannot be established."""


class EuclidCatalog:
    """Authenticated access to the Euclid science archive."""

    #: astroquery's ``Euclid`` is a process-global singleton — one login lock.
    _login_lock = threading.Lock()

    def __init__(self, login: str | None = None, password: str | None = None,
                 *, _skip_login: bool = False) -> None:
        self._user: str | None = None
        self._password: str | None = None
        if _skip_login:
            return
        user, pw = self._resolve_credentials(login, password)
        self._do_login(user, pw)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_credentials(login: str | None,
                             password: str | None) -> tuple[str, str]:
        if login and password:
            return login, password
        env_user = os.environ.get("EUCLID_USER")
        env_pw = os.environ.get("EUCLID_PASSWORD")
        if env_user and env_pw:
            return env_user, env_pw
        raise EuclidAuthError(
            "No Euclid credentials: set EUCLID_USER and EUCLID_PASSWORD, "
            "or pass login=/password=.")

    def _do_login(self, user: str, password: str) -> None:
        with self._login_lock:
            try:
                Euclid.login(user=user, password=password)
            except Exception as e:
                raise EuclidAuthError(f"Euclid login failed: {e}") from e
            # Astroquery 0.4.11's Euclid wrapper catches HTTPError itself and
            # returns ``None`` after a rejected TAP/data-service login.  Check
            # the state maintained by TapPlus so that a silent rejection is
            # not recorded as an authenticated WebUI session.  Test doubles
            # and older clients may not expose this private state; in that
            # case the absence of an exception remains the compatibility path.
            logged_in = getattr(Euclid, "_TapPlus__isLoggedIn", None)
            if logged_in is False:
                raise EuclidAuthError(
                    "Euclid login was rejected by the archive. Check the "
                    "username/password and the Euclid Science Archive status."
                )
        self._user, self._password = user, password

    @property
    def user(self) -> str | None:
        """The authenticated username, or ``None`` (unauthenticated client)."""
        return self._user

    @property
    def is_authenticated(self) -> bool:
        """True if this client was constructed with credentials."""
        return self._user is not None

    def relogin(self) -> bool:
        """Refresh the session after a mid-batch TAP expiry. ``False`` on failure."""
        if not self._user or not self._password:
            return False
        try:
            with self._login_lock:
                Euclid.login(user=self._user, password=self._password)
            return True
        except Exception:
            return False

    @classmethod
    def anonymous(cls) -> EuclidCatalog:
        """A client that does not log in.

        It needs no credentials. Requests go out with whatever session the
        process already has, so only public data is sure to be reachable, and
        :meth:`relogin` does nothing.
        """
        return cls(_skip_login=True)

    # ------------------------------------------------------------------
    # Queries → CatalogObject lists
    # ------------------------------------------------------------------

    def query_bright_stars(
        self, num_stars: int, *,
        ra: float | None = None, dec: float | None = None,
        radius: float | None = None,
        magnitude_limit: float | None = None,
        magnitude_min: float | None = None,
        snr_min: float | None = None,
        require_unmasked: bool = True,
    ) -> list[CatalogObject]:
        """Top-``num_stars`` mask-free point sources by VIS PSF flux (descending).

        Magnitudes are AB (``Config.AB_ZP_UJY``); the raw PSF flux + error are
        kept on each object. ``require_unmasked`` adds ``det_quality_flag = 0``
        (the MER clean-point-source cut) and ``flag_vis = 0`` (excludes sources
        with any SExtractor flag bits set, including saturation). ``snr_min``
        keeps ``flux ≥ snr·err``. A cone (``ra``/``dec``/``radius``) is optional
        but must be given together. Returns objects in flux order; persistence/dedup
        is the caller's job.
        """
        if num_stars <= 0:
            raise ValueError("num_stars must be positive")
        if (magnitude_min is not None and magnitude_limit is not None
                and magnitude_min >= magnitude_limit):
            raise ValueError("magnitude_min must be < magnitude_limit")
        cone = [v is not None for v in (ra, dec, radius)]
        if any(cone) and not all(cone):
            raise ValueError("ra, dec, and radius must be provided together")

        where = ["flux_vis_psf IS NOT NULL", "flux_vis_psf > 0",
                 "fluxerr_vis_psf IS NOT NULL", "fluxerr_vis_psf > 0"]
        # MER flux columns are µJy — magnitude limits become flux bounds.
        if magnitude_limit is not None:
            where.append(f"flux_vis_psf > {ab_mag_to_uJy(magnitude_limit)}")
        if magnitude_min is not None:
            where.append(f"flux_vis_psf < {ab_mag_to_uJy(magnitude_min)}")
        if snr_min is not None and snr_min > 0:
            where.append(f"flux_vis_psf > {float(snr_min)} * fluxerr_vis_psf")
        if require_unmasked:
            where.append("det_quality_flag = 0")
            where.append("flag_vis = 0")
        if all(cone):
            where.append(
                f"CONTAINS(POINT('ICRS', right_ascension, declination), "
                f"CIRCLE('ICRS', {ra}, {dec}, {radius})) = 1")

        query = (f"SELECT TOP {num_stars} right_ascension, declination, "
                 f"flux_vis_psf, fluxerr_vis_psf FROM catalogue.mer_catalogue "
                 f"WHERE {' AND '.join(where)} ORDER BY flux_vis_psf DESC")
        job = Euclid.launch_job_async(query)
        results = job.get_results() if job is not None else None

        objs: list[CatalogObject] = []
        for row in results or []:
            flux = number_of(row["flux_vis_psf"])
            ra_value = number_of(row["right_ascension"])
            dec_value = number_of(row["declination"])
            if (
                flux is None or flux <= 0
                or ra_value is None or dec_value is None
            ):
                continue
            ferr = number_of(row["fluxerr_vis_psf"])
            objs.append(CatalogObject(
                ra=ra_value, dec=dec_value,
                magnitude=float(uJy_to_ab_mag(flux)), flux_psf_uJy=flux,
                fluxerr_psf_uJy=ferr if ferr is not None else float("nan"),
                kind="star"))
        return objs

    def query_galaxies(self, ra: float, dec: float, radius_deg: float, *,
                       limit: int = Config.GalaxySelection.MAX_RESULTS,
                       diam_lo_arcsec: float = Config.GalaxySelection.DIAM_LO_ARCSEC,
                       diam_hi_arcsec: float = Config.GalaxySelection.DIAM_HI_ARCSEC,
                       mag_floor: float = Config.GalaxySelection.MAG_FLOOR,
                       ) -> list[CatalogObject]:
        """Clean, resolved, bigger-end galaxies in a cone (``kind='galaxy'``).

        Server-side cuts: extended + non-spurious via NULL-safe flag tests
        (``point_like_flag``/``spurious_flag`` ``IS NULL OR = 0`` — the MER flags
        are NULL for ordinary sources and only set ``= 1`` for point-like /
        spurious ones, so a bare ``= 0`` matched nothing), clean
        (``det_quality_flag = 0``), segmentation area within the
        ``diam_lo_arcsec``–``diam_hi_arcsec`` diameter window, capped at ``limit``
        rows. Here we drop sources fainter than ``mag_floor``. All four default to
        :class:`Config.GalaxySelection`.
        """
        if radius_deg <= 0:
            raise ValueError(f"radius_deg must be positive, got {radius_deg}")
        area_lo = math.pi * ((diam_lo_arcsec / 2.0) / Config.VIS_PIXEL_SCALE_ARCSEC) ** 2
        area_hi = math.pi * ((diam_hi_arcsec / 2.0) / Config.VIS_PIXEL_SCALE_ARCSEC) ** 2
        query = (
            f"SELECT TOP {limit} object_id, right_ascension, declination, "
            "segmentation_area, flux_vis_psf FROM catalogue.mer_catalogue "
            f"WHERE CONTAINS(POINT('ICRS', right_ascension, declination), "
            f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1 "
            "AND (point_like_flag IS NULL OR point_like_flag = 0) "
            "AND (spurious_flag IS NULL OR spurious_flag = 0) "
            "AND det_quality_flag = 0 "
            f"AND segmentation_area BETWEEN {area_lo:.1f} AND {area_hi:.1f} "
            "AND flux_vis_psf IS NOT NULL AND flux_vis_psf > 0")
        job = Euclid.launch_job(query)
        results = job.get_results() if job is not None else None

        objs: list[CatalogObject] = []
        for row in results or []:
            r = number_of(row["right_ascension"])
            d = number_of(row["declination"])
            flux = number_of(row["flux_vis_psf"])
            if r is None or d is None or flux is None or flux <= 0:
                continue
            mag = float(uJy_to_ab_mag(flux))
            if mag >= mag_floor:
                continue
            objs.append(CatalogObject(ra=r, dec=d, magnitude=mag,
                                      flux_psf_uJy=flux, kind="galaxy"))
        return objs

    # ------------------------------------------------------------------
    # Downloads
    # ------------------------------------------------------------------

    def fetch(
        self, ra: float, dec: float, size: int,
        *, bands: Sequence[str] = Config.LR_INPUT_BAND_NAMES,
        store=None,
    ) -> Image:
        """Download a cutout at one position, one plane per band, in electrons.

        Parameters
        ----------
        ra, dec : float
            ICRS coordinates in degrees.
        size : int
            Cutout side in VIS pixels of 0.10 arcsec.
        bands : sequence of str
            Band names (default ``Config.LR_INPUT_BAND_NAMES``).
        store : ProvStore, optional
            Provenance store that mints the id; defaults to ``default_store()``.

        Returns
        -------
        Image, shape (H, W, len(bands)), electrons over the stack
            Role ``REAL``, stamped, with the WCS of the cutouts
            (see :func:`~euclid_polish.image.euclid.read_euclid_cutouts`).

        Raises
        ------
        ArchiveError
            If a band cannot be downloaded.
        """
        with tempfile.TemporaryDirectory() as folder:
            files = {name: os.path.join(folder, f"{name}.fits") for name in bands}
            for band_name, path in files.items():
                ok, err = fetch_cutout_at(
                    ra=ra, dec=dec, band_name=band_name,
                    output_file=path, cutout_size_vis_pixels=size,
                )
                if not ok:
                    raise ArchiveError(
                        f"EuclidCatalog.fetch: band {band_name} failed: {err}")
            image = read_euclid_cutouts(
                files, bands=bands, pixel_scale_arcsec=Config.VIS_PIXEL_SCALE_ARCSEC)
        return image.with_stamp(Stamp(id=mint_id(store), schema_version=3))

    # ------------------------------------------------------------------
    # Batch cutout download (a whole CatalogObject list, one band)
    # ------------------------------------------------------------------

    def download_cutouts(
        self, objects: list[CatalogObject], output_dir: str,
        config: DownloadConfig, *,
        ids: list[int] | None = None,
        show_progress: bool = True,
        progress_cb: Callable[[int, int, str], None] | None = None,
        retry_failed: bool = False,
        validator: FitsValidator | None = None,
    ) -> dict[str, Any]:
        """Download ``config.band`` cutouts for ``objects`` into ``output_dir``.

        Cutouts land in ``<output_dir>/cutouts/<band>/star_<id>_<size>.fits`` and
        each object's per-``(band, size)`` flags are updated in place; the list is
        persisted to ``<output_dir>/<CATALOG_FILE>`` via
        :meth:`CatalogObject.write`. Mutates ``objects`` in place.

        ``ids`` restricts the download to those object ids. ``retry_failed``
        clears this band's ``download_failed`` flags first so the objects get
        re-attempted. ``progress_cb(current, total, label)`` drives the WebUI
        progress bar.

        Returns a summary dict. When the archive does not answer the tile
        query, every ``download_failed`` flag stays as it was and the summary
        has an ``"error"`` entry with the reason.
        """
        batch = CutoutBatch(objects, output_dir, config, validator or FitsValidator())
        return batch.download(
            relogin=self.relogin, ids=ids, retry_failed=retry_failed,
            show_progress=show_progress, progress_cb=progress_cb)
