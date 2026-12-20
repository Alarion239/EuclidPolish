"""The NEXUS tiles with their JWST images, on the pixel grid of a super-resolved image.

A NEXUS tile is a Euclid cutout with JWST/NIRCam imaging of the same sky. For the ring
correlation of :mod:`euclid_polish.eval.jwst_resolution` the JWST image of each tile is
resampled once to the 0.05″ grid, in the electrons of the matching Euclid band, and
cached. H has its own F200W image per tile; the other bands (or any band) are cut out of
a NIRCam mosaic.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Collection, Iterable, Sequence

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import zoom

from euclid_polish.catalog.jwst_overlap import overlap_root
from euclid_polish.config import Config
from euclid_polish.ensemble import EnsembleModel
from euclid_polish.eval import jwst_resolution as jr
from euclid_polish.eval.real_tiles import listing, tile_entry
from euclid_polish.eval.stored_models import locations, milestones, model_list
from euclid_polish.io import atomic, fits_plane
from euclid_polish.io.npz import write_npz
from euclid_polish.training.inference import scaled_wcs_header

_LOGGER = logging.getLogger(__name__)

JWST_PIXEL_ARCSEC = 0.03
BANDS = tuple(Config.LR_INPUT_BAND_NAMES)              # (VIS, Y_E, J_E, H_E)
#: The band whose JWST partner (F200W) the field ships per tile.
FIELD_TILE_BAND = "H_E"
#: The early-release wide epoch-1 pointing 01 mosaics (they cover the field).
EDR_MOSAIC = "nexus_mosaics/edr_wide_ep1_01/wide_ep1_01_{filter}_i2d_data.fits.gz"

#: A tile's Euclid input, its JWST image and its measured (y, x) registration shift.
TileJWST = tuple[np.ndarray, np.ndarray, tuple[float, ...] | None]


def nexus_entries(limit: int | None = None, ids: Collection[str] | None = None) -> list[tile_entry.TileEntry]:
    """The NEXUS tiles that have a JWST image, at most ``limit`` of them.

    Parameters
    ----------
    limit : int, optional
        Keep the first ``limit`` tiles.
    ids : collection of str, optional
        Keep only the tiles with these identifiers.
    """
    return [e for e in listing.list_entries("nexus")
            if e.extras.get("jwst_file") and (ids is None or e.id in ids)][:limit]


def euclid_input(cache: str, entry: tile_entry.TileEntry) -> np.ndarray:
    """A tile's Euclid input, read from the resampling cache when it is there.

    Returns
    -------
    ndarray, shape (H, W, 4), electrons per 0.1″ pixel
        Bands in the order of :data:`BANDS`.
    """
    path = os.path.join(cache, f"{entry.id}.npz")
    if os.path.isfile(path):
        with np.load(path) as data:
            return np.asarray(data["lr"], np.float32)
    return np.asarray(listing.get_tile("nexus", entry.id, entry=entry).lr_e, np.float32)


def mosaic_path(band: str) -> str | None:
    """The NIRCam mosaic ``band`` is sampled from, ``None`` for H (it has per-tile images)."""
    if band == FIELD_TILE_BAND:
        return None
    return os.path.join(str(overlap_root()), EDR_MOSAIC.format(filter=jr.JWST_FILTER[band].lower()))


def mosaic_cache_dir(cache: str, band: str, mosaic: str | None) -> str:
    """Folder of the resampled tiles of ``band``, one per mosaic (the cache itself without one)."""
    if not mosaic:
        return cache
    return os.path.join(cache, f"{band}-{os.path.basename(mosaic).split('_i2d')[0]}")


def jwst_on_sr_grid(cache: str, entries: Sequence[tile_entry.TileEntry], band: str, mosaic: str | None,
                    log: Callable[[str], None] = _LOGGER.info) -> dict[str, TileJWST]:
    """Each tile's Euclid input and its JWST image on the super-resolved grid.

    Missing tiles are resampled and written to ``cache``; a mosaic is read in one forward
    pass, tiles in row order, because it is a large gzip file.

    Parameters
    ----------
    cache : str
        Folder of the resampled tiles.
    entries : sequence of TileEntry
        Tiles of :func:`nexus_entries`.
    band : str
        Euclid band; it selects the NIRCam filter and the flux unit.
    mosaic : str or None
        NIRCam mosaic to sample, or ``None`` for the field's own per-tile images.
    log : callable
        Receives a progress line every 50 tiles.

    Returns
    -------
    dict of str to tuple
        Tile id → (input of shape (H, W, 4) in electrons, JWST image of shape (2H, 2W)
        in electrons of ``band`` per 0.05″ pixel with NaN where it has no data, shift or
        ``None`` where too little is covered to measure one).
    """
    if mosaic:
        return _from_mosaic(cache, entries, band, mosaic, log)
    return _from_field_tiles(cache, entries, band)


def _sr_wcs(entry: tile_entry.TileEntry) -> WCS:
    return WCS(scaled_wcs_header(listing.required_lr_header(entry), 2)).celestial


def _save_tile(path: str, **arrays: np.ndarray) -> None:
    """Write one cache file atomically: a truncated one would be read by the next run."""
    with atomic.temporary_sibling(path, ".npz") as temporary:
        write_npz(temporary, arrays)
        os.replace(temporary, path)


def _shift_array(shift: tuple[float, float] | None) -> np.ndarray:
    return np.asarray(shift if shift is not None else [], np.float64)


def _shift_tuple(stored: np.ndarray) -> tuple[float, ...] | None:
    return tuple(stored) if stored.size else None


def _from_field_tiles(cache: str, entries: Iterable[tile_entry.TileEntry], band: str) -> dict[str, TileJWST]:
    out: dict[str, TileJWST] = {}
    for entry in entries:
        path = os.path.join(cache, f"{entry.id}.npz")
        if not os.path.isfile(path):
            lr = euclid_input(cache, entry)
            plane = listing.jwst_planes(entry)[0]
            jwst = jr.jwst_on_grid(np.asarray(plane["data"], np.float64), WCS(plane["header"]).celestial,
                                   _sr_wcs(entry), (2 * lr.shape[0], 2 * lr.shape[1]), JWST_PIXEL_ARCSEC,
                                   to_e=jr.mjysr_to_e(band))
            shift = jr.registration_shift(lr[..., BANDS.index(band)], jwst, jr.EUCLID_FWHM_ARCSEC[band])
            _save_tile(path, lr=lr, jwst=jwst.astype(np.float32), shift=_shift_array(shift))
        with np.load(path) as data:
            out[entry.id] = (data["lr"], data["jwst"], _shift_tuple(data["shift"]))
    return out


def _from_mosaic(cache: str, entries: Sequence[tile_entry.TileEntry], band: str, mosaic: str,
                 log: Callable[[str], None]) -> dict[str, TileJWST]:
    folder = mosaic_cache_dir(cache, band, mosaic)
    os.makedirs(folder, exist_ok=True)
    missing = [e for e in entries if not os.path.isfile(os.path.join(folder, f"{e.id}.npz"))]
    if missing:
        to_e = jr.mjysr_to_e(band)
        with fits_plane.open_plane(mosaic) as plane:
            ny, nx = plane.shape

            def bounds(entry):
                lr_shape = euclid_input(cache, entry).shape
                h, w = 2 * int(lr_shape[0]), 2 * int(lr_shape[1])
                ys, xs = np.array([0, 0, h - 1, h - 1]), np.array([0, w - 1, 0, w - 1])
                mx, my = plane.wcs.world_to_pixel_values(*_sr_wcs(entry).pixel_to_world_values(xs, ys))
                return (max(0, int(np.floor(my.min())) - 8), min(ny, int(np.ceil(my.max())) + 9),
                        max(0, int(np.floor(mx.min())) - 8), min(nx, int(np.ceil(mx.max())) + 9), (h, w))

            ordered = sorted(((bounds(e), e) for e in missing), key=lambda item: item[0][0])
            for n, ((y0, y1, x0, x1, shape), entry) in enumerate(ordered, 1):
                lr = euclid_input(cache, entry)
                if y1 <= y0 or x1 <= x0:
                    jwst = np.full(shape, np.nan, np.float32)
                else:
                    cut = plane[y0:y1, x0:x1]
                    jwst = jr.jwst_on_grid(np.asarray(cut, np.float64),
                                           plane.wcs.slice((slice(y0, y1), slice(x0, x1))),
                                           _sr_wcs(entry), shape, JWST_PIXEL_ARCSEC, to_e=to_e)
                shift = jr.registration_shift(lr[..., BANDS.index(band)], jwst,
                                              jr.EUCLID_FWHM_ARCSEC[band])
                _save_tile(os.path.join(folder, f"{entry.id}.npz"), jwst=jwst.astype(np.float32),
                           shift=_shift_array(shift))
                if n % 50 == 0:
                    log(f"  sampled {n}/{len(ordered)} tiles from {os.path.basename(mosaic)}")
    out: dict[str, TileJWST] = {}
    for entry in entries:
        with np.load(os.path.join(folder, f"{entry.id}.npz")) as data:
            out[entry.id] = (euclid_input(cache, entry), data["jwst"], _shift_tuple(data["shift"]))
    return out


def band_runner(spec: str, band: str) -> Callable[[np.ndarray], np.ndarray]:
    """A function from a Euclid input to one band of a model's super-resolved image.

    Parameters
    ----------
    spec : str
        A model spec, ``milestone:member_NNN@STEP``, or ``lr`` for the input itself
        upsampled by cubic spline with its flux kept.
    band : str
        Euclid band to return.

    Returns
    -------
    callable
        Maps (H, W, 4) electrons per 0.1″ pixel to (2H, 2W) electrons per 0.05″ pixel.

    Raises
    ------
    ValueError
        If ``spec`` is unavailable.
    """
    b = BANDS.index(band)
    if spec == "lr":
        # grid_mode keeps the fine pixels aligned with the coarse ones, as in an SR.
        return lambda lr: zoom(np.nan_to_num(lr[..., b].astype(np.float64)), 2, order=3,
                               grid_mode=True, mode="grid-mirror") / 4.0
    if spec.startswith("milestone:"):
        model = milestones.load(*milestones.parse_spec(spec))
    else:
        item = model_list.resolve_spec(spec)
        if not item.available:
            raise ValueError(f"{spec}: not a runnable model ({item.reason})")
        model = EnsembleModel(locations.ensemble_dir(), labels=[item.reads[0]],
                              include_universal=True, starless=False)
    return lambda lr: np.asarray(model.member_arrays(np.ascontiguousarray(lr, np.float32))[0],
                                 np.float32)[..., b]


def noise_sigma(images: Iterable[np.ndarray]) -> float:
    """Per-pixel noise of a set of images: a clipped MAD of every seventh finite pixel."""
    values = np.concatenate([x[np.isfinite(x)].ravel()[::7] for x in images])
    sigma = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    for _ in range(3):
        core = values[np.abs(values - np.median(values)) < 3.0 * sigma]
        sigma = 1.4826 * float(np.median(np.abs(core - np.median(core))))
    return sigma


__all__ = [
    "BANDS",
    "EDR_MOSAIC",
    "FIELD_TILE_BAND",
    "JWST_PIXEL_ARCSEC",
    "band_runner",
    "euclid_input",
    "jwst_on_sr_grid",
    "mosaic_cache_dir",
    "mosaic_path",
    "nexus_entries",
    "noise_sigma",
]
