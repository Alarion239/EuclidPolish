"""The NEXUS filters matched to VIS, Y and J (F090W, F115W and F150W) on the tiles of a field."""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

from euclid_polish.config import Config
from euclid_polish.io import fits_values
from euclid_polish_lab.catalog import downloaded_fits
from euclid_polish_lab.eval.jwst_fields import nexus_mosaics
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import fits_images, nexus
from euclid_polish_lab.io import atomic, fits_plane
from euclid_polish_lab.io.archive_values import write_json

#: The early-release wide epoch-1 pointing-01 mosaics (they cover the deep
#: field), under :func:`.nexus_mosaics.nexus_mosaic_root`; H's F200W is the field's own tile.
NEXUS_EDR_MOSAIC = "edr_wide_ep1_01/wide_ep1_01_{filter}_i2d_data.fits.gz"
#: Rows of the tile footprint's bounding box added on every side before resampling.
_MATCHED_MARGIN = 2


def nexus_edr_mosaic_path(filter_name: str) -> Path:
    """The cached early-release mosaic of ``filter_name`` (e.g. F090W)."""
    return nexus_mosaics.nexus_mosaic_root() / NEXUS_EDR_MOSAIC.format(filter=filter_name.lower())


def nexus_matched_filters(manifest: Mapping[str, Any]) -> list[str]:
    """The NIRCam filters matched to the Euclid bands that a field does not
    carry itself, in Euclid band order (F090W, F115W, F150W for F200W)."""
    own = str(manifest.get("filter") or "").strip().upper()
    return [name for name in dict.fromkeys(Config.JWST_PARTNER_FILTER[band]
                                           for band in Config.LR_INPUT_BAND_NAMES)
            if name != own]


class _ForwardRows:
    """``plane[y0:y1, x0:x1]`` windows for non-decreasing ``y0``, read strictly
    forward: a gzip :class:`fits_plane.FitsPlane` reopens its stream on any
    backward jump, and neighbouring tiles overlap in rows, so the rows a later
    window can still need are kept here instead."""

    def __init__(self, plane: fits_plane.FitsPlane) -> None:
        self.plane = plane
        self.chunks: list[tuple[int, np.ndarray]] = []    # (first row, full-width rows)
        self.end = 0

    def get(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        self.chunks = [(start, rows) for start, rows in self.chunks if start + len(rows) > y0]
        if y1 > self.end:
            start = max(self.end, y0)
            self.chunks.append((start, self.plane[start:y1, :]))
            self.end = y1
        parts = [rows[max(0, y0 - start):y1 - start, x0:x1] for start, rows in self.chunks
                 if start < y1 and start + len(rows) > y0]
        return np.concatenate(parts, axis=0)


def _grid_border(shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y)`` pixel positions of a grid's border (its footprint's edge)."""
    h, w = int(shape[0]), int(shape[1])
    xs = np.concatenate([np.arange(w), np.arange(w), np.zeros(h), np.full(h, w - 1)])
    ys = np.concatenate([np.zeros(w), np.full(w, h - 1), np.arange(h), np.arange(h)])
    return xs.astype(np.float64), ys.astype(np.float64)


def _resample_bilinear(window: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``window`` sampled bilinearly at ``(y, x)``; NaN where any of the four
    neighbors is unobserved (non-finite or exactly 0, the mosaics' fill)."""
    good = np.isfinite(window) & (window != 0)
    values = map_coordinates(np.where(good, window, 0.0).astype(np.float64), [y, x],
                             order=1, cval=0.0)
    weight = map_coordinates(good.astype(np.float64), [y, x], order=1, cval=0.0)
    out = np.full(y.shape, np.nan, np.float32)
    covered = weight > 0.99
    out[covered] = (values[covered] / weight[covered]).astype(np.float32)
    return out


def _source_index(tile: Mapping[str, Any]) -> int:
    return int(tile.get("source_index", tile.get("index", 0)))


def _matched_band_file(tile: Mapping[str, Any], filter_name: str) -> str:
    return f"tiles/jwst_{filter_name.lower()}_{_source_index(tile):04d}.fits"


def _record_matched_bands(directory: Path, filter_name: str, mosaic: Path,
                          files: Mapping[int, str], uncovered: Iterable[int]) -> None:
    """Merge one filter's tile files into the field manifest, re-read just
    before the write (another job may have updated its inference rows)."""
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for tile in manifest.get("tiles") or []:
        if not isinstance(tile, dict):
            continue
        index = int(tile.get("source_index", tile.get("index", -1)))
        band_files = dict(tile.get("jwst_band_files") or {})
        if index in files:
            band_files[filter_name] = files[index]
        else:
            band_files.pop(filter_name, None)
        if band_files:
            tile["jwst_band_files"] = band_files
        else:
            tile.pop("jwst_band_files", None)
    manifest.setdefault("jwst_band_sources", {})[filter_name] = mosaic.name
    manifest.setdefault("jwst_band_uncovered", {})[filter_name] = sorted(set(uncovered))
    write_json(path, manifest)


@dataclass(frozen=True)
class _TileWindow:
    """The grid of one tile and the window ``[y0, y1) × [x0, x1)`` of the mosaic that it needs."""

    index: int
    wcs: WCS
    shape: tuple[int, int]
    y0: int
    y1: int
    x0: int
    x1: int

    @classmethod
    def of(cls, tile: Mapping[str, Any], directory: Path, plane: fits_plane.FitsPlane) -> _TileWindow:
        header = fits.getheader(directory / str(tile["jwst_file"]))
        wcs = WCS(header).celestial
        shape = (int(fits_values.number(header, "NAXIS2")), int(fits_values.number(header, "NAXIS1")))
        x, y = plane.wcs.world_to_pixel_values(*wcs.pixel_to_world_values(*_grid_border(shape)))
        rows, columns = plane.shape
        return cls(_source_index(tile), wcs, shape,
                   y0=max(0, int(np.floor(np.min(y))) - _MATCHED_MARGIN),
                   y1=min(rows, int(np.ceil(np.max(y))) + _MATCHED_MARGIN + 1),
                   x0=max(0, int(np.floor(np.min(x))) - _MATCHED_MARGIN),
                   x1=min(columns, int(np.ceil(np.max(x))) + _MATCHED_MARGIN + 1))

    def sample(self, rows: _ForwardRows) -> np.ndarray | None:
        """The mosaic on the grid of the tile, or None where it has no light."""
        if self.y1 <= self.y0 or self.x1 <= self.x0:
            return None
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        x, y = rows.plane.wcs.world_to_pixel_values(*self.wcs.pixel_to_world_values(xx, yy))
        data = _resample_bilinear(rows.get(self.y0, self.y1, self.x0, self.x1), y - self.y0, x - self.x0)
        return data if fits_images.has_signal(data) else None


def _write_matched_tile(target: Path, data: np.ndarray, wcs: WCS, plane: fits_plane.FitsPlane,
                        filter_name: str) -> None:
    header = fits_images.primary_image_header(
        plane.header, wcs, plane.path.name,
        f"NEXUS early-release {filter_name} resampled (bilinear) onto the F200W tile grid")
    header["BUNIT"] = str(plane.header.get("BUNIT") or "MJy/sr")
    header["FILTER"] = filter_name
    with atomic.temporary_sibling(target, ".fits") as temporary:
        SkyImage(data, header, wcs).write(temporary)
        os.replace(temporary, target)


def _cache_filter(directory: Path, filter_name: str, tiles: list[Mapping[str, Any]],
                  report: Callable[[str], None]) -> tuple[dict[int, str], set[int]]:
    """Write one filter on the grids of ``tiles`` in one forward pass over its mosaic: the files by tile index
    and the tiles that the mosaic does not cover."""
    files: dict[int, str] = {}
    uncovered: set[int] = set()
    with fits_plane.open_plane(nexus_edr_mosaic_path(filter_name)) as plane:
        windows = [(_TileWindow.of(tile, directory, plane), _matched_band_file(tile, filter_name))
                   for tile in tiles]
        rows = _ForwardRows(plane)
        for window, relative in sorted(windows, key=lambda item: item[0].y0):
            report(f"NEXUS {filter_name} tile {window.index:04d}")
            data = window.sample(rows)
            if data is None:
                uncovered.add(window.index)
                continue
            _write_matched_tile(directory / relative, data, window.wcs, plane, filter_name)
            files[window.index] = relative
    return files, uncovered


def cache_nexus_matched_bands(field_id: str, *, progress: Progress | None = None) -> dict[str, Any]:
    """Add the NIRCam filters matched to VIS, Y and J to a NEXUS field.

    For each filter (:func:`nexus_matched_filters`) the cached early-release
    mosaic (:func:`nexus_edr_mosaic_path`) is streamed once, its tiles taken
    in mosaic row order, and resampled bilinearly onto each tile's own
    F200W grid (``jwst_file``: same 0.03″ pixels, no blur) as
    ``tiles/jwst_<filter>_NNNN.fits`` in MJy/sr. A tile the mosaic does not
    cover gets no file and is listed in the manifest's
    ``jwst_band_uncovered``; the files are recorded per tile as
    ``jwst_band_files``. Readable files are reused, so a rerun only fills
    what is missing. Returns ``{filter: {written, existing, uncovered}}``."""
    manifest = nexus.read_field_manifest(field_id)
    if manifest is None:
        raise ValueError(f"no saved NEXUS field {field_id!r}")
    directory = nexus.nexus_field_root() / field_id
    tiles = [tile for tile in manifest.get("tiles") or []
             if isinstance(tile, Mapping) and isinstance(tile.get("jwst_file"), str)
             and downloaded_fits.is_readable_fits(directory / str(tile["jwst_file"]))]
    filters = nexus_matched_filters(manifest)
    known = manifest.get("jwst_band_uncovered") or {}
    uncovered = {name: {int(index) for index in known.get(name) or []} for name in filters}
    work = {name: [tile for tile in tiles if _source_index(tile) not in uncovered[name]
                   and not downloaded_fits.is_readable_fits(directory / _matched_band_file(tile, name))]
            for name in filters}
    missing = [nexus_edr_mosaic_path(name) for name in filters
               if work[name] and not nexus_edr_mosaic_path(name).is_file()]
    if missing:
        raise RuntimeError("NEXUS early-release mosaic not cached: "
                           + ", ".join(os.fspath(path) for path in missing))
    tick = progress or no_progress
    total = max(1, sum(len(todo) for todo in work.values()))
    done = itertools.count()
    summary: dict[str, Any] = {}
    for name in filters:
        todo = {_source_index(tile) for tile in work[name]}
        existing = {_source_index(tile): _matched_band_file(tile, name) for tile in tiles
                    if _source_index(tile) not in todo | uncovered[name]}
        written: dict[int, str] = {}
        if todo:
            written, empty = _cache_filter(
                directory, name, work[name], lambda label: tick(next(done), total, label))
            uncovered[name] |= empty
        _record_matched_bands(directory, name, nexus_edr_mosaic_path(name), {**existing, **written},
                              uncovered[name])
        summary[name] = {"written": len(written), "existing": len(existing),
                         "uncovered": len(uncovered[name])}
    tick(total, total, "NEXUS matched bands cached")
    return summary
