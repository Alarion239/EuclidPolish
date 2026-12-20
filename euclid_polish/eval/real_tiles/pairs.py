"""The saved pairs of one Euclid and one JWST cutout."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.catalog.jwst_overlap import overlap_root
from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import fits_images, headers, legacy_outputs, tile_entry
from euclid_polish.eval.real_tiles.tile_source import TileSource, jwst_plane
from euclid_polish.io import fits_values
from euclid_polish.io.archive_values import number_of, text_of
from euclid_polish.io.fs_stamp import tree_stamp
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero


def pair_root() -> Path:
    return overlap_root() / "paired_fields"


def pair_is_usable(directory: Path, manifest: Mapping[str, Any]) -> bool:
    """Reject old/partial caches, including successful-but-blank cutouts."""
    files = manifest.get("files", {})
    required = [
        directory / str(files.get("euclid", "euclid_vis.fits")),
        directory / str(files.get("jwst_native", "jwst_native.fits")),
        directory / str(files.get("euclid_png", "euclid_vis.png")),
        directory / str(files.get("jwst_png", "jwst_aligned.png")),
    ]
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        return False
    try:
        euclid_data, _, _, _ = fits_images.find_image(required[0])
        jwst_data, _, _, _ = fits_images.find_image(required[1])
    except (OSError, ValueError):
        return False
    return fits_images.has_signal(euclid_data) and fits_images.has_signal(jwst_data)


def enrich_manifest_metadata(directory: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Add pixel metadata to older cached manifests when their FITS files exist."""
    result = dict(manifest)
    files = manifest.get("files", {})
    try:
        euclid_data, euclid_header, euclid_wcs, _ = fits_images.find_image(
            directory / str(files.get("euclid", "euclid_vis.fits")),
        )
        jwst_data, jwst_header, jwst_wcs, _ = fits_images.find_image(
            directory / str(files.get("jwst_native", "jwst_native.fits")),
        )
    except (OSError, ValueError):
        return result
    result.setdefault("euclid_product", result.get("euclid_file_name", ""))
    result["euclid_metadata"] = result.get(
        "euclid_metadata", fits_images.pixel_metadata(euclid_data, euclid_wcs, euclid_header),
    )
    result["jwst_metadata"] = result.get(
        "jwst_metadata", fits_images.pixel_metadata(jwst_data, jwst_wcs, jwst_header),
    )
    aligned_path = directory / str(files.get("jwst_aligned", "jwst_aligned_to_euclid.fits"))
    if aligned_path.is_file():
        try:
            aligned_data, aligned_header, aligned_wcs, _ = fits_images.find_image(aligned_path)
            result["aligned_metadata"] = result.get(
                "aligned_metadata", fits_images.pixel_metadata(aligned_data, aligned_wcs, aligned_header),
            )
        except (OSError, ValueError):
            pass
    return result


def saved_pairs(*, source: str | None = None) -> list[dict[str, Any]]:
    """List verified paired fields, including imports outside the discovery CSV."""
    results: list[dict[str, Any]] = []
    root = pair_root()
    if not root.is_dir():
        return results
    for directory in sorted(root.iterdir(), key=lambda path: path.name):
        if not directory.is_dir():
            continue
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict) or not pair_is_usable(directory, manifest):
            continue
        if source is not None and text_of(manifest.get("source")) != source:
            continue
        results.append(enrich_manifest_metadata(directory, manifest))
    return results


class PairTiles(TileSource):
    """The saved pairs."""

    id = "pair"
    label = "JWST × Euclid pairs"
    description = "Downloaded JWST × Euclid comparison pairs."

    def stamp(self) -> tuple:
        return tree_stamp(pair_root(), 2)

    def entries(self) -> list[tile_entry.TileEntry]:
        entries = []
        for manifest in saved_pairs():
            identifier = str(manifest.get("field_id") or "")
            if not tile_entry.TILE_ID.fullmatch(identifier):
                continue
            directory = pair_root() / identifier
            lr_input = (manifest.get("lr_input") or {}).get("file") or \
                "starfull_inference/euclid_lr_vis_y_j_h.fits"
            has_lr = (directory / lr_input).is_file()
            vis = str((manifest.get("files") or {}).get("euclid") or "euclid_vis.fits")
            header = headers.read_header(directory / (lr_input if has_lr else vis))
            shape = fits_values.image_shape(header)
            production = legacy_outputs.legacy_record(manifest.get("inference"), directory=directory,
                                                      origin="pair")
            extra_runs = manifest.get("model_inference")
            others = [legacy_outputs.legacy_record(record, directory=directory, origin="pair")
                      for record in (extra_runs.values() if isinstance(extra_runs, Mapping) else [])]
            entries.append(tile_entry.TileEntry(
                source=self.id, id=identifier,
                label=str(manifest.get("target_name") or identifier),
                ra=number_of(manifest.get("ra_deg")),
                dec=number_of(manifest.get("dec_deg")),
                shape=shape, bands=tile_entry.BAND_NAMES if has_lr else ("VIS",), has_jwst=True,
                polygon=headers.footprint(header, shape),
                extras={"lr_file": lr_input if has_lr else None, "vis_file": vis,
                        "jwst_bands": [dict(band) for band in manifest.get("jwst_bands") or []]
                        or [{"filter": manifest.get("jwst_filters") or "JWST",
                             "file": (manifest.get("files") or {}).get("jwst_native")}],
                        "size_arcsec": manifest.get("size_arcsec"),
                        "legacy_sr": production,
                        "legacy_outputs": legacy_outputs.legacy_outputs(production, *others)},
            ))
        return entries

    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        cube, header = headers.fits_cube(self._euclid_file(entry))
        if cube.shape[-1] == 1:
            cube = cube * adu_per_s_to_electrons_factor(
                header_magzero(header, source="pair VIS"), Config.get_band("VIS"))
        return cube, headers.wcs_only_header(header)

    def lr_path(self, entry: tile_entry.TileEntry) -> Path | None:
        return self._euclid_file(entry)

    def _euclid_file(self, entry: tile_entry.TileEntry) -> Path:
        return pair_root() / entry.id / str(entry.extras.get("lr_file") or entry.extras["vis_file"])

    def lr_header(self, entry: tile_entry.TileEntry) -> fits.Header | None:
        return headers.wcs_only_header(headers.read_header(self._euclid_file(entry)))

    def jwst_planes(self, entry: tile_entry.TileEntry) -> list[dict[str, Any]]:
        directory = pair_root() / entry.id
        return [jwst_plane(directory / str(band["file"]), str(band.get("filter") or "JWST"))
                for band in entry.extras.get("jwst_bands") or []
                if band.get("file") and (directory / str(band["file"])).is_file()]
