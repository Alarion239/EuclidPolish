"""The cutouts of evaluated catalogs, as tiles."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.io import fits_values, tolerant
from euclid_polish_lab.eval.real_tiles import headers, tile_entry
from euclid_polish_lab.eval.real_tiles.tile_source import TileSource
from euclid_polish_lab.io.fs_stamp import tree_stamp


def _eval_rows() -> list[dict[str, str]]:
    path = Path(Config.EVAL_RESULTS_DIR) / "manifest.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class CatalogTargets(TileSource):
    """The objects of the last catalog evaluation."""

    id = "eval"
    label = "Evaluation objects"
    description = "Real lens candidates and galaxies of the catalogue evaluation."

    def stamp(self) -> tuple:
        # Depth 1 reaches manifest.csv and every per-object ``<sub>/`` directory,
        # whose mtime moves when its original_stack.fits / SR.fits is added or
        # atomically replaced (the lister reads both, not just the manifest).
        return tree_stamp(Config.EVAL_RESULTS_DIR, 1)

    def entries(self) -> list[tile_entry.TileEntry]:
        root = Path(Config.EVAL_RESULTS_DIR)
        entries = []
        for row in _eval_rows():
            if not tolerant.truthy(row.get("ok")):
                continue
            sub = str(row.get("out_subdir") or row.get("id") or "")
            ra, dec = tolerant.finite(row.get("ra")), tolerant.finite(row.get("dec"))
            if not tile_entry.TILE_ID.fullmatch(sub) or ra is None or dec is None:
                continue                          # synthetic objects have no sky position
            path = root / sub / "original_stack.fits"
            if not path.is_file():
                continue
            header = headers.read_header(path)
            shape = fits_values.image_shape(header)
            grade = str(row.get("grade") or "").strip()
            entries.append(tile_entry.TileEntry(
                source=self.id, id=sub,
                label=f"{row.get('id') or sub}" + (f" · {grade}" if grade else ""),
                ra=ra, dec=dec, shape=shape, polygon=headers.footprint(header, shape),
                extras={"grade": grade,
                        "kind": "lens" if grade in {"A", "B", "C"} else "galaxy",
                        "flux_ratio_sr_over_lr": tolerant.finite(row.get("flux_ratio_sr_over_lr")),
                        # The evaluation SR records no model identity: listed, not a tier.
                        "legacy_sr": ({"file": "SR.fits", "origin": "evaluation", "spec": None,
                                       "identity": None, "fingerprint": None, "legacy": True}
                                      if (root / sub / "SR.fits").is_file() else None)},
            ))
        return entries

    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        cube, header = headers.fits_cube(self.lr_path(entry))
        return cube, headers.wcs_only_header(header)

    def lr_path(self, entry: tile_entry.TileEntry) -> Path:
        return Path(Config.EVAL_RESULTS_DIR) / entry.id / "original_stack.fits"


def catalogue_sr_path(entry: tile_entry.TileEntry) -> Path | None:
    """A catalog object's own SR (``eval/<id>/SR.fits``: the evaluation's
    SR, recorded without a model identity, so listed but not a tier)."""
    legacy = entry.extras.get("legacy_sr") if entry.source == "eval" else None
    if not isinstance(legacy, Mapping) or not legacy.get("file"):
        return None
    path = Path(Config.EVAL_RESULTS_DIR) / entry.id / str(legacy["file"])
    return path if path.is_file() else None
