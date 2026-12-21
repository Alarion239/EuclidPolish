"""Flux conservation on the NEXUS tiles: the Euclid MER catalog's own
photometry redone on each model's SR and compared with the reported flux and
error (:mod:`euclid_polish_lab.eval.flux_conservation`).

    python scripts/flux_conservation.py --models universal:member_249,production \\
        --out data/jwst_euclid_overlap/flux_conservation/report.json

Galaxies: MER sources detected in VIS, not spurious, ``POINT_LIKE_PROB`` <
0.1, Kron S/N ≥ 10, isolated (the input gives back the catalog's Kron flux
within 0.5σ: MER masked no neighbor), with the Kron ellipse and the 4-FWHM matched aperture
inside the tile. ``lr`` (the input, each pixel split in four — exactly the
input's photometry) is always measured: it is the baseline every pull is
read against and sets the aperture corrections. The catalog is fetched
once from the Euclid archive (public Q1) into ``--catalogue``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.photometry import uJy_to_ab_mag, uJy_to_electrons
from euclid_polish.training.inference import scaled_wcs_header
from euclid_polish_lab.eval import flux_conservation as fc
from euclid_polish_lab.eval.flux_conservation import ISOLATED_PULL
from euclid_polish_lab.eval.mer_photometry import MARGIN_LR_PX, column, fetch_catalogue, galaxies
from euclid_polish_lab.web.helpers import model_catalog
from euclid_polish_lab.web.helpers import real_tiles as rt

#: Catalog columns that place and shape the apertures of a galaxy.
SHAPE = ("kron_radius", "ellipticity", "position_angle", "fwhm")


class _Members:
    """The SR of one tile per checkpoint, computed when it is first asked for."""

    def __init__(self, runner: model_catalog.CheckpointRunner, lr: np.ndarray) -> None:
        self.runner, self.lr = runner, lr
        self.memory: dict[str, np.ndarray] = {}

    def get(self, label: str) -> np.ndarray:
        if label not in self.memory:
            self.memory[label] = self.runner.predict(self.lr, label)
        return self.memory[label]


def tile_galaxies(entry: rt.TileEntry, cat: Table, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Catalog rows whose largest aperture lies inside a tile, and their ``(x, y)`` on its SR grid."""
    header = rt.lr_header(entry)
    if header is None:
        raise ValueError(f"tile {entry.id} has no celestial coordinates")
    ra, dec = column(cat, "right_ascension"), column(cat, "declination")
    x, y = WCS(header).celestial.world_to_pixel_values(ra, dec)
    h, w = shape
    reach = np.maximum(column(cat, "kron_radius"),
                       2.0 * column(cat, "fwhm") / fc.LR_PIXEL_ARCSEC) + MARGIN_LR_PX
    inside = np.flatnonzero((x - reach > 0) & (x + reach < w - 1) & (y - reach > 0) & (y + reach < h - 1))
    sx, sy = WCS(scaled_wcs_header(header, 2)).celestial.world_to_pixel_values(ra[inside], dec[inside])
    return inside, np.stack([sx, sy], 1)


def measure_tiles(items: Mapping[str, model_catalog.ModelSpec], entries: list[rt.TileEntry],
                  cat: Table) -> tuple[list[int], dict[str, list[dict[str, float]]]]:
    """Measured catalog rows, and the fluxes of each in the input (``lr``) and in the SR of every model."""
    runner = model_catalog.CheckpointRunner()
    shapes = {key: column(cat, key) for key in SHAPE}
    measured: dict[str, list[dict[str, float]]] = {name: [] for name in ("lr", *items)}
    rows_out: list[int] = []
    started = time.monotonic()
    for t, entry in enumerate(entries):
        lr = np.asarray(rt.get_tile("nexus", entry.id, entry=entry).lr_e, np.float32)
        inside, xy_sr = tile_galaxies(entry, cat, lr.shape[:2])
        if not inside.size:
            continue
        rows = [{key: float(values[i]) for key, values in shapes.items()} for i in inside]
        target = float(np.median([r["fwhm"] for r in rows]))
        lr_sr = np.repeat(np.repeat(lr, 2, 0), 2, 1) / 4.0      # the input on the SR grid, flux kept
        measured["lr"] += fc.measure(lr_sr, xy_sr, rows, target, scale=2)
        members = _Members(runner, lr)
        for spec, item in items.items():
            sr = model_catalog.predict(item, lr, members)
            measured[spec] += fc.measure(sr, xy_sr, rows, target, scale=2)
        rows_out += [int(i) for i in inside]
        print(f"tile {t + 1}/{len(entries)} {entry.id}: {inside.size} galaxies "
              f"({len(rows_out)} total, {time.monotonic() - started:.0f} s)", flush=True)
    return rows_out, measured


def flux_tests() -> Iterator[tuple[str, str, str, str]]:
    """``(measurement, catalog flux, its error, band)`` of every comparison."""
    yield "kron_vis", "flux_detection_total", "fluxerr_detection_total", "vis"
    for b in fc.BANDS:
        for n in fc.APERTURE_MULTIPLES:
            yield f"ap{n}_{b}", f"flux_{b}_{n}fwhm_aper", f"fluxerr_{b}_{n}fwhm_aper", b


def compare(sub: Table, fluxes: Mapping[str, Mapping[str, np.ndarray]],
            vis_mag: np.ndarray) -> dict[str, Any]:
    """The aperture corrections and, per model and measurement, the pulls against the catalog."""
    conv = {band: uJy_to_electrons(1.0, Config.get_band(name))
            for band, name in zip(fc.BANDS, Config.LR_INPUT_BAND_NAMES, strict=True)}
    # Isolated: the input gives back the catalog's Kron flux, so MER masked
    # no neighbor (deblended sources lose their neighbors' pixels there).
    kron_c = column(sub, "flux_detection_total") * conv["vis"]
    kron_e = column(sub, "fluxerr_detection_total") * conv["vis"]
    isolated = np.abs(fluxes["lr"]["kron_vis"] - kron_c) <= ISOLATED_PULL * kron_e
    corrections: dict[str, float] = {}
    models: dict[str, dict[str, Any]] = {name: {} for name in fluxes}
    for key, flux, err, band in flux_tests():
        c, e = column(sub, flux) * conv[band], column(sub, err) * conv[band]
        c[~isolated] = np.nan
        bright = c >= 20 * e
        corr = 1.0 if key == "kron_vis" else fc.aperture_correction(fluxes["lr"][key][bright], c[bright])
        corrections[key] = round(corr, 4)
        for name, measured in fluxes.items():
            models[name][key] = fc.summarize(measured[key], fluxes["lr"][key], c, e, vis_mag, corr)
    return {"n_isolated": int(isolated.sum()), "corrections": corrections, "models": models}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True, help="comma list of model specs")
    p.add_argument("--catalogue", default="data/jwst_euclid_overlap/flux_conservation/mer_nexus.fits")
    p.add_argument("--out", default="data/jwst_euclid_overlap/flux_conservation/report.json")
    p.add_argument("--tiles", type=int, default=None, help="at most this many tiles")
    args = p.parse_args()
    items = {s.strip(): model_catalog.resolve_spec(s.strip()) for s in args.models.split(",") if s.strip()}
    for spec, item in items.items():
        if not item.available:
            raise SystemExit(f"{spec}: {item.reason}")
    cat = galaxies(fetch_catalogue(args.catalogue))
    entries = [e for e in rt.list_entries("nexus") if e.extras.get("jwst_file")][:args.tiles]
    rows, measured = measure_tiles(items, entries, cat)
    sub: Table = cat[rows]  # pyright: ignore[reportAssignmentType] - a list of rows selects a Table
    fluxes = {name: {key: np.array([m[key] for m in values], np.float64) for key, *_ in flux_tests()}
              for name, values in measured.items()}
    vis_mag = np.asarray(uJy_to_ab_mag(column(sub, "flux_detection_total")))
    result = compare(sub, fluxes, vis_mag)
    report = {"meta": {"field": "NEXUS deep tiles (Euclid Q1 EDF-N)", "n_tiles": len(entries),
                       "n_galaxies": len(rows), "catalogue": os.path.basename(args.catalogue),
                       "native_fwhm_arcsec": fc.NATIVE_FWHM_ARCSEC,
                       "matched_fwhm_arcsec_median": round(float(np.median(column(sub, "fwhm"))), 4),
                       "n_isolated": result["n_isolated"]},
              "corrections": result["corrections"], "models": result["models"]}
    with open(args.out + ".tmp", "w") as handle:
        json.dump(report, handle, indent=1)
    os.replace(args.out + ".tmp", args.out)
    arrays: dict[str, Any] = {"object_id": np.asarray(sub["object_id"]), "vis_mag": vis_mag}
    arrays |= {f"{name}:{key}": values for name, keys in fluxes.items() for key, values in keys.items()}
    np.savez_compressed(os.path.splitext(args.out)[0] + "_fluxes.npz", **arrays)
    for name in ("lr", *items):
        k = report["models"][name]["kron_vis"]
        print(f"{name}: Kron VIS pull {k['pull_median']:+.2f} ± {k['pull_mad']:.2f}σ, "
              f"SR/input {k['ratio_input_median']:.4f}, within 1σ {k['within_1sigma']:.0%}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
