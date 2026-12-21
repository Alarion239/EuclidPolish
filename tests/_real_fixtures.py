"""Synthetic real-data stores for the C9 tests (real tiles, experiments, sky
atlas): small FITS/NPY/JSON fixtures written under ``tmp_path`` and the
``Config`` paths pointed at them. Nothing here touches the network."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.jwst_fields import nexus_mosaics
from euclid_polish_lab.eval.real_tiles import listing, nexus, pairs, poster
from euclid_polish_lab.eval.stored_models import checkpoints, locations, model_specs
from euclid_polish_lab.io import disk
from euclid_polish_lab.web.helpers import jwst_euclid, sky_atlas

NEXUS_RA, NEXUS_DEC = 268.4625, 65.19917
#: The active members and the production model of :func:`stub_models`.
LABELS = ["01·psnr", "02·psnr", "03·psnr"]
PRODUCTION = "50·psnr"


def wcs_header(ra: float, dec: float, scale_arcsec: float, shape: tuple[int, int],
               *, bunit: str | None = None) -> fits.Header:
    """North-up TAN header whose grid centre is ``(ra, dec)``."""
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = ra, dec
    header["CRPIX1"], header["CRPIX2"] = (shape[1] + 1) / 2.0, (shape[0] + 1) / 2.0
    header["CD1_1"], header["CD1_2"] = -scale_arcsec / 3600.0, 0.0
    header["CD2_1"], header["CD2_2"] = 0.0, scale_arcsec / 3600.0
    if bunit:
        header["BUNIT"] = bunit
    return header


def scene(side: int, *, seed: int = 0, amplitude: float = 5.0e4) -> np.ndarray:
    """``(side, side, 4)`` electrons: background + noise + one Gaussian star."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((side, side), dtype=np.float64)
    star = amplitude * np.exp(-((xx - side / 2) ** 2 + (yy - side / 2) ** 2) / (2 * 2.0 ** 2))
    plane = 20.0 + rng.normal(0, 5.0, (side, side)) + star
    return np.repeat(plane[..., None], 4, axis=-1).astype(np.float32)


def tile_position(dx: float, dy: float, side: int = 40) -> tuple[float, float]:
    """Sky position ``(dx, dy)`` tile widths east/north of the first NEXUS tile."""
    step = side * 0.1 / 3600.0
    return (NEXUS_RA + dx * step / np.cos(np.radians(NEXUS_DEC)), NEXUS_DEC + dy * step)


def make_nexus_field(n_tiles: int = 2, side: int = 40, *,
                     offsets: list[tuple[int, int]] | None = None) -> str:
    """A NEXUS field manifest with ``n_tiles`` four-band LR tiles + JWST, laid
    along RA (or at ``offsets`` in tile widths)."""
    identifier = nexus_mosaics.nexus_field_id("F200W")
    root = nexus.nexus_field_root() / identifier
    (root / "tiles").mkdir(parents=True, exist_ok=True)
    tiles = []
    offsets = offsets or [(index, 0) for index in range(n_tiles)]
    for index, (dx, dy) in enumerate(offsets):
        ra, dec = tile_position(dx, dy, side)
        header = wcs_header(ra, dec, 0.1, (side, side), bunit="electron")
        lr = scene(side, seed=index)
        files = {}
        for band_index, band in enumerate(Config.LR_INPUT_BAND_NAMES):
            name = f"tiles/euclid_{band.lower()}_{index:04d}.fits"
            fits.PrimaryHDU(lr[..., band_index], header=header).writeto(root / name)
            files[band] = name
        fits.PrimaryHDU(np.moveaxis(lr, -1, 0), header=header).writeto(
            root / f"tiles/euclid_lr_vis_y_j_h_{index:04d}.fits")
        jwst_side = side * 10 // 3
        fits.PrimaryHDU(np.full((jwst_side, jwst_side), 0.5, np.float32),
                        header=wcs_header(ra, dec, 0.03, (jwst_side, jwst_side),
                                          bunit="MJy/sr")).writeto(
            root / f"tiles/jwst_{index:04d}.fits")
        tiles.append({
            "index": index, "source_index": index, "ra_deg": ra, "dec_deg": dec,
            "euclid_file": files["VIS"], "euclid_files": files,
            "lr_file": f"tiles/euclid_lr_vis_y_j_h_{index:04d}.fits",
            "jwst_file": f"tiles/jwst_{index:04d}.fits",
        })
    (root / "manifest.json").write_text(json.dumps({
        "field_id": identifier, "filter": "F200W", "count": len(tiles), "tiles": tiles,
    }), encoding="utf-8")
    return identifier


def make_pair(side: int = 30, *, identifier: str = "mast-102158584-jw01-30as") -> str:
    """A saved JWST × Euclid pair with its four-band LR input already built
    (``starfull_inference/euclid_lr_vis_y_j_h.fits``), so inference never
    downloads."""
    root = pairs.pair_root() / identifier
    (root / "starfull_inference").mkdir(parents=True, exist_ok=True)
    ra, dec = NEXUS_RA + 0.01, NEXUS_DEC
    header = wcs_header(ra, dec, 0.1, (side, side), bunit="electron")
    lr = scene(side, seed=11)
    fits.PrimaryHDU(lr[..., 0], header=header).writeto(root / "euclid_vis.fits")
    jwst_side = side * 10 // 3
    fits.PrimaryHDU(np.full((jwst_side, jwst_side), 0.5, np.float32),
                    header=wcs_header(ra, dec, 0.03, (jwst_side, jwst_side),
                                      bunit="MJy/sr")).writeto(root / "jwst_native.fits")
    for name in ("euclid_vis.png", "jwst_native.png"):
        (root / name).write_bytes(b"png")
    fits.PrimaryHDU(np.moveaxis(lr, -1, 0), header=header).writeto(
        root / "starfull_inference" / "euclid_lr_vis_y_j_h.fits")
    (root / "manifest.json").write_text(json.dumps({
        "version": 3, "field_id": identifier, "target_name": "Test pair",
        "ra_deg": ra, "dec_deg": dec, "size_arcsec": side * 0.1,
        "jwst_filters": "F200W",
        "jwst_bands": [{"key": "jwst0", "filter": "F200W", "file": "jwst_native.fits"}],
        "files": {"euclid": "euclid_vis.fits", "jwst_native": "jwst_native.fits",
                  "euclid_png": "euclid_vis.png", "jwst_png": "jwst_native.png"},
        "lr_input": {"file": "starfull_inference/euclid_lr_vis_y_j_h.fits"},
    }), encoding="utf-8")
    return identifier


def make_eval_store(side: int = 20) -> str:
    root = Path(Config.EVAL_RESULTS_DIR)
    sub = "102158584_OBJ1"
    (root / sub).mkdir(parents=True, exist_ok=True)
    ra, dec = 268.30, 65.10
    fits.PrimaryHDU(np.moveaxis(scene(side, seed=7), -1, 0),
                    header=wcs_header(ra, dec, 0.1, (side, side), bunit="electron")).writeto(
        root / sub / "original_stack.fits")
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "id", "ra", "dec", "grade", "ok", "error", "out_subdir", "flux_ratio_sr_over_lr"])
        writer.writeheader()
        writer.writerow({"id": "OBJ1", "ra": ra, "dec": dec, "grade": "A", "ok": "True",
                         "error": "", "out_subdir": sub, "flux_ratio_sr_over_lr": "0.7"})
        writer.writerow({"id": "SYN", "ra": "", "dec": "", "grade": "syn", "ok": "True",
                         "error": "", "out_subdir": "syn_0", "flux_ratio_sr_over_lr": ""})
    return sub


def make_poster(directory: Path, side: int = 32, *, run: str | None = None) -> Path:
    """The poster target's LR file (``<target>_lr.fits``); with ``run``, the
    poster script's results FITS of that run instead (LR + its SR)."""
    directory.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header["RA"], primary.header["DEC"] = 273.2308875, 68.3636556
    primary.header["PIXSCALE"] = 0.1
    lr = scene(side, seed=3)
    hdus = [primary]
    for index, band in enumerate(Config.LR_INPUT_BAND_NAMES):
        hdus.append(fits.ImageHDU(lr[..., index], name=f"LR_{band}"))
    if run is not None:
        primary.header["COMB_KIND"] = "raw_incremental_minmeanmax_rbf"
        primary.header["N_MEMBER"] = 20
        for index, band in enumerate(Config.LR_INPUT_BAND_NAMES):
            hdus.append(fits.ImageHDU(np.kron(lr[..., index], np.ones((2, 2))) / 4.0,
                                      name=f"SR_{band}"))
    name = "target_181255_test" + (f"_{run}_results" if run is not None else "_lr")
    path = directory / f"{name}.fits"
    fits.HDUList(hdus).writeto(path)
    return path


def make_real_field(side: int = 32, grid: int = 2) -> str:
    field_id = "ra0267.42290_decp064.88730"
    root = Path(Config.EUCLID_INFERENCE_DIR) / "real_fields" / field_id
    (root / "cubes").mkdir(parents=True, exist_ok=True)
    size = side * grid
    fits.PrimaryHDU(np.zeros((4, size, size), np.float32),
                    header=wcs_header(267.4229, 64.8873, 0.1, (size, size))).writeto(
        root / "original_stack.fits")
    for index in range(grid * grid):
        np.save(root / "cubes" / f"lr_{index:03d}.npy", scene(side, seed=index))
    (root / "manifest.json").write_text(json.dumps({
        "field_id": field_id, "ra": 267.4229, "dec": 64.8873, "count": grid * grid,
        "tile_size": side, "grid_side": grid, "field_size": size,
        "member_labels": ["145·psnr"], "combiner_kinds": [],
    }), encoding="utf-8")
    return field_id


def point_store(tmp_path: Path, monkeypatch) -> dict:
    """Point every real-data ``Config`` path at ``tmp_path`` and reset caches."""
    data = tmp_path / "data"
    monkeypatch.setattr(Config, "DATA_DIR", str(data))
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(data / "euclid_inference"))
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(data / "eval_results"))
    monkeypatch.setattr(Config, "EVAL_CATALOG_DIR", str(data / "eval_catalogs"))
    monkeypatch.setattr(Config, "EUCLID_SKY_DIR", str(data / "euclid_sky"))
    monkeypatch.setattr(Config, "EUCLID_PSF_DIR", str(data / "euclid_psf"))
    monkeypatch.setattr(poster, "poster_root", lambda: tmp_path / "poster")
    monkeypatch.setattr(sky_atlas, "stars_path", lambda: None)
    monkeypatch.setattr(sky_atlas, "cached_psf_clusters_json", lambda: None)
    # Disk-space guards must not depend on the machine running the tests.
    monkeypatch.setattr(disk, "free_bytes", lambda _path: 10 ** 15)
    listing.invalidate()
    sky_atlas.invalidate()
    nexus.TILE_POLYGONS.clear()
    return {"data": data, "poster": tmp_path / "poster"}


#: A universal model's recipe (learned output knee, depth 16) — ``origin.json``.
UNIVERSAL_ORIGIN = {
    "num_res_blocks": 16, "target_steps": 1_000_000, "batch_size": 4, "crops_per_field": 8,
    "asinh_knees": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    "learned_output_knee": {"init_e": 10.0, "min_e": 0.1, "max_e": 1000.0},
    "jit_compile": True, "mixed_precision": True, "starless": False,
}


def write_universal_member(ensemble: Path, label: str, *, hours: float = 2.0,
                           steps: int = 2000) -> Path:
    """A universal model's dir ``<ensemble>/member_<N>``: its checkpoint, its ``origin.json``
    and a ``training_log.csv`` of two 1000-step rows summing to ``hours``."""
    directory = ensemble / ensemble_registry.member_name(label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "checkpoint").write_text('model_checkpoint_path: "ckpt-5"\n', encoding="utf-8")
    (directory / "ckpt-5.index").write_bytes(b"idx")
    (directory / "origin.json").write_text(json.dumps(UNIVERSAL_ORIGIN), encoding="utf-8")
    half = hours * 3600.0 / 2
    (directory / "training_log.csv").write_text(
        "step,wall_time,loss,duration_s,is_baseline\n"
        f"{steps - 1000},1.0,0.5,{half},\n{steps},2.0,0.4,{half},\n", encoding="utf-8")
    return directory


def stub_models(tmp_path: Path, monkeypatch, *, universal: tuple[str, ...] = ()) -> dict:
    """Three fake active members, and the registered universal model
    :data:`PRODUCTION` that is production; plus a pulled universal model per
    ``universal`` label, each checkpointed and with its recipe. They live in a
    fresh ``tmp_path`` dir, so nothing reads the real checkpoints or registry."""
    ensemble = tmp_path / "models" / "ensemble"
    registered = [PRODUCTION, *universal]
    fingerprints = {label: f"ckpt-{i}:10:100" for i, label in enumerate(LABELS)}
    for label in registered:
        ensemble_registry.add_universal_entry(str(ensemble), label.split("·")[0])
        write_universal_member(ensemble, label)
        fingerprints[label] = f"ckpt-{label.split('·')[0]}:10:100"
    ensemble_registry.set_production(str(ensemble), PRODUCTION.split("·")[0])
    monkeypatch.setattr(locations, "ensemble_dir", lambda: str(ensemble))
    monkeypatch.setattr(checkpoints, "active_member_labels", lambda: list(LABELS))
    monkeypatch.setattr(checkpoints, "registered_universal_labels", lambda: list(registered))
    monkeypatch.setattr(checkpoints, "member_fingerprints",
                        lambda labels: {label: fingerprints.get(label) for label in labels})
    return {"fingerprints": fingerprints, "ensemble": ensemble, "universal": registered}


def save_combination(source: str, identifier: str, spec: str, value: float = 3.0,
                     side: int = 80) -> np.ndarray:
    """A stored SR of several networks combined (``mean``, ``rbf``, ``gate:<name>``), with the files
    and the sidecar keys of the time when such models ran; returns its ``(side, side, 4)`` cube."""
    directory = locations.output_dir(source, identifier)
    directory.mkdir(parents=True, exist_ok=True)
    slug = spec.replace(":", "-")
    cube = np.full((side, side, 4), value, np.float32)
    fits.PrimaryHDU(np.moveaxis(cube, -1, 0),
                    header=wcs_header(NEXUS_RA, NEXUS_DEC, 0.05, (side, side), bunit="electron")).writeto(
        directory / f"{slug}.fits")
    (directory / f"{slug}.json").write_text(json.dumps({
        "spec": spec, "slug": slug, "kind": spec.split(":")[0], "label": f"Saved {spec}", "fingerprint": "old",
        "member_labels": LABELS, "member_fingerprints": ["a", "b", "c"], "combiner_kind": "spatial_gate",
        "combiner_fingerprint": "c0", "lr_sha": "x", "shape": [side, side, 4], "file": f"{slug}.fits",
        "created": "2026-09-30T00:00:00+00:00", "source": source, "id": identifier}), encoding="utf-8")
    return cube


class StubRunner:
    """Member ``k`` predicts the flux-conserving 2× upsample × ``k``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def predict(self, lr, label):
        self.calls.append(label)
        k = float(label.split("·")[0])
        return (np.kron(np.asarray(lr, np.float32), np.ones((2, 2, 1))) / 4.0 * k).astype(np.float32)


def fake_cutout_writer(calls: list | None = None, *, magzero=None, nisp_scale: float = 0.3,
                       pad: int = 1):
    """A ``fetch_q1_cutout`` stand-in writing an archive-like ADU/s cutout
    (CD TAN grid centred on the request, side rounded up by ``pad`` like the
    service; NISP at ``nisp_scale`` ″/px — 0.1 for MER-grid mosaics)."""
    zeropoints = magzero or {"VIS": 24.6, "Y_E": 29.8, "J_E": 30.0, "H_E": 29.9}

    def fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels, **_kwargs):
        if calls is not None:
            calls.append(band_name)
        scale = 0.1 if band_name == "VIS" else nisp_scale
        side = int(round(cutout_size_vis_pixels * 0.1 / scale)) + pad
        header = wcs_header(ra, dec, scale, (side, side))
        header["MAGZERO"] = zeropoints[band_name]
        header["BUNIT"] = "ADU/s"
        fits.PrimaryHDU(np.ones((side, side), np.float32), header=header).writeto(
            output_file, overwrite=True)
        return True, None

    return fetch


def served_wcs(header_json: str) -> WCS:
    return WCS(fits.Header(json.loads(header_json)))
