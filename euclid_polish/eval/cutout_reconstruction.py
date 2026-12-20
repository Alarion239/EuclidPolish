"""Reconstruction of one sky position: download the Euclid cutouts, run the model, write the outputs."""
from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.catalog.downloader import fetch_cutout_at
from euclid_polish.config import Config
from euclid_polish.eval.disagreement import remove_model_outputs, write_disagreement_cubes
from euclid_polish.eval.ensemble_infer import sr_from_model
from euclid_polish.eval.sr_provenance import write_sr_provenance
from euclid_polish.image import Image
from euclid_polish.image.euclid import read_euclid_cutouts
from euclid_polish.image.wcs import FitsWCS, angular_separation_arcsec, scaled_wcs_header
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish.visualization.reconstruction import plot_reconstruction

#: The cutout service rounds a request to whole pixels, so a served cutout can be
#: a pixel or two off the requested side and its center off by under a pixel.
_SIZE_TOLERANCE_PX = 2
_CENTER_TOLERANCE_ARCSEC = 0.15

#: Two requests for the same catalog position agree to the last digits.
_REQUEST_TOLERANCE_ARCSEC = 0.01

#: The color regimes of the rendered figure: file name -> ``rgb_mode``. "eye" shows physical blackbody
#: colors on an absolute scale, "solar" solar-balanced adaptive windows.
_RENDERS = {"eye": "eye", "solar": "calibrated"}


def _request_path(cutout_path: str) -> str:
    """The sidecar that records which request a cached band cutout answers."""
    return os.path.splitext(cutout_path)[0] + ".request.json"


@dataclass(frozen=True)
class CutoutRequest:
    """A sky position [deg] and the side of the cutout [VIS pixels]."""

    ra: float
    dec: float
    size: int

    def record(self, cutout_path: str) -> None:
        """Write the sidecar that ties the cutout to this request."""
        with open(_request_path(cutout_path), "w") as handle:
            json.dump({"ra": float(self.ra), "dec": float(self.dec),
                       "cutout_size_vis_pixels": int(self.size)}, handle)

    def is_answered_by(self, cutout_path: str) -> bool:
        """Whether a cached band cutout answers this position and size.

        The request sidecar decides when there is one; a cutout without a sidecar
        is judged by its own header.
        """
        if not (os.path.isfile(cutout_path) and os.path.getsize(cutout_path) > 0):
            return False
        try:
            with open(_request_path(cutout_path)) as handle:
                request = json.load(handle)
            asked_ra, asked_dec = float(request["ra"]), float(request["dec"])
            asked_size = int(request["cutout_size_vis_pixels"])
        except (OSError, ValueError, KeyError, TypeError):
            return self._is_covered_by(cutout_path)
        return (asked_size == int(self.size) and angular_separation_arcsec(
            self.ra, self.dec, asked_ra, asked_dec) <= _REQUEST_TOLERANCE_ARCSEC)

    def _is_covered_by(self, cutout_path: str) -> bool:
        """Whether the cutout's own shape and WCS center match the request.

        A file without a celestial WCS cannot be checked and does not match.
        """
        try:
            header = fits.getheader(cutout_path)
            width, height = int(header["NAXIS1"]), int(header["NAXIS2"])
            center = FitsWCS.from_header(header).center((height, width))
        except (OSError, KeyError, ValueError):
            return False
        return (center is not None
                and max(abs(width - self.size), abs(height - self.size)) <= _SIZE_TOLERANCE_PX
                and angular_separation_arcsec(self.ra, self.dec, *center) <= _CENTER_TOLERANCE_ARCSEC)


def _fetch_band(request: CutoutRequest, band_name: str, path: str) -> None:
    """Download one band cutout to ``path`` with its request sidecar."""
    # The old sidecar must not vouch for a file the download replaces.
    with contextlib.suppress(FileNotFoundError):
        os.remove(_request_path(path))
    ok, err = fetch_cutout_at(ra=request.ra, dec=request.dec, band_name=band_name, output_file=path,
                              cutout_size_vis_pixels=request.size)
    if not ok:
        raise RuntimeError(f"{band_name}: {err}")
    request.record(path)


def _band_cutouts(request: CutoutRequest, out_dir: str, tick: Callable[[int, str], None]) -> dict[str, str]:
    """``{band: path}`` in ``out_dir``; a cutout that does not answer ``request`` is downloaded."""
    files: dict[str, str] = {}
    for k, band_name in enumerate(Config.LR_INPUT_BAND_NAMES):
        tick(k, f"loading {band_name} cutout")
        path = files[band_name] = os.path.join(out_dir, f"{band_name}.fits")
        if request.is_answered_by(path):
            print(f"  {band_name}: reusing cached cutout → {path}")
        else:
            tick(k, f"downloading {band_name} cutout")
            _fetch_band(request, band_name, path)
    return files


def _describe_bands(image: Image, files: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Shape, calibration and pixel statistics of every band plane, also printed."""
    described: dict[str, dict[str, Any]] = {}
    for k, (band_name, path) in enumerate(files.items()):
        plane = np.ascontiguousarray(image.data[..., k])
        magzero = image.metadata["magzero"][band_name]
        adu_to_e = adu_per_s_to_electrons_factor(magzero, Config.get_band(band_name))
        described[band_name] = {
            "shape":      plane.shape,
            "magzero":    magzero,
            "adu_to_e":   adu_to_e,
            "pix_mean":   float(np.mean(plane)),
            "pix_std":    float(np.std(plane)),
            "fits_path":  path,
        }
        print(f"  {band_name}: shape={plane.shape}, MAGZERO={magzero:.3f}, "
              f"ADU/s→e⁻ factor={adu_to_e:.1f}")
    return described


def _primary_header(header: fits.Header) -> fits.Header:
    """A copy of an archive header without the cards that are invalid on a ``PrimaryHDU``."""
    clean = header.copy()
    for card in ("EXTNAME", "XTENSION"):
        if card in clean:
            del clean[card]
    return clean


def _write_stack(lr_cube: np.ndarray, vis_header: fits.Header, out_dir: str) -> str:
    """Write the four bands [e⁻] as one file, one plane per band, with the VIS WCS to overlay the SR."""
    header = _primary_header(vis_header)
    header["OBJECT"] = "Euclid LR stack (electrons)"
    header["BUNIT"]  = "electron"
    header["BANDS"]  = (",".join(Config.LR_INPUT_BAND_NAMES), "NAXIS3 plane order")
    path = os.path.join(out_dir, "original_stack.fits")
    fits.PrimaryHDU(np.moveaxis(lr_cube, -1, 0).astype(np.float32), header=header).writeto(
        path, overwrite=True, output_verify="silentfix")
    print(f"  ✓ saved stacked original → {path}")
    return path


def _sr_hdu(sr: np.ndarray, vis_header: fits.Header, request: CutoutRequest, *,
            checkpoint_dir: str, knee_e: float) -> fits.PrimaryHDU:
    """The SR [e⁻], one plane per band, with the VIS WCS on the finer grid so that it overlays the stack."""
    planes = np.asarray(sr, dtype=np.float32)
    is_cube = planes.ndim == 3
    if is_cube:
        planes = np.ascontiguousarray(np.moveaxis(planes, -1, 0))
    hdu = fits.PrimaryHDU(
        planes, header=_primary_header(scaled_wcs_header(vis_header, Config.DEFAULT_REBIN_FACTOR)))
    hdu.header["OBJECT"] = "Euclid SR (WDSR, 4-band)" if is_cube else "Euclid SR (WDSR VIS)"
    if is_cube:
        hdu.header["BANDS"] = (",".join(Config.LR_INPUT_BAND_NAMES), "NAXIS3 plane order (band 0 = VIS)")
    hdu.header["BUNIT"] = "electron"
    hdu.header["RA"]    = (float(request.ra),  "Input RA (deg)")
    hdu.header["DEC"]   = (float(request.dec), "Input Dec (deg)")
    hdu.header["CSIZE"] = (int(request.size), "Input VIS cutout size (px)")
    hdu.header["CKPT"]  = (checkpoint_dir[:60], "Checkpoint dir")
    hdu.header["ASINH"] = (knee_e, "asinh stretch knee used for plot")
    return hdu


def _write_sr(hdu: fits.PrimaryHDU, request: CutoutRequest, out_dir: str, *, checkpoint_dir: str) -> str:
    """Write ``SR.fits`` with its provenance and remove what an earlier model left about its own SR."""
    path = os.path.join(out_dir, "SR.fits")
    try:
        write_sr_provenance(
            hdu.header, checkpoint_dir=checkpoint_dir, sr_fits_path=path,
            descriptors={"ra": float(request.ra), "dec": float(request.dec),
                         "cutout_size": int(request.size),
                         "bands": ",".join(Config.LR_INPUT_BAND_NAMES)})
    except Exception as exc:  # noqa: BLE001 - an SR without provenance is still an SR
        print(f"  [provenance] SR.fits not stamped: {exc}")
    remove_model_outputs(out_dir)
    hdu.writeto(path, overwrite=True, output_verify="silentfix")
    print(f"  ✓ saved SR  → {path}")
    return path


def _write_disagreement(model: Any, members: np.ndarray, out_dir: str) -> None:
    """Write the disagreement cubes of the members that ran.

    They cover the full field: ``enforce_object_sizes`` crops them with the SR, so they stay aligned.
    A pruned production gate runs only the members it reads.
    """
    labels = list(getattr(model, "member_labels", []) or [])
    run = list(getattr(model, "run_labels", None) or labels)
    try:
        write_disagreement_cubes(
            out_dir, members, member_labels=labels,
            disagreement_members=run if len(run) == len(members) else None)
        print("  ✓ saved disagreement cubes (std + pca)")
    except Exception as exc:  # noqa: BLE001 — never kill a run over the movie
        print(f"  [disagreement] cubes not written: {exc}")


def _flux_conservation(lr_cube: np.ndarray, sr: np.ndarray) -> dict[str, float | None]:
    """Total VIS counts of the cutout and of its SR, and their ratio.

    There is no forward-model residual for real cutouts. It would push the SR through the committed
    VIS PSF, but the true PSF depends on the position and is unknown, so the residual would measure the
    PSF mismatch. Total counts do not change under any normalized PSF: a ratio near 1 means that the
    deconvolution neither invented nor destroyed flux.
    """
    sr = np.asarray(sr)
    lr_sum = float(np.sum(lr_cube[..., 0]))
    sr_sum = float(np.sum(sr[..., 0] if sr.ndim == 3 else sr))
    return {"lr_total_e": lr_sum, "sr_total_e": sr_sum,
            "flux_ratio_sr_over_lr": (sr_sum / lr_sum) if lr_sum != 0 else None}


def _render(lr_cube: np.ndarray, sr: np.ndarray, out_dir: str, *,
            asinh_scale: float | None, show_all_bands: bool) -> list[str]:
    """Draw the LR → SR figure once per color regime."""
    paths: list[str] = []
    for name, rgb_mode in _RENDERS.items():
        path = os.path.join(out_dir, f"{name}.png")
        plot_reconstruction(lr_cube[..., 0], sr, hr_data=None, output_path=path, lr_cube=lr_cube,
                            asinh_scale=asinh_scale, show_all_bands=show_all_bands, rgb_mode=rgb_mode)
        paths.append(path)
        print(f"  ✓ {path}")
    return paths


def reconstruct_cutout_at(
    model,
    ra: float,
    dec: float,
    cutout_size_vis_pixels: int,
    out_dir: str,
    *,
    asinh_scale: float | None = None,
    show_all_bands: bool = False,
    checkpoint_dir: str = "",
    render: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Fetch a 4-band real Euclid cutout at ``(ra, dec)``, run SR, write outputs.

    This is the per-object body of the batch catalog evaluator
    (``eval/catalog_runner.py``). It fetches each band, converts the
    archive's ADU s⁻¹ to electrons-over-the-stack via the per-band ``MAGZERO``
    (so the model sees the same scale it trained on; a band whose header has
    no finite ``MAGZERO``, or that does not share the pixel grid of the others,
    raises ``ValueError``), stacks to ``(H, W, 4)``,
    runs the ensemble (``sr_from_model``), and writes ``original_stack.fits``
    + ``SR.fits`` (plus the disagreement cubes when more than one member ran
    and, when ``render``, ``eye.png`` + ``solar.png``) into ``out_dir``.
    There is no forward-model residual for real cutouts (see
    :func:`_flux_conservation`); the metrics are a VIS flux-conservation check.

    ``out_dir`` is created if absent. A band cutout already in it is reused only
    when it answers the same position and size (``<band>.request.json``, or the
    shape and WCS center of a cutout without that sidecar); otherwise it is
    downloaded again. The disagreement cubes and the model record of an earlier
    SR are removed before the new one is written. ``progress`` is an optional
    ``(done, total, label)`` callback (e.g. wrapping a job's ``cap.tick``).

    Returns a dict with the output paths, per-band info, and the
    flux-conservation metrics (Σ SR_VIS vs Σ LR_VIS).
    """
    n_bands = len(Config.LR_INPUT_BAND_NAMES)
    total = n_bands + 3
    request = CutoutRequest(ra, dec, cutout_size_vis_pixels)
    os.makedirs(out_dir, exist_ok=True)

    def tick(done: int, label: str) -> None:
        if progress is not None:
            progress(done, total, label)

    files = _band_cutouts(request, out_dir, tick)
    # ADU/s to electrons with each file's own MAGZERO, as the model was trained.
    image = read_euclid_cutouts(files, bands=Config.LR_INPUT_BAND_NAMES,
                                pixel_scale_arcsec=Config.VIS_PIXEL_SCALE_ARCSEC)
    lr_cube = image.data                                     # (H, W, 4)
    bands = _describe_bands(image, files)

    tick(n_bands, "running model")
    _, sr, members = sr_from_model(model, lr_cube)
    vis_header = fits.getheader(files["VIS"])
    stack_path = _write_stack(lr_cube, vis_header, out_dir)
    tick(n_bands + 1, "rendering")
    hdu = _sr_hdu(sr, vis_header, request, checkpoint_dir=str(checkpoint_dir),
                  knee_e=float(asinh_scale or Config.STRETCH_SCALE_E))
    sr_path = _write_sr(hdu, request, out_dir, checkpoint_dir=str(checkpoint_dir))
    if members is not None:
        _write_disagreement(model, members, out_dir)
    png_paths = (_render(lr_cube, sr, out_dir, asinh_scale=asinh_scale, show_all_bands=show_all_bands)
                 if render else [])
    tick(total, "saved outputs")
    return {
        "out_dir":      out_dir,
        "png_paths":    png_paths,
        "sr_fits_path": sr_path,
        "stack_fits_path": stack_path,
        "ra":           float(ra),
        "dec":          float(dec),
        "cutout_size":  int(cutout_size_vis_pixels),
        "bands":        bands,
        "metrics":      _flux_conservation(lr_cube, sr),
    }
