"""Reconstruction of one sky position: download the Euclid cutouts, run the model, write the outputs."""
from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.catalog.downloader import fetch_cutout_at
from euclid_polish.config import Config
from euclid_polish.eval.disagreement import remove_model_outputs, write_disagreement_cubes
from euclid_polish.eval.ensemble_infer import sr_from_model
from euclid_polish.eval.sr_provenance import write_sr_provenance
from euclid_polish.image.euclid import read_euclid_cutouts
from euclid_polish.image.wcs import FitsWCS, angular_separation_arcsec
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish.training.inference import (
    plot_reconstruction,
    scaled_wcs_header,
)

#: The cutout service rounds a request to whole pixels, so a served cutout can be
#: a pixel or two off the requested side and its center off by under a pixel.
_SIZE_TOLERANCE_PX = 2
_CENTER_TOLERANCE_ARCSEC = 0.15

#: Two requests for the same catalog position agree to the last digits.
_REQUEST_TOLERANCE_ARCSEC = 0.01


def _request_path(cutout_path: str) -> str:
    """The sidecar that records which request a cached band cutout answers."""
    return os.path.splitext(cutout_path)[0] + ".request.json"


def _write_request(cutout_path: str, ra: float, dec: float, size: int) -> None:
    with open(_request_path(cutout_path), "w") as handle:
        json.dump({"ra": float(ra), "dec": float(dec),
                   "cutout_size_vis_pixels": int(size)}, handle)


def _cutout_covers_request(cutout_path: str, ra: float, dec: float, size: int) -> bool:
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
            and max(abs(width - size), abs(height - size)) <= _SIZE_TOLERANCE_PX
            and angular_separation_arcsec(ra, dec, *center) <= _CENTER_TOLERANCE_ARCSEC)


def _cached_cutout_matches(cutout_path: str, ra: float, dec: float, size: int) -> bool:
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
        return _cutout_covers_request(cutout_path, ra, dec, size)
    return (asked_size == int(size)
            and angular_separation_arcsec(ra, dec, asked_ra, asked_dec) <= _REQUEST_TOLERANCE_ARCSEC)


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
    There is no forward-model residual for real cutouts (see the NOTE in the
    body); the metrics are a VIS flux-conservation check.

    ``out_dir`` is created if absent. A band cutout already in it is reused only
    when it answers the same position and size (``<band>.request.json``, or the
    shape and WCS center of a cutout without that sidecar); otherwise it is
    downloaded again. The disagreement cubes and the model record of an earlier
    SR are removed before the new one is written. ``progress`` is an optional
    ``(done, total, label)`` callback (e.g. wrapping a job's ``cap.tick``).

    Returns a dict with the output paths, per-band info, and the
    flux-conservation metrics (Σ SR_VIS vs Σ LR_VIS).
    """
    scale = Config.DEFAULT_REBIN_FACTOR
    band_names = Config.LR_INPUT_BAND_NAMES
    total = len(band_names) + 3
    os.makedirs(out_dir, exist_ok=True)

    def _tick(done: int, label: str) -> None:
        if progress is not None:
            progress(done, total, label)

    files: dict[str, str] = {}
    for k, band_name in enumerate(band_names):
        _tick(k, f"loading {band_name} cutout")
        outf = files[band_name] = os.path.join(out_dir, f"{band_name}.fits")
        if _cached_cutout_matches(outf, ra, dec, cutout_size_vis_pixels):
            print(f"  {band_name}: reusing cached cutout → {outf}")
        else:
            _tick(k, f"downloading {band_name} cutout")
            # The old sidecar must not vouch for a file the download replaces.
            with contextlib.suppress(FileNotFoundError):
                os.remove(_request_path(outf))
            ok, err = fetch_cutout_at(
                ra=ra, dec=dec, band_name=band_name, output_file=outf,
                cutout_size_vis_pixels=cutout_size_vis_pixels,
            )
            if not ok:
                raise RuntimeError(f"{band_name}: {err}")
            _write_request(outf, ra, dec, cutout_size_vis_pixels)

    # ADU/s to electrons with each file's own MAGZERO, as the model was trained.
    image = read_euclid_cutouts(files, bands=band_names, pixel_scale_arcsec=Config.VIS_PIXEL_SCALE_ARCSEC)
    lr_cube = image.data                                     # (H, W, 4)
    vis_header = fits.getheader(files["VIS"])
    bands_info: dict[str, dict[str, Any]] = {}
    for k, band_name in enumerate(band_names):
        plane = np.ascontiguousarray(lr_cube[..., k])
        magzero = image.metadata["magzero"][band_name]
        adu_to_e = adu_per_s_to_electrons_factor(magzero, Config.get_band(band_name))
        bands_info[band_name] = {
            "shape":      plane.shape,
            "magzero":    magzero,
            "adu_to_e":   adu_to_e,
            "pix_mean":   float(np.mean(plane)),
            "pix_std":    float(np.std(plane)),
            "fits_path":  files[band_name],
        }
        print(f"  {band_name}: shape={plane.shape}, MAGZERO={magzero:.3f}, "
              f"ADU/s→e⁻ factor={adu_to_e:.1f}")

    _tick(len(band_names), "running model")
    _, sr_data, members = sr_from_model(model, lr_cube)
    lr_vis = lr_cube[..., 0]

    # ESA cutout headers carry an EXTNAME that's invalid on a PrimaryHDU;
    # strip it (and let silentfix handle the rest) so the writes don't
    # trip FITS verification.
    def _clean_hdr(hdr):
        h = hdr.copy()
        for kbad in ("EXTNAME", "XTENSION"):
            if kbad in h:
                del h[kbad]
        return h

    # Stacked 4-band original (electrons): one image plane per band in
    # LR_INPUT_BAND_NAMES order (band 0 = VIS), carrying the VIS WCS so it
    # overlays the SR on-sky.
    stack = np.moveaxis(lr_cube, -1, 0).astype(np.float32)   # (4, H, W)
    stack_hdr = _clean_hdr(vis_header)
    stack_hdr["OBJECT"] = "Euclid LR stack (electrons)"
    stack_hdr["BUNIT"]  = "electron"
    stack_hdr["BANDS"]  = (",".join(band_names), "NAXIS3 plane order")
    stack_path = os.path.join(out_dir, "original_stack.fits")
    fits.PrimaryHDU(stack, header=stack_hdr).writeto(
        stack_path, overwrite=True, output_verify="silentfix")
    print(f"  ✓ saved stacked original → {stack_path}")

    # NOTE: there is deliberately NO forward-model self-consistency residual
    # for real cutouts. That comparison would push SR back through *our*
    # committed VIS PSF, but the true Euclid PSF is position-dependent and
    # unknown at an arbitrary (RA, Dec) — so a "predicted LR" and its residual
    # measure the PSF mismatch, not the reconstruction, and are misleading.
    # The pixel-level check that survives an unknown PSF is flux conservation
    # (total counts are invariant under a *normalised* PSF), computed below.
    _tick(len(band_names) + 1, "rendering")

    # Save SR with the 2× magnified VIS WCS so it overlays the stacked
    # original on-sky (0.05″/pix vs 0.10″/pix). A 4-band SR cube is
    # written one plane per band (NAXIS3), same convention as the
    # original_stack file.
    sr_fits_path = os.path.join(out_dir, "SR.fits")
    sr_hdr = _clean_hdr(scaled_wcs_header(vis_header, scale))
    sr_arr = np.asarray(sr_data, dtype=np.float32)
    sr_is_cube = sr_arr.ndim == 3
    if sr_is_cube:
        sr_arr = np.ascontiguousarray(np.moveaxis(sr_arr, -1, 0))
    sr_hdu = fits.PrimaryHDU(sr_arr, header=sr_hdr)
    sr_hdu.header["OBJECT"]   = ("Euclid SR (WDSR, 4-band)" if sr_is_cube
                                 else "Euclid SR (WDSR VIS)")
    if sr_is_cube:
        sr_hdu.header["BANDS"] = (",".join(band_names),
                                  "NAXIS3 plane order (band 0 = VIS)")
    sr_hdu.header["BUNIT"]    = "electron"
    sr_hdu.header["RA"]       = (float(ra),  "Input RA (deg)")
    sr_hdu.header["DEC"]      = (float(dec), "Input Dec (deg)")
    sr_hdu.header["CSIZE"]    = (int(cutout_size_vis_pixels),
                                 "Input VIS cutout size (px)")
    sr_hdu.header["CKPT"]     = (str(checkpoint_dir)[:60], "Checkpoint dir")
    sr_hdu.header["ASINH"]    = (float(asinh_scale or Config.STRETCH_SCALE_E),
                                 "asinh stretch knee used for plot")
    # Provenance: stamp the SR with its model lineage (best-effort, before write).
    try:
        write_sr_provenance(
            sr_hdu.header, checkpoint_dir=str(checkpoint_dir),
            sr_fits_path=sr_fits_path,
            descriptors={"ra": float(ra), "dec": float(dec),
                         "cutout_size": int(cutout_size_vis_pixels),
                         "bands": ",".join(band_names)},
        )
    except Exception as exc:
        print(f"  [provenance] SR.fits not stamped: {exc}")
    remove_model_outputs(out_dir)
    sr_hdu.writeto(sr_fits_path, overwrite=True, output_verify="silentfix")
    print(f"  ✓ saved SR  → {sr_fits_path}")
    # Ensemble disagreement cubes (full-field; enforce_object_sizes center-crops
    # them alongside SR so they stay pixel-aligned) over the members that ran
    # (a pruned production gate runs only the members it reads). No-op for a
    # single model.
    if members is not None:
        labels = list(getattr(model, "member_labels", []) or [])
        run = list(getattr(model, "run_labels", None) or labels)
        try:
            write_disagreement_cubes(
                out_dir, members, member_labels=labels,
                disagreement_members=run if len(run) == len(members) else None)
            print("  ✓ saved disagreement cubes (std + pca)")
        except Exception as exc:  # noqa: BLE001 — never kill a run over the movie
            print(f"  [disagreement] cubes not written: {exc}")

    # TWO colored LR → SR renders — the same figure once per color regime:
    # "eye" (physical blackbody-T colors, absolute) and "solar"
    # (solar-balanced adaptive windows).
    png_paths: list[str] = []
    if render:
        for regime, mode in (("eye", "eye"), ("solar", "calibrated")):
            out_path = os.path.join(out_dir, f"{regime}.png")
            plot_reconstruction(lr_vis, sr_data, hr_data=None,
                                output_path=out_path, lr_cube=lr_cube,
                                asinh_scale=asinh_scale,
                                show_all_bands=show_all_bands,
                                rgb_mode=mode)
            png_paths.append(out_path)
            print(f"  ✓ {out_path}")
    _tick(total, "saved outputs")

    # Flux conservation — the one pixel-level sanity check that doesn't depend
    # on the (unknown, position-dependent) true PSF: a normalised PSF + sum-
    # rebin conserves total counts, so Σ(forward(SR)) ≡ Σ(SR). We therefore
    # compare Σ(SR_VIS) to Σ(LR_VIS) directly — ratio ≈ 1 means the
    # deconvolution neither invented nor destroyed flux.
    _sr = np.asarray(sr_data)
    sr_vis = _sr[..., 0] if _sr.ndim == 3 else _sr
    lr_sum = float(np.sum(lr_vis))
    sr_sum = float(np.sum(sr_vis))
    metrics = {
        "lr_total_e":            lr_sum,
        "sr_total_e":            sr_sum,
        "flux_ratio_sr_over_lr": (sr_sum / lr_sum) if lr_sum != 0 else None,
    }

    return {
        "out_dir":      out_dir,
        "png_paths":    png_paths,
        "sr_fits_path": sr_fits_path,
        "stack_fits_path": stack_path,
        "ra":           float(ra),
        "dec":          float(dec),
        "cutout_size":  int(cutout_size_vis_pixels),
        "bands":        bands_info,
        "metrics":      metrics,
    }
