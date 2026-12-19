#!/usr/bin/env python
"""Super-resolve one Euclid field, downloaded at a sky position or read from files.

Two FITS files are written to ``--out-dir``:

  * ``original_stack.fits`` - the observed bands at 0.10"/pix, in electrons, one
    image plane per band (VIS, Y_E, J_E, H_E; band 0 = VIS).
  * ``SR.fits`` - the super-resolved cube at 0.05"/pix in the same layout; its
    header names the model.

With ``--ra/--dec`` the four archive cutouts are downloaded first and kept as
``raw_<band>.fits``. With ``--files`` existing cutouts are used. Either way they
are archive images in ADU/s, converted to electrons with their MAGZERO.

The default model is the lab's production ensemble (``load_eval_ensemble``): the
spatial gate over the members it reads, or their plain mean when no current gate
loads. ``--model DIR`` runs one trained model folder instead.

Usage:
    python scripts/infer_euclid_cutout.py \
        --ra 267.4229 --dec 64.8873 --vis-pixels 1024 \
        --out-dir data/euclid_inference/local_cutout
    python scripts/infer_euclid_cutout.py --model path/to/model \
        --files VIS=vis.fits Y_E=y.fits J_E=j.fits H_E=h.fits --out-dir out
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from astropy.io import fits

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.catalog.downloader import fetch_cutout_at
from euclid_polish.config import Config
from euclid_polish.eval.ensemble_infer import load_eval_ensemble, sr_from_model
from euclid_polish.image import Image
from euclid_polish.image.euclid import read_euclid_cutouts
from euclid_polish.image.wcs import scaled_wcs_header
from euclid_polish.inference import load_model
from euclid_polish.photometry import adu_per_s_to_electrons_factor


def _ascii(value) -> str:
    """FITS header text must be ASCII (member labels carry a '·')."""
    return (str(value).replace("·", ".")
            .encode("ascii", "replace").decode("ascii"))


def _clean_header(header: fits.Header) -> fits.Header:
    """A copy without the cards that are invalid in a primary HDU."""
    header = header.copy()
    for key in ("EXTNAME", "XTENSION"):
        if key in header:
            del header[key]
    return header


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ra", type=float, default=None, help="ICRS RA (deg).")
    p.add_argument("--dec", type=float, default=None, help="ICRS Dec (deg).")
    p.add_argument("--files", nargs="+", default=None, metavar="BAND=PATH",
                   help="Archive cutouts in ADU/s to use instead of downloading, "
                        "e.g. VIS=vis.fits Y_E=y.fits J_E=j.fits H_E=h.fits.")
    p.add_argument("--vis-pixels", type=int, default=2048,
                   help="VIS cutout side in 0.10\"/pix pixels (default 2048).")
    p.add_argument("--model", default=None, metavar="DIR",
                   help="Folder of one trained model to run instead of the "
                        "production ensemble.")
    p.add_argument("--ensemble-dir", default=None,
                   help="Ensemble base dir (default: <ckpt parent>/ensemble). "
                        "The production gate picks the members it reads.")
    p.add_argument("--num-res-blocks", type=int,
                   default=Config.DEFAULT_NUM_RES_BLOCKS)
    p.add_argument("--out-dir",
                   default=os.path.join(Config.DATA_DIR,
                                        "euclid_inference", "adhoc"))
    args = p.parse_args(argv)
    if args.files is None:
        if args.ra is None or args.dec is None:
            p.error("give a position (--ra and --dec) or --files")
        return args
    if args.ra is not None or args.dec is not None:
        p.error("--files replaces --ra/--dec; give one or the other")
    files: dict[str, str] = {}
    for item in args.files:
        band, separator, path = item.partition("=")
        if not separator or not path or band not in Config.LR_INPUT_BAND_NAMES:
            p.error(f"--files expects BAND=PATH with BAND one of "
                    f"{', '.join(Config.LR_INPUT_BAND_NAMES)}; got {item!r}")
        files[band] = path
    args.files = files
    return args


def download_cutouts(args: argparse.Namespace) -> dict[str, str] | None:
    """Download one cutout per band; ``None`` (after printing why) if one fails."""
    print(f"position: RA={args.ra:.5f}  Dec={args.dec:+.5f}  "
          f"VIS size={args.vis_pixels} px")
    files = {}
    for band_name in Config.LR_INPUT_BAND_NAMES:
        # Always download: a raw file left by an earlier run into the same
        # folder may belong to another position.
        outf = os.path.join(args.out_dir, f"raw_{band_name}.fits")
        print(f"  {band_name}: downloading …")
        ok, err = fetch_cutout_at(
            ra=args.ra, dec=args.dec, band_name=band_name,
            output_file=outf, cutout_size_vis_pixels=args.vis_pixels,
        )
        if not ok:
            print(f"ERROR downloading {band_name}: {err}")
            return None
        files[band_name] = outf
    return files


def _run_ensemble(model, lr: Image) -> tuple[np.ndarray, dict]:
    """SR cube of the production ensemble, and the header cards naming it."""
    # Pixels without data enter the model as 0, as they do in training.
    cube = np.nan_to_num(lr.data, nan=0.0, posinf=0.0, neginf=0.0)
    _lr_vis, sr, _members = sr_from_model(model, cube)
    return np.asarray(sr, dtype=np.float32), {
        "OBJECT": "Euclid SR (WDSR, 4-band)",
        "BANDS": (",".join(lr.band_names), "NAXIS3 plane order (band 0 = VIS)"),
        "BUNIT": "electron",
        "MODEL": _ascii(model.label),    # no comment: labels run long
        # member_mean = the plain mean of the members
        "COMBINER": (model.combiner_kind or "member_mean", "production combiner"),
        "MEMBERS": (",".join(map(_ascii, model.member_labels)), "fitted member labels"),
        "RUNMEMB": (",".join(map(_ascii, model.run_labels)), "member labels that ran"),
    }


def _run_single_model(model, lr: Image, name: str) -> tuple[np.ndarray, dict]:
    """SR cube of one trained model, and the header cards naming it."""
    sr = model(lr)
    return sr.data, {
        "OBJECT": f"Euclid SR ({sr.num_channels}-band)",
        "BANDS": (",".join(sr.band_names), "NAXIS3 plane order"),
        "BUNIT": "electron",
        "MODEL": _ascii(name),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.model is not None:
        model = load_model(args.model)
        print(f"model: {model}")
    else:
        model = load_eval_ensemble(args.ensemble_dir, args.num_res_blocks, log=print)
        print(f"model: {model.label}")

    if args.files is not None:
        files, pixel_scale = args.files, None
    else:
        files, pixel_scale = download_cutouts(args), Config.VIS_PIXEL_SCALE_ARCSEC
        if files is None:
            return 1
    # The ensemble reads all four bands; one model may read fewer.
    bands = Config.LR_INPUT_BAND_NAMES if args.model is None else None
    try:
        lr = read_euclid_cutouts(files, bands=bands, pixel_scale_arcsec=pixel_scale)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    for band_name, magzero in lr.metadata["magzero"].items():
        factor = adu_per_s_to_electrons_factor(magzero, Config.get_band(band_name))
        print(f"  {band_name}: shape={lr.spatial_shape}  MAGZERO={magzero:.3f}"
              f"  ADU/s→e⁻={factor:.1f}")

    print(f"running model on cube {lr.shape} …")
    if args.model is not None:
        sr, sr_cards = _run_single_model(model, lr, args.model)
    else:
        sr, sr_cards = _run_ensemble(model, lr)
    print(f"  LR: {lr.shape}   SR: {sr.shape}")

    # Both outputs keep every card of the first band's archive header. All
    # values stay ASCII: FITS allows nothing else.
    _, source_header = fits.getdata(files[lr.band_names[0]], header=True)
    stack_header = _clean_header(source_header)
    stack_header["OBJECT"] = "Euclid LR stack (electrons)"
    stack_header["BUNIT"] = "electron"
    stack_header["BANDS"] = (",".join(lr.band_names), "NAXIS3 plane order")
    stack_path = os.path.join(args.out_dir, "original_stack.fits")
    stack = np.ascontiguousarray(np.moveaxis(lr.data, -1, 0))
    fits.PrimaryHDU(stack, header=stack_header).writeto(
        stack_path, overwrite=True, output_verify="silentfix")

    scale = sr.shape[0] // lr.shape[0]
    sr_header = _clean_header(scaled_wcs_header(source_header, scale))
    for key, value in sr_cards.items():
        sr_header[key] = value
    sr = np.ascontiguousarray(np.moveaxis(sr, -1, 0))
    sr_path = os.path.join(args.out_dir, "SR.fits")
    fits.PrimaryHDU(sr, header=sr_header).writeto(
        sr_path, overwrite=True, output_verify="silentfix")
    print(f"wrote {stack_path}  ({stack.shape}, {lr.pixel_scale_arcsec:.2f}\"/pix, "
          f"bands={lr.band_names})")
    print(f"wrote {sr_path}  ({sr.shape}, {lr.pixel_scale_arcsec / scale:.2f}\"/pix)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
