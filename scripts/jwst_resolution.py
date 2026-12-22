"""Resolution of models against JWST/NIRCam on the NEXUS field: the Fourier
ring correlation of each model's Euclid band with the nearest NIRCam filter,
and the period where it falls to ½ (see
:mod:`euclid_polish_lab.eval.jwst_resolution`).

    python scripts/jwst_resolution.py --band H_E --models lr,production \\
        --cache data/jwst_euclid_overlap/resolution_cache --out resolution_H_E.json

``--band`` picks the Euclid band and its NIRCam partner (VIS–F090W,
Y–F115W, J–F150W, H–F200W). H uses the NEXUS field's own per-tile F200W
images (quick release, deep epoch 5); the other bands — or any band with
``--mosaic`` — sample a NIRCam mosaic (default: the early-release wide
epoch-1 pointing 01, which covers the field), streamed row by row (tiles in
mosaic row order, so the gzip plane is decompressed once). ``lr`` is the
Euclid input band itself, upsampled ×2 (cubic spline, flux kept): Euclid's
own resolution measured the same way. ``milestone:member_NNN@STEP`` runs a
long run's milestone checkpoint (``euclid_polish_lab/eval/stored_models/milestones.py``).

Per tile the JWST image is resampled to the SR grid in the band's electrons
and cached under ``--cache`` once; one field-wide sub-pixel shift (the median
of the per-tile shifts of the fully covered tiles, measured against the
Euclid INPUT) registers every tile; a window needs ``--min-coverage`` of
its pixels covered (the early-release mosaics have thin detector gaps; both
images share one apodized coverage mask).

Results (JSON, per model) in three stretches of both images: ``linear``
(electrons: bright structure dominates), ``asinh_euclid`` (knee at the
Euclid band's per-SR-pixel noise: structure counts by contrast wherever
Euclid can see it) and ``asinh_jwst`` (knee at JWST's noise: JWST's deep
faint sky too, most of which Euclid cannot detect — a ceiling, not a
target). ``knee_scan`` adds the ½-resolutions in asinh stretches at
``--knees`` multiples of Euclid's noise, each with its surface brightness:
which flux levels a model resolves.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import json
import os
import time

import numpy as np

from euclid_polish_lab.eval import jwst_resolution as jr
from euclid_polish_lab.eval.jwst_tiles import (
    BANDS,
    band_runner,
    jwst_on_sr_grid,
    mosaic_path,
    nexus_entries,
    noise_sigma,
)
from euclid_polish_lab.eval.stored_models import model_list

# The name this function had when it lived in this file.
_runner = band_runner

_say = functools.partial(print, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--models", required=True, help="comma list of model specs (and/or lr)")
    p.add_argument("--band", default="H_E", choices=BANDS, help="the Euclid band (default H_E)")
    p.add_argument("--mosaic", default=None,
                   help="a NIRCam mosaic to sample (default: H the field's own F200W tiles, "
                        "other bands the early-release wide epoch-1 mosaic of their filter)")
    p.add_argument("--cache", required=True, help="per-tile cache directory")
    p.add_argument("--out", required=True, help="JSON report (merged into when it exists)")
    p.add_argument("--tiles", type=int, default=None, help="at most this many tiles")
    p.add_argument("--tile-ids", default=None,
                   help="comma list of NEXUS tile ids to measure on (e.g. the tiles of chosen galaxies)")
    p.add_argument("--min-coverage", type=float, default=0.95,
                   help="fraction of a window both images must cover (default 0.95)")
    p.add_argument("--knees", default="0.1,0.3,1,3,10,30,100,300,1000",
                   help="asinh knees of the scan, in multiples of the Euclid band's per-SR-pixel noise")
    args = p.parse_args()
    band, b = args.band, BANDS.index(args.band)
    ids = {t.strip() for t in args.tile_ids.split(",") if t.strip()} if args.tile_ids else None
    entries = nexus_entries(args.tiles, ids)
    mosaic = mosaic_path(band) if args.mosaic is None else args.mosaic
    raw = jwst_on_sr_grid(args.cache, entries, band, mosaic, log=_say)
    raw = {tid: v for tid, v in raw.items() if np.isfinite(v[1]).any()}
    shifts = np.array([s for _l, _j, s in raw.values() if s is not None])
    if not len(shifts):
        raise SystemExit("no fully covered tile to measure the registration on")
    shift_y, shift_x = np.median(shifts, axis=0)
    field_shift = (float(shift_y), float(shift_x))
    tiles = [(tid, lr, jr.register(jwst, field_shift)) for tid, (lr, jwst, _s) in raw.items()]
    sigma_j = noise_sigma([j for _t, _l, j in tiles])
    # The Euclid band's per-pixel noise of the input, referred to one SR
    # pixel (flux / 4 when one LR pixel becomes four).
    sigma_e = noise_sigma([lr[..., b] for _t, lr, _j in tiles]) / 4.0
    report = json.load(open(args.out)) if os.path.isfile(args.out) else {"models": {}}
    report["meta"] = {
        "field": f"NEXUS, JWST/NIRCam {jr.JWST_FILTER[band]} vs Euclid {band}",
        "band": band, "jwst_filter": jr.JWST_FILTER[band],
        "jwst_source": os.path.basename(mosaic) if mosaic else "nexus field tiles (QDR deep ep05)",
        "mjysr_to_e": round(jr.mjysr_to_e(band), 4), "n_tiles": len(tiles),
        "jwst_noise_e_per_sr_px": round(sigma_j, 5), "euclid_noise_e_per_sr_px": round(sigma_e, 5),
        "euclid_noise_sb": round(jr.sb_of_knee(band, sigma_e), 3),
        "registration": {"field_shift_px": [round(v, 3) for v in field_shift],
                         "tiles_measured": int(len(shifts)),
                         "spread_mad_px": [round(float(v), 3) for v in
                                           1.4826 * np.median(np.abs(shifts - np.median(shifts, axis=0)),
                                                              axis=0)]},
        "star_cut_e": jr.STAR_CUT_E, "window_px": jr.WINDOW, "pixel_arcsec": jr.SR_PIXEL_ARCSEC,
        "min_coverage": args.min_coverage}
    print(f"{band}: {len(tiles)} tiles; noise per SR px: JWST {sigma_j:.4g}, Euclid {sigma_e:.4g} e⁻ "
          f"(μ {report['meta']['euclid_noise_sb']}); registration {report['meta']['registration']}",
          flush=True)
    multiples = [float(v) for v in args.knees.split(",") if v.strip()]
    for spec in [s.strip() for s in args.models.split(",") if s.strip()]:
        started = time.monotonic()
        try:
            run = band_runner(spec, band)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        cover = args.min_coverage
        accs = {"linear": jr.RingCorrelation(lambda x: x, cover),
                "asinh_euclid": jr.RingCorrelation(lambda x, k=sigma_e: np.arcsinh(x / k), cover),
                "asinh_jwst": jr.RingCorrelation(lambda x, k=sigma_j: np.arcsinh(x / k), cover)}
        scan = {m: jr.RingCorrelation(lambda x, k=m * sigma_e: np.arcsinh(x / k), cover)
                for m in multiples}
        for _tid, lr, jwst in tiles:
            sr = run(lr)
            for acc in (*accs.values(), *scan.values()):
                acc.add(sr, jwst)
        report["models"][spec] = {name: jr.summary(acc) for name, acc in accs.items()}
        report["models"][spec]["measured_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        if spec == "production":  # which model it was: a reader must not ask a later registry
            report["models"][spec]["made_by"] = model_list.production_model_name()
        report["models"][spec]["knee_scan"] = [
            {"multiple": m, "knee_e": round(m * sigma_e, 5),
             "sb": round(jr.sb_of_knee(band, m * sigma_e), 3),
             **{key: jr.summary(acc)[key] for key in ("resolution_coherence", "resolution_gain")}}
            for m, acc in scan.items()]
        line = ", ".join(
            f"{name} {(report['models'][spec][name]['resolution_coherence'] or {}).get('arcsec')}″"
            for name in accs)
        print(f"{spec}: {accs['linear'].windows} windows; ½-coherence {line} — "
              f"{time.monotonic() - started:.0f} s", flush=True)
        with open(args.out + ".tmp", "w") as handle:
            json.dump(report, handle, indent=1)
        os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
