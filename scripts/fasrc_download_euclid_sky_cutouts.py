#!/usr/bin/env python
"""Download multi-band Euclid sky cutouts.

Feeds the noise-model calibration paths (``--sampling-mode star-support``
samples real VIS noise fields over the Q1 star footprint;
``--sampling-mode archive-fields`` derives compact matched four-band
fields from the frozen VIS parents). The default ``single-disk`` mode
downloads generic 4-band cutouts inside a circular footprint:

  1. Generate ``N`` random sky positions inside a circular footprint
     (default: 2° radius around RA=270°, Dec=66° — a deep Euclid
     coverage region). Positions outside Euclid coverage are filtered
     downstream when the cutout service can't find a covering mosaic
     tile, so we don't need an explicit footprint mask.
  2. Write the positions to ``$output_dir/sky_positions.csv`` (columns
     ``id, ra, dec`` plus an all-NaN ``magnitude``).
  3. For each position, fetch all four Euclid bands (VIS + NISP Y/J/H)
     via :func:`euclid_polish.catalog.downloader.fetch_cutout_at` and
     bundle them into a single multi-HDU FITS at
     ``$output_dir/cutouts/sky_NNNN.fits`` with one ``ImageHDU`` per
     band (``EXTNAME`` in ``VIS``, ``Y_E``, ``J_E``, ``H_E``).

A position is only written to disk if **all four bands** succeed —
half-bundled files would force the downstream TFRecord step to grep
for coverage across four directories. Better to lose a position than
to silently corrupt the 4-band invariant.

Migration notes — the on-disk layout used to be
``$output_dir/cutouts/<band>/star_NNNN_<size>.fits`` with a catalogue
called ``stars.csv``. To re-download cleanly under the new layout,
remove the old artefacts first::

    rm -rf $DATA_DIR/euclid_sky/cutouts/{VIS,Y_E,J_E,H_E}
    rm -f  $DATA_DIR/euclid_sky/stars.csv

Then re-run this script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.catalog.sky_fields import vis_samples
from euclid_polish.catalog.sky_fields.bundles import SkyPosition
from euclid_polish.catalog.sky_fields.four_band import download_four_band
from euclid_polish.catalog.sky_fields.parent_cutout import cutout_side_arcsec
from euclid_polish.catalog.sky_fields.pointings import uniform_disk_positions
from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import archive_download, archive_plan
from euclid_polish.observability.reporter import Reporter

#: Downloads at the same time, by mode. The cutout service fails often when several large VIS cutouts are
#: asked for at once; the same requests succeed one after the other.
DEFAULT_WORKERS = {"single-disk": 8, "star-support": 1, "archive-fields": 1}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sampling-mode", choices=("single-disk", "star-support", "archive-fields"),
        default="single-disk",
        help=(
            "single-disk downloads generic 4-band cutouts in a disk; star-support "
            "builds equal-area spherical anchors over the saved Q1 star "
            "footprint and downloads one VIS field per unique parent mosaic; "
            "archive-fields derives five compact matched four-band fields "
            "from each frozen VIS parent"
        ),
    )
    p.add_argument("--output-dir", default=None,
                   help="Root for the sky catalogue CSV and bundled "
                        "FITS cutouts. Default: data/euclid_sky for "
                        "single-disk mode, vis_noise_samples for star-support, "
                        "and archive_fields for archive-fields.")
    p.add_argument("--n-positions", type=int, default=100,
                   help="Number of random sky positions to generate. "
                        "After per-position 4-band download some will "
                        "drop out (off-coverage, tile boundary, NISP "
                        "missing) — over-sample by ~2× the count of "
                        "fully-multi-band positions you need.")
    p.add_argument("--ra-centre", type=float, default=270.0,
                   help="Disk centre RA (deg). Default 270.")
    p.add_argument("--dec-centre", type=float, default=66.0,
                   help="Disk centre Dec (deg). Default 66 — a deep "
                        "Euclid coverage region near the NEP.")
    p.add_argument("--radius-deg", type=float, default=2.0,
                   help="Disk radius (deg). Default 2.")
    p.add_argument("--vis-pixels", type=int, default=512,
                   help="Cutout size in VIS pixels (= 0.10\"/pix). "
                        "Default 512 (= 51.2\") gives plenty of room "
                        "for the TFRecord chopper to extract many "
                        "training stamps per position; the same "
                        "angular extent gets requested from each band "
                        "at its own native pixel scale.")
    p.add_argument(
        "--workers", type=int, default=None,
        help=(
            "Parallel positions in flight. Defaults to 1 for independent "
            "VIS-noise sampling (the archive cutout service is unreliable "
            "under concurrent large requests) and 8 for four-band sky fields."
        ),
    )
    p.add_argument("--regenerate-catalog", action="store_true",
                   help="Overwrite the existing sky-positions CSV. "
                        "Without this flag, an existing catalogue is "
                        "reused (positions stay fixed across runs so "
                        "the bundle ids line up).")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for position generation. Only "
                        "matters on the first run (or with "
                        "--regenerate-catalog).")
    p.add_argument(
        "--force-redownload",
        action="store_true",
        help=(
            "Archive-fields mode only: ignore reusable four-band bundles, "
            "download every NISP parent again, and atomically replace all "
            "220 matched bundles. The forced refresh remains resumable if "
            "the job is interrupted."
        ),
    )
    p.add_argument(
        "--star-support-csv",
        default=os.path.join(Config.DEFAULT_OUTPUT_DIR, Config.CATALOG_FILE),
        help="Saved calibration stars used only as occupied-sky support.",
    )
    p.add_argument("--n-clusters", type=int, default=44,
                   help="Area-weighted spherical support anchors.")
    p.add_argument("--samples-per-cluster", type=int, default=1,
                   help="Requested primary VIS samples per support anchor.")
    p.add_argument("--support-cell-area-deg2", type=float, default=0.04,
                   help="Equal-solid-angle occupancy cell area.")
    p.add_argument("--jitter-radius-deg", type=float, default=0.15,
                   help="Spherical random-draw radius around each anchor.")
    p.add_argument("--avoid-star-arcsec", type=float, default=30.0,
                   help="Minimum distance from every saved calibration star.")
    p.add_argument("--minimum-separation-arcmin", type=float, default=6.5,
                   help="Minimum separation between selected field centres.")
    p.add_argument("--candidates-per-sample", type=int, default=24,
                   help="Coverage-resolver retries prepared per sample slot.")
    p.add_argument("--source-release", default="Q1_R1",
                   help="Exact sedm.mosaic_product.release_name value.")
    p.add_argument("--sampling-manifest", default=None,
                   help="Output manifest override for a manifest-driven mode.")
    p.add_argument(
        "--source-sampling-manifest",
        default=None,
        help=(
            "Immutable 44-parent VIS sampling manifest used by archive-fields "
            "(default data/euclid_sky/vis_noise_samples/"
            "vis_noise_sampling_manifest.json)."
        ),
    )
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be done and exit.")
    return p.parse_args()


def default_output_dir(sampling_mode: str) -> str:
    """The folder of each mode."""
    return {
        "single-disk": Config.EUCLID_SKY_DIR,
        "star-support": os.path.join(Config.EUCLID_SKY_DIR, vis_samples.SUBDIR),
        "archive-fields": str(Config.EUCLID_ARCHIVE_FIELDS_DIR),
    }[sampling_mode]


def default_source_manifest() -> str:
    """The manifest of the VIS pointings that the archive fields are placed around."""
    return os.path.join(default_output_dir("star-support"), vis_samples.MANIFEST_NAME)


def worker_count(sampling_mode: str, requested: int | None) -> int:
    """Number of downloads at the same time."""
    return DEFAULT_WORKERS[sampling_mode] if requested is None else max(1, requested)


def run_star_support(args: argparse.Namespace, reporter: Reporter) -> int:
    """Choose and download one VIS field per mosaic."""
    plan = vis_samples.SamplingPlan(
        star_support_csv=str(args.star_support_csv),
        source_release=args.source_release,
        seed=args.seed,
        n_clusters=args.n_clusters,
        samples_per_cluster=args.samples_per_cluster,
        support_cell_area_deg2=args.support_cell_area_deg2,
        jitter_radius_deg=args.jitter_radius_deg,
        avoid_star_arcsec=args.avoid_star_arcsec,
        minimum_sample_separation_arcmin=args.minimum_separation_arcmin,
        candidates_per_sample=args.candidates_per_sample,
        cutout_size_vis_pixels=args.vis_pixels,
    )
    manifest_path = Path(
        args.sampling_manifest or os.path.join(args.output_dir, vis_samples.MANIFEST_NAME))
    if manifest_path.is_file() and not args.regenerate_catalog:
        manifest = vis_samples.read_manifest(manifest_path, plan)
        reporter.set_stage("reusing VIS-noise sampling manifest")
    elif args.dry_run:
        anchors, stars = plan.anchors()
        print(
            f"DRY RUN — {len(stars)} Q1 support stars collapse to "
            f"{len(anchors)} equal-area spherical anchors; no archive query run"
        )
        return 0
    else:
        reporter.set_stage("resolving exact VIS mosaic parents")
        manifest = vis_samples.new_manifest(plan)
        vis_samples.save_manifest(manifest_path, manifest)
    if args.dry_run:
        print(json.dumps(vis_samples.manifest_summary(manifest), indent=2))
        return 0
    vis_samples.download_samples(
        manifest, manifest_path, output_dir=args.output_dir, workers=args.workers, reporter=reporter)
    print(json.dumps(vis_samples.manifest_summary(manifest), indent=2, sort_keys=True))
    print(f"manifest = {manifest_path}")
    return 0


def run_archive_fields(args: argparse.Namespace, reporter: Reporter) -> int:
    """Make the four-band fields around the pointings of the star-support mode; 1 if one is missing."""
    source_path = str(args.source_sampling_manifest or default_source_manifest())
    sampling = archive_plan.read_vis_sampling(Path(source_path))
    if args.source_release != sampling.release:
        raise ValueError(
            f"Source manifest is frozen to {sampling.release!r}, not "
            f"{args.source_release!r}"
        )
    manifest_path = Path(args.sampling_manifest or os.path.join(
        args.output_dir, Config.EuclidSky.ARCHIVE_FIELDS_MANIFEST_FILENAME))
    if manifest_path.is_file() and not args.regenerate_catalog:
        manifest = archive_plan.resume_manifest(manifest_path, sampling)
        reporter.set_stage("reusing matched archive-field manifest")
    else:
        manifest = archive_plan.new_manifest(sampling)
        if not args.dry_run:
            vis_samples.save_manifest(manifest_path, manifest)
    if args.dry_run:
        print(json.dumps(archive_plan.manifest_summary(manifest), indent=2, sort_keys=True))
        print(f"source manifest = {source_path}")
        print(f"output manifest = {manifest_path}")
        return 0
    archive_download.download_fields(
        manifest, manifest_path, sampling, output_dir=args.output_dir,
        force_redownload=args.force_redownload, reporter=reporter)
    summary = archive_plan.manifest_summary(manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"manifest = {manifest_path}")
    return 0 if summary["completed_samples"] == summary["planned_samples"] else 1


def _print_settings(args: argparse.Namespace) -> None:
    print("=" * 64)
    print("  Euclid sky cutout download (single-disk mode)")
    print("=" * 64)
    print(f"  output dir       = {args.output_dir}")
    print(f"  sky disk         = (RA={args.ra_centre:.3f}°, "
          f"Dec={args.dec_centre:.3f}°, r={args.radius_deg:.2f}°)")
    print(f"  n_positions      = {args.n_positions}")
    print(f"  cutout size      = {args.vis_pixels} VIS px "
          f"(= {cutout_side_arcsec(args.vis_pixels):.1f}\")")
    print(f"  bands (bundled)  = {list(Config.LR_INPUT_BAND_NAMES)}")
    print(f"  workers          = {args.workers}")
    print()


def _disk_positions(args: argparse.Namespace, reporter: Reporter) -> pd.DataFrame:
    """The positions of the catalog in the output folder, drawn anew if there is none."""
    os.makedirs(args.output_dir, exist_ok=True)
    catalog_path = os.path.join(args.output_dir, Config.EuclidSky.SKY_CATALOG_FILENAME)
    if os.path.isfile(catalog_path) and not args.regenerate_catalog:
        positions = pd.read_csv(catalog_path)
        reporter.set_stage("reusing sky catalog")
        print(f"[1/2] reusing sky catalogue: {len(positions)} positions "
              f"in {catalog_path}")
        return positions
    positions = uniform_disk_positions(args.ra_centre, args.dec_centre, args.radius_deg, args.n_positions,
                                       rng=np.random.default_rng(args.seed))
    if args.dry_run:
        print(f"[1/2] DRY RUN — would generate {len(positions)} positions "
              f"and write to {catalog_path}")
        return positions
    reporter.set_stage("generating sky catalog")
    positions.to_csv(catalog_path, index=False)
    print(f"[1/2] generated sky catalogue: {len(positions)} positions → "
          f"{catalog_path}")
    for _, row in positions.head(3).iterrows():
        print(f"        id={int(row['id']):03d}  "
              f"RA={row['ra']:9.5f}°  Dec={row['dec']:+9.5f}°")
    return positions


def _folder_bytes(path: str) -> int:
    return sum(file.stat().st_size for file in Path(path).rglob("*") if file.is_file())


def run_single_disk(args: argparse.Namespace, reporter: Reporter) -> int:
    """Download four-band cutouts at random positions of a disk."""
    _print_settings(args)
    started = time.perf_counter()
    positions = _disk_positions(args, reporter)
    if args.dry_run:
        print()
        print(f"  DRY RUN — would fetch {len(Config.LR_INPUT_BAND_NAMES)} bands × "
              f"{len(positions)} positions at "
              f"{args.vis_pixels} VIS px each, bundling per position.")
        print(f"\nRUNTIME_SECONDS={time.perf_counter() - started:.1f}")
        return 0

    reporter.set_stage("downloading bundles")
    cutouts_dir = os.path.join(args.output_dir, Config.EuclidSky.CUTOUTS_SUBDIR)
    os.makedirs(cutouts_dir, exist_ok=True)
    work = [SkyPosition(int(row["id"]), float(row["ra"]), float(row["dec"]))
            for _, row in positions.iterrows()]
    outcomes = download_four_band(work, vis_pixels=args.vis_pixels, output_dir=args.output_dir,
                                  workers=args.workers, reporter=reporter)

    total_bytes = _folder_bytes(cutouts_dir)
    print()
    print("=" * 64)
    print(f"Summary  ({(time.perf_counter() - started) / 60:.1f} min total):")
    print(f"  positions written  = {outcomes['written']}")
    print(f"  positions cached   = {outcomes['cached']}  (already on disk; skipped)")
    print(f"  positions failed   = {outcomes['failed']}  (couldn't get all 4 bands)")
    print(f"  bundle dir size    = {total_bytes / 1e9:.2f} GB  ({cutouts_dir})")
    print(f"\nRUNTIME_SECONDS={time.perf_counter() - started:.1f}")
    return 0


def main() -> int:
    args = parse_args()
    if args.force_redownload and args.sampling_mode != "archive-fields":
        raise ValueError("--force-redownload requires --sampling-mode archive-fields")
    args.workers = worker_count(args.sampling_mode, args.workers)
    args.source_release = args.source_release.strip()
    if not args.source_release:
        raise ValueError("--source-release must be non-empty")
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.sampling_mode)
    run = {"single-disk": run_single_disk, "star-support": run_star_support,
           "archive-fields": run_archive_fields}[args.sampling_mode]
    return run(args, Reporter.from_env())


if __name__ == "__main__":
    sys.exit(main())
