#!/usr/bin/env python
"""Extract empirical ePSFs for every Euclid band from local star cutouts.

For each of ``Config.BANDS`` this script:

  1. Looks for cutouts in the band-specific directory
     ``Config.DEFAULT_OUTPUT_DIR/cutouts/<band.name>`` (e.g. ``cutouts/VIS``,
     ``cutouts/Y_E``; see :meth:`Config.cutout_dir_for_band`).
  2. Checks good cutouts (saturation/edge rejection) one at a time without
     retaining their image data, then **clusters ONCE** the stars that are
     valid in ALL four bands,
     by catalog sky position (K-Means++) into groups of ``--stars-per-psf``.
     Each band builds **one ePSF per cluster** from that band's cutouts of the
     cluster's stars — the Euclid PSF varies across the focal plane, so a band
     gets K≈n_common/N PSFs instead of one average kernel. The SHARED
     clustering means cluster ``ci`` is the same stars / field region in every
     band (consistent numbering across bands).
  3. Saves them as a multi-extension FITS to
     ``data/euclid_psf/<band.psf_fits_filename>`` (e.g. ``euclid_psf_VIS.fits``):
     HDU[0] is the mean PSF (so single-PSF readers keep working), HDU[1..K] are
     the cluster PSFs (same numbering in every band). Generation draws one
     cluster + roll per scene and applies it to all four bands.
  4. If no cutouts are present for a band, prints a clear note and
     continues. Generation then stops for want of that band, unless it runs
     with ``--allow-gaussian-psf``.

Usage:
    python scripts/extract_all_band_psfs.py --stars-per-psf 100 --vis-pixels 256
    python scripts/extract_all_band_psfs.py --num-stars 100 --cutout-size 256
    python scripts/extract_all_band_psfs.py --bands VIS,Y_E
    python scripts/extract_all_band_psfs.py --recipe corrected --psf-dir data/euclid_psf_corrected
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

# One BLAS thread per process, set before numpy is imported: the ePSFs are built in a process pool, and one
# thread per core in every worker would oversubscribe the CPUs of the job. An explicit value from the
# environment is kept.
os.environ.setdefault("OMP_NUM_THREADS",      "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS",      "1")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
from astropy.io import fits

from euclid_polish.config import BandConfig, Config
from euclid_polish.io.tolerant import read_json
from euclid_polish.observability.reporter import Reporter
from euclid_polish.psf import PSF, PSFSet
from euclid_polish_lab.psf.psf_extractor import (
    PSFExtractionConfig,
    PSFExtractor,
    odd_output_size,
)
from euclid_polish_lab.psf.star_clusters import (
    PSF_MIN_STARS_PER_CLUSTER,
    PSF_STARS_PER_CLUSTER,
    cluster_star_indices,
    load_star_positions,
)
from euclid_polish_lab.sky.observation.psf_extraction import EXTRACTION_RECIPES, LEGACY


@dataclass(frozen=True)
class BandStars:
    """The usable stars of one band: extraction settings and the cutout file of each star id."""

    cfg: PSFExtractionConfig
    scale: float
    filename: str
    accepted: dict[int, str]


@dataclass(frozen=True)
class StarClusters:
    """The stars of each PSF, the same in every band."""

    members: list[list[int]]
    centroids: list[tuple[float, float]] | None
    """Mean (ra, dec) of each cluster, or None when a cluster has no star with a known position."""

    @property
    def star_counts(self) -> list[int]:
        return [len(stars) for stars in self.members]


class EpsfCache:
    """Built ePSFs on disk, one file per (band, cluster), so that a job stopped by its time limit resumes."""

    def __init__(self, directory: str):
        self.directory = directory
        self._signature_path = os.path.join(directory, "signature.json")

    def path(self, band: str, cluster: int) -> str:
        return os.path.join(self.directory, f"{band}_PSF{cluster:03d}.fits")

    def has(self, band: str, cluster: int) -> bool:
        return os.path.isfile(self.path(band, cluster))

    def save(self, band: str, cluster: int, psf: PSF) -> None:
        psf.save(self.directory, os.path.basename(self.path(band, cluster)))

    def _files(self) -> list[str]:
        return glob.glob(os.path.join(self.directory, "*_PSF*.fits"))

    def _remove_files(self) -> None:
        for path in self._files():
            with contextlib.suppress(OSError):
                os.remove(path)

    def prepare(self, signature: dict) -> None:
        """Keep the cached ePSFs if they were built from the same inputs, else remove them.

        ``signature`` holds the cluster members and the extraction settings.
        """
        os.makedirs(self.directory, exist_ok=True)
        old = read_json(self._signature_path)
        if old != signature:
            self._remove_files()
            with open(self._signature_path, "w") as f:
                json.dump(signature, f, indent=2, sort_keys=True)
            if old is not None:
                print("  cache: inputs changed → cleared stale ePSF cache")
        elif n := len(self._files()):
            print(f"  cache: resuming — {n} ePSF(s) already built")

    def clear(self) -> None:
        self._remove_files()
        with contextlib.suppress(OSError):
            os.remove(self._signature_path)
        with contextlib.suppress(OSError):
            os.rmdir(self.directory)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-stars", type=int, default=None,
                    help="Optional cap on stars considered per band "
                         "(default: use ALL good cutouts). The stars are then "
                         "clustered into groups of --stars-per-psf.")
    ap.add_argument("--stars-per-psf", type=int,
                    default=PSF_STARS_PER_CLUSTER,
                    help="Target (average) stars per extracted PSF (N). The "
                         "band's good stars are K-Means++ clustered by sky "
                         "position into K=round(n_good/N) groups, one ePSF "
                         "each. 3200 good stars at N=400 → ~8 PSFs. Default "
                         f"{PSF_STARS_PER_CLUSTER}.")
    ap.add_argument("--min-stars-per-psf", type=int,
                    default=PSF_MIN_STARS_PER_CLUSTER,
                    help="Hard floor on stars per cluster: clusters smaller "
                         "than this are merged into their nearest neighbour, "
                         "so no ePSF is built from too few (noisy) stars. "
                         f"Default {PSF_MIN_STARS_PER_CLUSTER}.")
    ap.add_argument("--stars-csv", default=os.path.join(
                        Config.DEFAULT_OUTPUT_DIR, "stars.csv"),
                    help="Catalog CSV (id, ra, dec) used to spatially cluster "
                         "stars. Missing → single ePSF from all good stars.")
    ap.add_argument("--cutout-size", type=int, default=None,
                    help="Cutout side in native pixels (must match filename "
                         "suffix). When set, the same value is used for every "
                         "band — fine for VIS-only runs, but the NISP cutouts "
                         "downloaded via cutout_size_vis_pixels=N have a "
                         "smaller native size, so prefer --vis-pixels.")
    ap.add_argument("--vis-pixels", type=int, default=None,
                    help="Pick a shared angular field via this VIS-pixel "
                         "count (0.10\"/pix); each band's native cutout "
                         "size is derived. Mutually exclusive with "
                         "--cutout-size.")
    ap.add_argument("--output-size", type=int, default=None,
                    help="Desired final PSF side in oversampled pixels. "
                         "Even values are bumped down to odd "
                         "(e.g. 1024 → 1023). None → photutils' default "
                         "(psf_size × oversampling + 1, psf_size being the "
                         "odd native crop just inside the cutout).")
    ap.add_argument("--psf-dir", default=Config.EUCLID_PSF_DIR,
                    help="Output directory for the band-keyed PSF FITS files")
    ap.add_argument("--bands", default=",".join(b.name for b in Config.BANDS),
                    help="Comma-separated list of bands to process")
    ap.add_argument("--recipe", choices=tuple(EXTRACTION_RECIPES), default=LEGACY,
                    help="How the stars are stacked. 'legacy': no smoothing, every "
                         "cutout divided by its sum. 'corrected': NISP smoothed "
                         "('quadratic'), a local sky subtracted from every star and "
                         "its neighbors masked. Default %(default)s.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Replace kernels in --psf-dir that were made with another "
                         "--recipe. Without it the script stops, because records "
                         "and rotation pools are made from those kernels.")
    ap.add_argument("--max-procs", type=int, default=4,
                    help="Parallel processes — set to the number of allocated "
                         "CPUs. They check the cutouts of each band and then "
                         "build the ePSFs. Every pending (band, cluster) "
                         "build is queued band-major (VIS clusters, then "
                         "Y_E, …) and run in chunks of this many workers, so "
                         "a 30-cluster band uses every CPU instead of one and "
                         "a chunk can span two bands. The FASRC step passes "
                         "the CPU count you choose in the web form.")
    ap.add_argument("--cache-dir", default=None,
                    help="Where to checkpoint each (band, cluster) ePSF as it "
                         "is built. Default <psf-dir>/.epsf_cache. A job that "
                         "hits its SLURM time limit can be re-submitted and "
                         "resumes — it skips the ePSFs already in the cache and "
                         "builds only the rest, then merges. Also keeps peak RAM "
                         "low (kernels are flushed to disk, not accumulated).")
    ap.add_argument("--keep-cache", action="store_true",
                    help="Keep the per-cluster cache after a fully successful "
                         "run (default: delete it once every band's final FITS "
                         "is written, to reclaim disk).")
    return ap.parse_args()


def _cutout_dir_for_band(band: BandConfig) -> str:
    return Config.cutout_dir_for_band(
        band.name, root=os.path.join(Config.DEFAULT_OUTPUT_DIR, "cutouts"))


def _native_cutout_size(band: BandConfig, args: argparse.Namespace) -> int:
    """Side of the band's cutouts in native pixels."""
    if args.vis_pixels is not None:
        return band.cutout_size_for_arcsec(args.vis_pixels * Config.BAND_VIS.pixel_scale_lr_arcsec)
    if args.cutout_size is not None:
        return args.cutout_size
    return Config.DEFAULT_CUTOUT_SIZE


def load_accepted_band(
    band: BandConfig, args: argparse.Namespace, reporter: Reporter,
) -> BandStars | None:
    """Check one band's cutouts and drop saturated and edge stars.

    Only the paths of the accepted stars are kept; each image is released after its check. ``None`` skips
    the band: it has no cutouts or no usable star.
    """
    cutout_dir = _cutout_dir_for_band(band)
    cutout_size = _native_cutout_size(band, args)
    print(f"=== {band.name} ===")
    print(f"  cutouts:     {cutout_dir}")
    print(f"  cutout-size: {cutout_size} px (native)")
    if not os.path.isdir(cutout_dir):
        reporter.warn(f"{band.name}: cutout directory not found — skipping")
        print(f"  ⚠️  cutout directory not found — skipping. "
              f"Run the cutout downloader for band={band.name} first.")
        return None

    # The centered crop that EPSFBuilder receives from each star: the largest odd side inside the cutout.
    psf_size = cutout_size - 1 if cutout_size % 2 == 0 else cutout_size - 2
    cfg = PSFExtractionConfig(
        # In a job the Reporter drives the progress bar, and tqdm would only fill the error log.
        progress_bar=(reporter.events_path is None),
        psf_size=psf_size,
        output_size=args.output_size,
        oversampling=band.epsf_oversampling,
        **EXTRACTION_RECIPES[args.recipe].settings(band.name),
    )
    print(f"  psf-size:    {psf_size} px (native centred crop from each star)")
    extractor = PSFExtractor(cfg)
    all_files = extractor.get_cutout_files(cutout_dir, cutout_size=cutout_size)
    if not all_files:
        reporter.warn(f"{band.name}: no cutouts of size {cutout_size} found — skipping")
        print(f"  ⚠️  no cutouts of size {cutout_size} found — skipping.")
        return None

    selected = extractor.select_files(all_files, num_stars=args.num_stars)
    print(f"  considering {len(selected)} of {len(all_files)} available stars")
    accepted = extractor.extract_accepted_files(selected, max_procs=int(args.max_procs))
    if not accepted:
        reporter.warn(f"{band.name}: no usable (non-saturated) stars — skipping")
        print("  ⚠️  no usable stars after saturation/edge rejection — skipping.")
        return None
    print(f"  accepted {len(accepted)} good stars")
    return BandStars(cfg, band.epsf_pixel_scale_arcsec, band.psf_fits_filename, dict(accepted))


def _print_settings(args: argparse.Namespace, bands: list[BandConfig], n_workers: int) -> None:
    out_side = odd_output_size(args.output_size)
    print(f"Extracting ePSF for bands: {[b.name for b in bands]}")
    print(f"  num-stars    = {args.num_stars if args.num_stars else 'all'} (cap)")
    print(f"  stars-per-psf= {args.stars_per_psf}  (→ K=round(n_good/N) PSFs/band)")
    print(f"  min-stars/psf= {args.min_stars_per_psf}  (smaller clusters merged)")
    print(f"  stars-csv    = {args.stars_csv}")
    if args.vis_pixels is not None:
        print(f"  vis-pixels   = {args.vis_pixels}  (per-band native size derived)")
    else:
        print(f"  cutout-size  = {args.cutout_size}")
    print(f"  output-size  = {out_side}"
          + (f"  (from {args.output_size}, bumped to odd)"
             if out_side != args.output_size else ""))
    print(f"  psf-dir      = {args.psf_dir}")
    print(f"  recipe       = {args.recipe}")
    print(f"  workers      = {n_workers} parallel ePSF builds\n")


def load_bands(
    bands: list[BandConfig], args: argparse.Namespace, reporter: Reporter,
) -> dict[str, BandStars]:
    """The accepted stars of every band that has some, in band order."""
    reporter.set_stage("validating stars one at a time")
    stars_by_band: dict[str, BandStars] = {}
    for step, band in enumerate(bands, start=1):
        stars = load_accepted_band(band, args, reporter)
        if stars is not None:
            stars_by_band[band.name] = stars
        reporter.set_step(step, len(bands), f"validated {band.name}")
        print()
    return stars_by_band


def _centroids(
    clusters: list[list[int]], positions: dict[int, tuple[float, float]],
) -> list[tuple[float, float]] | None:
    centroids = []
    for stars in clusters:
        points = [positions[i] for i in stars if i in positions]
        if not points:
            return None
        centroids.append((float(np.mean([p[0] for p in points])), float(np.mean([p[1] for p in points]))))
    return centroids if np.all(np.isfinite(centroids)) else None


def cluster_common_stars(
    stars_by_band: dict[str, BandStars], args: argparse.Namespace,
) -> StarClusters | None:
    """Cluster the stars accepted in every band, or return None if there are none.

    One clustering for all bands makes cluster ``i`` the same stars, and so the same region of the field,
    in every band. The simulation relies on it: it draws one cluster for the four bands of a scene.
    """
    common = set.intersection(*(set(stars.accepted) for stars in stars_by_band.values()))
    print(f"{len(common)} star(s) valid in all {len(stars_by_band)} band(s) "
          f"{list(stars_by_band)}")
    positions = load_star_positions(args.stars_csv)
    positioned = sorted(i for i in common if i in positions)
    if positioned:
        groups = cluster_star_indices(
            positioned, positions, args.stars_per_psf, min_stars=args.min_stars_per_psf)
        members = [[positioned[i] for i in group] for group in groups if group]
    elif common:
        print("  ⚠️  no catalog positions for the common stars — one shared "
              "ePSF per band from all common stars.")
        members = [sorted(common)]
    else:
        print("No stars are valid in every band; nothing to build.")
        return None
    clusters = StarClusters(members, _centroids(members, positions))
    print(f"{len(members)} shared cluster(s) (target {args.stars_per_psf}/PSF, "
          f"min {args.min_stars_per_psf}): sizes {clusters.star_counts}\n")
    return clusters


def _build_cluster_psf(payload: tuple[PSFExtractionConfig, float, list[tuple[int, str]]]) -> PSF:
    """Build the ePSF of one cluster from ``(settings, pixel scale, [(star id, cutout file)])``.

    It runs in a worker process. The extracted stars are released before it returns.
    """
    cfg, scale, cutout_files = payload
    extractor = PSFExtractor(cfg)
    stars = extractor.extract_psf_stars_from_files(cutout_files)
    epsf, fitted_stars = extractor.build_epsf_from_stars(stars)
    psf = extractor.cluster_psf(epsf, scale)
    del fitted_stars, epsf, stars
    return psf


class EpsfBuilds:
    """Builds the ePSF of every (band, cluster) that is not cached yet and writes it to the cache at once."""

    def __init__(
        self, stars_by_band: dict[str, BandStars], clusters: StarClusters, cache: EpsfCache,
        reporter: Reporter,
    ):
        self._stars = stars_by_band
        self._clusters = clusters
        self._cache = cache
        self._reporter = reporter
        self._pairs = [(band, i) for band in stars_by_band for i in range(len(clusters.members))]
        self._done = len(self._pairs) - len(self.pending())

    def pending(self) -> list[tuple[str, int]]:
        return [(band, i) for band, i in self._pairs if not self._cache.has(band, i)]

    def run(self, n_workers: int) -> None:
        self._reporter.set_stage(f"building {len(self.pending())} ePSF(s) ({self._done} cached) "
                                 f"on {n_workers} worker(s)")
        self._reporter.set_step(self._done, len(self._pairs), "building ePSFs")
        if n_workers <= 1:
            for band, i in self.pending():
                self._finish(band, i, lambda band=band, i=i: _build_cluster_psf(self._payload(band, i)))
        else:
            self._run_in_pools(n_workers)

    def _payload(self, band: str, i: int) -> tuple[PSFExtractionConfig, float, list[tuple[int, str]]]:
        stars = self._stars[band]
        return stars.cfg, stars.scale, [(star, stars.accepted[star]) for star in self._clusters.members[i]]

    def _finish(self, band: str, i: int, result: Callable[[], PSF]) -> None:
        """Cache the ePSF that ``result()`` gives; a build that failed stays pending."""
        try:
            psf = result()
        except Exception as e:  # a broken pool too: one lost build must not end the others
            self._reporter.warn(f"{band} cluster {i} failed: {type(e).__name__}: {e}")
            psf = None
        if psf is not None:
            self._cache.save(band, i, psf)
            self._done += 1
        self._reporter.set_step(self._done, len(self._pairs), f"{band}: PSF {i}")
        print(f"[{self._done}/{len(self._pairs)}] {band} PSF {i}"
              f"{'' if psf is not None else ' (FAILED, will retry)'}", flush=True)

    def _run_in_pools(self, n_workers: int) -> None:
        """Build in batches of one cluster per worker, each batch in a fresh pool.

        A large ePSF can exhaust the memory of a worker, and one dead worker breaks its whole pool. A worker
        therefore ends after one build, and what a broken pool lost is tried again in the next one, until two
        batches in a row add nothing.
        """
        stalls = 0
        pending = self.pending()
        while pending:
            with ProcessPoolExecutor(max_workers=n_workers, max_tasks_per_child=1) as pool:
                futures = {pool.submit(_build_cluster_psf, self._payload(band, i)): (band, i)
                           for band, i in pending[:n_workers]}
                for future in as_completed(futures):
                    self._finish(*futures[future], future.result)
            before, pending = len(pending), self.pending()
            if len(pending) < before:
                stalls = 0
                continue
            stalls += 1
            self._reporter.warn(f"ePSF build made no progress (attempt {stalls}) "
                                "— the worker pool likely OOM-died")
            if stalls >= 2:
                self._reporter.error("giving up on the remaining ePSF(s) after "
                                     "repeated pool failures; lower the CPU count, "
                                     "raise --mem, or reduce the output size")
                return


def _write_recipe_cards(path: str, cfg: PSFExtractionConfig) -> None:
    """Write the choices of the recipe into a kernel file. Files without the cards are legacy ones."""
    if cfg.smoothing_kernel is not None:
        fits.setval(path, "SMOOTHK", value=cfg.smoothing_kernel,
                    comment="EPSFBuilder smoothing kernel")
    if cfg.local_background is not None:
        fits.setval(path, "LOCALSKY", value=True, comment="Local sky subtracted, neighbors masked")
        fits.setval(path, "SKYLEVEL", value=cfg.local_background.anchor_kernel,
                    comment="Level set in the sky annulus")


def kernels_of_another_recipe(bands: list[BandConfig], recipe: str, psf_dir: str) -> list[str]:
    """The kernel files in ``psf_dir`` that a run with ``recipe`` would replace by kernels of another kind."""
    others = []
    for band in bands:
        path = os.path.join(psf_dir, band.psf_fits_filename)
        if not os.path.isfile(path):
            continue
        header = fits.getheader(path)
        wanted = EXTRACTION_RECIPES[recipe].settings(band.name)
        found = (header.get("SMOOTHK"), *(bool(header.get(card, False)) for card in ("LOCALSKY", "SKYLEVEL")))
        background = wanted["local_background"]
        if found != (wanted["smoothing_kernel"], background is not None,
                     background is not None and background.anchor_kernel):
            others.append(path)
    return others


def _save_band(band: str, stars: BandStars, psf_set: PSFSet, psf_dir: str) -> None:
    os.makedirs(psf_dir, exist_ok=True)
    saved = psf_set.save(psf_dir, filename=stars.filename)
    _write_recipe_cards(saved, stars.cfg)
    # A rotation pool made from the former kernels would silently stay in use for training.
    stale_pool = os.path.join(psf_dir, f"euclid_psf_rotpool_{band}.fits")
    if os.path.isfile(stale_pool):
        os.remove(stale_pool)
        print(f"  ↻ removed stale rotation pool → {stale_pool}")
    print(f"  ✓ {band}: {psf_set.n} PSF(s), shape={psf_set.shape} "
          f"→ {saved}")


def merge_bands(
    bands: list[BandConfig], stars_by_band: dict[str, BandStars], clusters: StarClusters,
    cache: EpsfCache, psf_dir: str, reporter: Reporter,
) -> dict[str, bool]:
    """Write one multi-PSF FITS per band from the cache; returns which bands were written.

    A cluster is kept only if every band built it, so that its number is the same in every band.
    """
    print("=" * 50)
    n_clusters = len(clusters.members)
    built = [i for i in range(n_clusters) if all(cache.has(band, i) for band in stars_by_band)]
    if len(built) < n_clusters:
        print(f"  ⚠️  dropped {n_clusters - len(built)} cluster(s) that failed "
              f"in ≥1 band (kept numbering consistent across bands)")
    reporter.set_stage("merging cached ePSFs → per-band FITS")
    written = {}
    for band in (b.name for b in bands):
        written[band] = band in stars_by_band and bool(built)
        if band not in stars_by_band:
            continue
        if not built:
            reporter.error(f"{band}: no clusters survived in every band")
            print(f"  ✗ {band}: no clusters survived in every band")
            continue
        psf_set = PSFSet.from_psfs(
            [PSF.from_fits(cache.path(band, i)) for i in built],
            centroids=[clusters.centroids[i] for i in built] if clusters.centroids else None,
            n_stars=[clusters.star_counts[i] for i in built])
        _save_band(band, stars_by_band[band], psf_set, psf_dir)
    return written


def main() -> int:
    args = parse_args()
    reporter = Reporter.from_env()
    if args.cutout_size is not None and args.vis_pixels is not None:
        print("✗ Pass either --cutout-size or --vis-pixels, not both.")
        return 1
    if args.output_size is not None and args.output_size <= 0:
        print(f"✗ --output-size must be positive, got {args.output_size}.")
        return 1
    bands = [Config.get_band(name.strip()) for name in args.bands.split(",") if name.strip()]
    others = kernels_of_another_recipe(bands, args.recipe, args.psf_dir)
    if others and not args.overwrite:
        print(f"✗ {', '.join(others)} was not made with --recipe {args.recipe}. Write to another folder with "
              "--psf-dir, or replace the kernels on purpose with --overwrite.")
        return 1
    n_workers = max(1, int(args.max_procs))
    _print_settings(args, bands, n_workers)

    stars_by_band = load_bands(bands, args, reporter)
    if not stars_by_band:
        print("No bands had usable cutouts; nothing to build.")
        return 0
    clusters = cluster_common_stars(stars_by_band, args)
    if clusters is None:
        return 0

    cache = EpsfCache(args.cache_dir or os.path.join(args.psf_dir, ".epsf_cache"))
    signature = {
        "version": 1,
        "bands": list(stars_by_band),
        "output_size": odd_output_size(args.output_size),
        "stars_per_psf": int(args.stars_per_psf),
        "min_stars_per_psf": int(args.min_stars_per_psf),
        "clusters": [sorted(stars) for stars in clusters.members],
        "accepted_per_band": {band: len(stars.accepted) for band, stars in stars_by_band.items()},
    }
    if args.recipe != LEGACY:
        # A cache from before the recipes has no key, and its kernels are legacy ones.
        signature["recipe"] = EXTRACTION_RECIPES[args.recipe].record(list(stars_by_band))
    cache.prepare(signature)
    EpsfBuilds(stars_by_band, clusters, cache, reporter).run(n_workers)
    written = merge_bands(bands, stars_by_band, clusters, cache, args.psf_dir, reporter)

    print("Summary:")
    for name, ok in written.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"\n{sum(written.values())}/{len(written)} bands extracted; the forward model "
          "refuses a missing band unless --allow-gaussian-psf is given.")
    if not all(written.values()):
        print(f"  cache: kept at {cache.directory} — re-submit to resume the rest.")
    elif not args.keep_cache:
        cache.clear()
        print("  cache: cleared (all bands done).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
