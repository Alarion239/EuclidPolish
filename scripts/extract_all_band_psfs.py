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
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

# Cap per-process BLAS threads BEFORE numpy/scipy import. We run the ePSF
# builds in a process pool (``--max-procs`` workers, one (band, cluster) build
# each); without this each worker would spawn one BLAS thread per core,
# oversubscribing the CPUs the job allocates.
# ``setdefault`` honours an explicit override from the environment.
os.environ.setdefault("OMP_NUM_THREADS",      "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS",      "1")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import contextlib

import numpy as np
from sklearn.cluster import KMeans

from euclid_polish.config import BandConfig, Config
from euclid_polish.observability.reporter import Reporter
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.psf_extractor import (
    PSFExtractionConfig,
    PSFExtractor,
    odd_output_size,
)


def _cutout_dir_for_band(band: BandConfig) -> str:
    """Return the current per-band cutout directory."""
    return Config.cutout_dir_for_band(
        band.name,
        root=os.path.join(Config.DEFAULT_OUTPUT_DIR, "cutouts"),
    )


def _load_star_positions(stars_csv: str) -> dict[int, tuple[float, float]]:
    """Map star ``id → (ra, dec)`` from the catalog CSV.

    Used to spatially cluster the stars accepted in every band before
    extraction. Returns an empty dict if the file is missing — callers then
    fall back to a single ePSF per band from all common stars (the old
    behaviour).
    """
    if not os.path.isfile(stars_csv):
        return {}
    positions: dict[int, tuple[float, float]] = {}
    with open(stars_csv) as fh:
        for row in csv.DictReader(fh):
            try:
                positions[int(row["id"])] = (float(row["ra"]), float(row["dec"]))
            except (KeyError, ValueError, TypeError):
                continue
    return positions


def _merge_small_clusters(
    clusters: list[list[int]],
    coord_by_idx: dict[int, np.ndarray],
    min_stars: int,
) -> list[list[int]]:
    """Merge any cluster smaller than ``min_stars`` into its nearest
    neighbour (by centroid) until every cluster meets the floor or only one
    remains. Guarantees ≥ ``min_stars`` per cluster whenever the total
    allows it (a single field with < min_stars stars stays as one cluster)."""
    clusters = [list(c) for c in clusters]

    def centroid(c: list[int]) -> np.ndarray:
        return np.mean([coord_by_idx[i] for i in c], axis=0)

    while len(clusters) > 1:
        sizes = [len(c) for c in clusters]
        s = int(np.argmin(sizes))
        if sizes[s] >= min_stars:
            break
        cs = centroid(clusters[s])
        nearest, best = None, None
        for j, c in enumerate(clusters):
            if j == s:
                continue
            d = float(np.sum((centroid(c) - cs) ** 2))
            if best is None or d < best:
                best, nearest = d, j
        clusters[nearest].extend(clusters[s])
        del clusters[s]
    return clusters


def cluster_star_indices(
    ids: list[int],
    positions: dict[int, tuple[float, float]],
    stars_per_psf: int,
    *,
    min_stars: int = Config.PSF_MIN_STARS_PER_CLUSTER,
) -> list[list[int]]:
    """Group the ``ids`` into spatially-coherent clusters of ~``stars_per_psf``.

    K = max(1, round(n / stars_per_psf)) clusters via K-Means++ on the sky
    positions (RA scaled by cos(dec₀) so Euclidean distance ≈ angular
    separation), then any cluster smaller than ``min_stars`` is merged into
    its nearest neighbour — so the average is ~``stars_per_psf`` but no ePSF
    is ever built from fewer than ``min_stars`` stars (noisy under-sampled
    PSFs). Returns a list of clusters, each a list of positions *into*
    ``ids`` (so callers can index their parallel star list).

    Stars without a catalog position are dropped. With < ``stars_per_psf``
    positioned stars, or no positions at all, returns a single cluster of
    every index (one ePSF, the old behaviour).
    """
    pts = []
    keep = []
    for i, sid in enumerate(ids):
        pos = positions.get(sid)
        if pos is not None:
            keep.append(i)
            pts.append(pos)
    if len(keep) < max(1, int(stars_per_psf)):
        # Too few positioned stars to split — one ePSF from everything.
        return [list(range(len(ids)))]

    arr = np.asarray(pts, dtype=np.float64)
    dec0 = float(np.mean(arr[:, 1]))
    scaled = np.column_stack([
        arr[:, 0] * math.cos(math.radians(dec0)),
        arr[:, 1],
    ])
    k = max(1, round(len(keep) / float(stars_per_psf)))
    if k == 1:
        return [list(keep)]
    labels = KMeans(
        n_clusters=k, init="k-means++", n_init=10, random_state=0,
    ).fit_predict(scaled)
    clusters: list[list[int]] = [[] for _ in range(k)]
    for local_i, lab in enumerate(labels):
        clusters[int(lab)].append(keep[local_i])
    clusters = [c for c in clusters if c]
    # Enforce the per-cluster floor (merge under-sized clusters).
    coord_by_idx = {keep[j]: scaled[j] for j in range(len(keep))}
    return _merge_small_clusters(clusters, coord_by_idx, int(min_stars))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-stars", type=int, default=None,
                    help="Optional cap on stars considered per band "
                         "(default: use ALL good cutouts). The stars are then "
                         "clustered into groups of --stars-per-psf.")
    ap.add_argument("--stars-per-psf", type=int,
                    default=Config.PSF_STARS_PER_CLUSTER,
                    help="Target (average) stars per extracted PSF (N). The "
                         "band's good stars are K-Means++ clustered by sky "
                         "position into K=round(n_good/N) groups, one ePSF "
                         "each. 3200 good stars at N=400 → ~8 PSFs. Default "
                         f"{Config.PSF_STARS_PER_CLUSTER}.")
    ap.add_argument("--min-stars-per-psf", type=int,
                    default=Config.PSF_MIN_STARS_PER_CLUSTER,
                    help="Hard floor on stars per cluster: clusters smaller "
                         "than this are merged into their nearest neighbour, "
                         "so no ePSF is built from too few (noisy) stars. "
                         f"Default {Config.PSF_MIN_STARS_PER_CLUSTER}.")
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
    ap.add_argument("--max-procs", type=int, default=4,
                    help="Parallel ePSF (cluster) builds — set to the number "
                         "of allocated CPUs. Every pending (band, cluster) "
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


def _prepare_cache(cache_dir: str, signature: dict, reporter: Reporter) -> None:
    """Make the cache dir ready and invalidate it if the inputs changed.

    The cache is keyed implicitly on ``signature`` (cluster membership +
    extraction params). If a stored signature differs (params changed, more
    cutouts downloaded, different clustering), any stale ``*_PSF*.fits`` are
    cleared so we never reuse a kernel that no longer corresponds to its
    (band, cluster) slot. A matching signature → resume from what's there.
    """
    os.makedirs(cache_dir, exist_ok=True)
    sig_path = os.path.join(cache_dir, "signature.json")
    old = None
    if os.path.isfile(sig_path):
        try:
            with open(sig_path) as f:
                old = json.load(f)
        except (OSError, json.JSONDecodeError):
            old = None
    if old != signature:
        for f in glob.glob(os.path.join(cache_dir, "*_PSF*.fits")):
            with contextlib.suppress(OSError):
                os.remove(f)
        with open(sig_path, "w") as f:
            json.dump(signature, f, indent=2, sort_keys=True)
        if old is not None:
            print("  cache: inputs changed → cleared stale ePSF cache")
    else:
        n = len(glob.glob(os.path.join(cache_dir, "*_PSF*.fits")))
        if n:
            print(f"  cache: resuming — {n} ePSF(s) already built")


def load_accepted_band(
    band: BandConfig, args: argparse.Namespace, reporter: Reporter,
) -> dict | None:
    """Load one band's cutouts and reject saturated/edge stars.

    Returns ``{cfg, scale, filename, accepted}`` where ``accepted`` is
    ``{star_id: filepath}`` for every star that passes the checks, or ``None``
    to skip the band (no cutouts / no usable stars). Each image is released
    immediately after validation; no star stamps are retained here. No
    clustering here — the clustering is done ONCE on the stars common to all
    bands, so cluster numbering is shared (see :func:`main`)."""
    cutout_dir = _cutout_dir_for_band(band)

    if args.vis_pixels is not None:
        arcsec = args.vis_pixels * Config.BAND_VIS.pixel_scale_lr_arcsec
        cutout_size = band.cutout_size_for_arcsec(arcsec)
    elif args.cutout_size is not None:
        cutout_size = args.cutout_size
    else:
        cutout_size = Config.DEFAULT_CUTOUT_SIZE

    print(f"=== {band.name} ===")
    print(f"  cutouts:     {cutout_dir}")
    print(f"  cutout-size: {cutout_size} px (native)")
    if not os.path.isdir(cutout_dir):
        reporter.warn(f"{band.name}: cutout directory not found — skipping")
        print(f"  ⚠️  cutout directory not found — skipping. "
              f"Run the cutout downloader for band={band.name} first.")
        return None

    # ``psf_size`` is the *native* centred crop EPSFBuilder receives from each
    # star (the natural EPSF grid is ``psf_size × ovs + 1``).
    psf_size = cutout_size - 1 if cutout_size % 2 == 0 else cutout_size - 2
    # tqdm only when interactive; under SLURM (events path set) the Reporter
    # drives the UI bar, so per-iteration tqdm would just flood the .err log.
    cfg = PSFExtractionConfig(
        progress_bar=(reporter.events_path is None),
        psf_size=psf_size,
        output_size=args.output_size,
        oversampling=band.epsf_oversampling,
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
    accepted = extractor.extract_accepted_files(selected)
    if not accepted:
        reporter.warn(f"{band.name}: no usable (non-saturated) stars — skipping")
        print("  ⚠️  no usable stars after saturation/edge rejection — skipping.")
        return None
    print(f"  accepted {len(accepted)} good stars")
    return {
        "cfg":      cfg,
        "scale":    band.epsf_pixel_scale_arcsec,
        "filename": band.psf_fits_filename,
        # File references only. Star pixels are reloaded later, for one PSF
        # cluster at a time, and released as soon as that PSF is built.
        "accepted": dict(accepted),
    }


def _build_cluster_psf(payload):
    """Worker: load and build ONE cluster's ePSF.

    Top-level + picklable. ``payload`` is
    ``(cfg, epsf_pixel_scale, cutout_files)``. Only this PSF's files are
    loaded, and its extracted stars are released before the worker returns.
    Returns a :class:`PSF` (picklable). EPSFBuilder runs
    single-threaded (BLAS capped at the module top), so N workers use N cores.
    """
    cfg, scale, cutout_files = payload
    extractor = PSFExtractor(cfg)
    stars = extractor.extract_psf_stars_from_files(cutout_files)
    epsf, fitted_stars = extractor.build_epsf_from_stars(stars)
    psf = extractor.psf_from_epsf(epsf, scale)
    del fitted_stars, epsf, stars
    return psf


def main() -> int:
    args = parse_args()
    reporter = Reporter.from_env()
    if args.cutout_size is not None and args.vis_pixels is not None:
        print("✗ Pass either --cutout-size or --vis-pixels, not both.")
        return 1
    if args.output_size is not None and args.output_size <= 0:
        print(f"✗ --output-size must be positive, got {args.output_size}.")
        return 1
    requested = [name.strip() for name in args.bands.split(",") if name.strip()]
    bands = [Config.get_band(name) for name in requested]
    n_workers = max(1, int(args.max_procs))
    # The ePSF side actually built: an even --output-size is bumped down to odd.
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
    print(f"  workers      = {n_workers} parallel ePSF builds\n")

    # Phase 1 — validate each band one star at a time. Only IDs and paths
    # survive this phase; image arrays are released after each check.
    reporter.set_stage("validating stars one at a time")
    band_data: dict[str, dict] = {}
    for bi, band in enumerate(bands, start=1):
        d = load_accepted_band(band, args, reporter)
        if d is not None:
            band_data[band.name] = d
        reporter.set_step(bi, len(bands), f"validated {band.name}")
        print()
    if not band_data:
        print("No bands had usable cutouts; nothing to build.")
        return 0

    # Cluster ONCE on the stars accepted in ALL present bands, so every band's
    # ePSFs share the same clustering + numbering (cluster ci = the same stars,
    # same field region, in every band — required for the cross-band-consistent
    # generation sampler).
    present = [b.name for b in bands if b.name in band_data]      # band order
    common = set.intersection(*(set(band_data[b]["accepted"]) for b in present))
    print(f"{len(common)} star(s) valid in all {len(present)} band(s) "
          f"{present}")
    positions = _load_star_positions(args.stars_csv)
    common_pos = sorted(i for i in common if i in positions) if positions else []
    if common_pos:
        idx_clusters = cluster_star_indices(
            common_pos, positions, args.stars_per_psf,
            min_stars=args.min_stars_per_psf)
        clusters = [[common_pos[i] for i in c] for c in idx_clusters if c]
    elif common:
        print("  ⚠️  no catalog positions for the common stars — one shared "
              "ePSF per band from all common stars.")
        clusters = [sorted(common)]
    else:
        print("No stars are valid in every band; nothing to build.")
        return 0

    n_clusters = len(clusters)
    star_counts = [len(c) for c in clusters]
    centroids: list[tuple[float, float]] = []
    for c in clusters:
        pts = [positions[i] for i in c if i in positions]
        centroids.append((float(np.mean([p[0] for p in pts])),
                          float(np.mean([p[1] for p in pts]))) if pts
                         else (float("nan"), float("nan")))
    have_centroids = bool(positions) and all(
        np.isfinite(a) and np.isfinite(b) for a, b in centroids)
    print(f"{n_clusters} shared cluster(s) (target {args.stars_per_psf}/PSF, "
          f"min {args.min_stars_per_psf}): sizes {star_counts}\n")

    # ── Per-(band, cluster) ePSF cache → resumable + low-memory. Each kernel
    # is flushed to disk the moment it's built (so a re-submitted, time-limited
    # job skips what's done), and the final per-band FITS is merged from the
    # cache — we never hold all K×B kernels in RAM at once.
    cache_dir = args.cache_dir or os.path.join(args.psf_dir, ".epsf_cache")
    signature = {
        "version": 1,
        "bands": present,
        "output_size": out_side,
        "stars_per_psf": int(args.stars_per_psf),
        "min_stars_per_psf": int(args.min_stars_per_psf),
        "clusters": [sorted(int(i) for i in c) for c in clusters],
        "accepted_per_band": {b: len(band_data[b]["accepted"]) for b in present},
    }
    _prepare_cache(cache_dir, signature, reporter)

    def _cache_path(band_name: str, ci: int) -> str:
        return os.path.join(cache_dir, f"{band_name}_PSF{ci:03d}.fits")

    # Drop the now-unused (non-common) file references.
    used = set().union(*clusters)
    for b in present:
        band_data[b]["accepted"] = {i: band_data[b]["accepted"][i]
                                    for i in used if i in band_data[b]["accepted"]}

    # Phase 2 — build only the not-yet-cached (band, cluster) ePSFs, flushing
    # each to the cache the instant it's built. Resilient + memory-bounded:
    #   * workers are recycled after each build (max_tasks_per_child=1) so a
    #     worker can't accumulate RAM across PSFs and OOM the job — the big
    #     511×511 ePSF builds were exhausting a worker, killing it, and (since
    #     one dead worker breaks the whole pool) dumping the entire batch;
    #   * builds run in chunks, so we never pickle every payload at once;
    #   * if the pool still breaks (worker OOM-killed / crashes), we rebuild it
    #     and resume from the on-disk cache — a single death no longer loses the
    #     run; only the in-flight kernels are retried.
    all_pairs = [(bn, ci) for bn in present for ci in range(n_clusters)]
    pending = [(bn, ci) for bn, ci in all_pairs
               if not os.path.isfile(_cache_path(bn, ci))]
    total = len(all_pairs)
    done = total - len(pending)                    # cached ones already built
    reporter.set_stage(f"building {len(pending)} ePSF(s) ({done} cached) "
                       f"on {n_workers} worker(s)")
    reporter.set_step(done, total, "building ePSFs")

    def _flush(band_name: str, ci: int, psf) -> None:
        """Write a built kernel to its cache slot. Only
        successes advance the bar; failures are left to be retried."""
        nonlocal done
        ok = psf is not None
        if ok:
            psf.save(cache_dir, os.path.basename(_cache_path(band_name, ci)))
            done += 1
        reporter.set_step(done, total, f"{band_name}: PSF {ci}")
        print(f"[{done}/{total}] {band_name} PSF {ci}"
              f"{'' if ok else ' (FAILED, will retry)'}", flush=True)

    def _payload(bn: str, ci: int):
        return (band_data[bn]["cfg"], band_data[bn]["scale"],
                [(i, band_data[bn]["accepted"][i]) for i in clusters[ci]])

    if n_workers <= 1:
        for bn, ci in pending:
            try:
                psf = _build_cluster_psf(_payload(bn, ci))
            except Exception as e:
                reporter.warn(f"{bn} cluster {ci} failed: "
                              f"{type(e).__name__}: {e}")
                psf = None
            _flush(bn, ci, psf)
            del psf
    else:
        # Keep only one cluster per worker in flight. Each worker loads only
        # that cluster's files and exits after the PSF is cached, releasing
        # EPSFBuilder's fitted-star arrays before another cluster is loaded.
        chunk = n_workers
        stalls = 0
        while pending:
            before = len(pending)
            batch = pending[:chunk]
            try:
                # Recycle each worker after one build so memory can't grow.
                pool = ProcessPoolExecutor(max_workers=n_workers,
                                           max_tasks_per_child=1)
            except TypeError:                      # Python < 3.11
                pool = ProcessPoolExecutor(max_workers=n_workers)
            with pool:
                futmap = {pool.submit(_build_cluster_psf, _payload(bn, ci)): (bn, ci)
                          for bn, ci in batch}
                for fut in as_completed(futmap):
                    bn, ci = futmap[fut]
                    try:
                        psf = fut.result()
                    except Exception as e:         # incl. BrokenProcessPool
                        reporter.warn(f"{bn} cluster {ci} failed: "
                                      f"{type(e).__name__}: {e}")
                        psf = None
                    _flush(bn, ci, psf)
                    del psf
            # Re-derive what's left from the cache: successes (flushed) drop
            # out; a broken pool's lost tasks stay and get retried in a fresh
            # pool next round.
            pending = [(bn, ci) for bn, ci in pending
                       if not os.path.isfile(_cache_path(bn, ci))]
            if len(pending) >= before:
                stalls += 1
                reporter.warn(f"ePSF build made no progress (attempt {stalls}) "
                              "— the worker pool likely OOM-died")
                if stalls >= 2:
                    reporter.error("giving up on the remaining ePSF(s) after "
                                   "repeated pool failures; lower the CPU count, "
                                   "raise --mem, or reduce the output size")
                    break
            else:
                stalls = 0

    # Phase 3 — a cluster survives only if EVERY present band built it, so the
    # saved PSFSets keep identical numbering (cluster ci ↔ same stars in all
    # bands). Save one PSFSet per band over the surviving clusters.
    print("=" * 50)
    # A cluster survives only if EVERY present band has it cached (built), so
    # the saved PSFSets keep identical numbering across bands.
    survive = [ci for ci in range(n_clusters)
               if all(os.path.isfile(_cache_path(bn, ci)) for bn in present)]
    if len(survive) < n_clusters:
        print(f"  ⚠️  dropped {n_clusters - len(survive)} cluster(s) that failed "
              f"in ≥1 band (kept numbering consistent across bands)")
    reporter.set_stage("merging cached ePSFs → per-band FITS")
    succeeded = []
    for band in bands:
        if band.name not in present:
            succeeded.append((band.name, False))
            continue
        # Read this band's surviving kernels back from the cache (only one
        # band's worth of kernels is ever in RAM here).
        psfs = [PSF.from_fits(_cache_path(band.name, ci)) for ci in survive]
        if not psfs:
            reporter.error(f"{band.name}: no clusters survived in every band")
            print(f"  ✗ {band.name}: no clusters survived in every band")
            succeeded.append((band.name, False))
            continue
        psf_set = PSFSet.from_psfs(
            psfs,
            centroids=[centroids[ci] for ci in survive] if have_centroids else None,
            n_stars=[star_counts[ci] for ci in survive])
        os.makedirs(args.psf_dir, exist_ok=True)
        saved = psf_set.save(args.psf_dir, filename=band_data[band.name]["filename"])
        # Rotation pools are derivatives of these source kernels. Leaving an
        # old pool in place would make on-the-fly training silently keep using
        # the former percentile-cut wings after a successful re-extraction.
        stale_pool = os.path.join(
            args.psf_dir, f"euclid_psf_rotpool_{band.name}.fits",
        )
        if os.path.isfile(stale_pool):
            os.remove(stale_pool)
            print(f"  ↻ removed stale rotation pool → {stale_pool}")
        print(f"  ✓ {band.name}: {psf_set.n} PSF(s), shape={psf_set.shape} "
              f"→ {saved}")
        succeeded.append((band.name, True))

    print("Summary:")
    for name, ok in succeeded:
        print(f"  {'✓' if ok else '✗'} {name}")
    n_ok = sum(1 for _, ok in succeeded if ok)
    print(f"\n{n_ok}/{len(succeeded)} bands extracted; the forward model "
          "refuses a missing band unless --allow-gaussian-psf is given.")

    # Reclaim the cache once every requested band's final FITS is written.
    # On a partial run we keep it so the next submit resumes.
    all_done = n_ok == len(succeeded)
    if all_done and not args.keep_cache:
        for f in glob.glob(os.path.join(cache_dir, "*_PSF*.fits")):
            with contextlib.suppress(OSError):
                os.remove(f)
        for extra in (os.path.join(cache_dir, "signature.json"),):
            with contextlib.suppress(OSError):
                os.remove(extra)
        with contextlib.suppress(OSError):
            os.rmdir(cache_dir)
        print("  cache: cleared (all bands done).")
    elif not all_done:
        print(f"  cache: kept at {cache_dir} — re-submit to resume the rest.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
