"""Tests for :mod:`euclid_polish_lab.psf.star_clusters` and the per-PSF progress reporting
of ``scripts/extract_all_band_psfs.py``: the K-Means++ grouping of good stars
into ~N-sized clusters (one ePSF each), the catalog-position loader, and the
single monotonic ``set_step`` bar over every ePSF (cumulative across bands)."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import weakref

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.observability.reporter import Reporter
from euclid_polish.psf import PSF, PSFSet
from euclid_polish_lab.psf.psf_extractor import PSFExtractionConfig, PSFExtractor
from euclid_polish_lab.psf.star_clusters import cluster_star_indices, load_star_positions

gen = importlib.import_module("scripts.extract_all_band_psfs")


def test_extraction_defaults_reduce_region_count_fourfold(monkeypatch):
    monkeypatch.setattr("sys.argv", ["extract_all_band_psfs.py"])
    args = gen.parse_args()
    assert args.stars_per_psf == Config.PSF_STARS_PER_CLUSTER == 400
    assert args.min_stars_per_psf == Config.PSF_MIN_STARS_PER_CLUSTER == 200


def test_cluster_splits_into_round_n_over_k_groups():
    # 30 stars in 3 tight spatial blobs; N=10 → K=round(30/10)=3.
    # min_stars=5 so the (intended) 10-star clusters aren't merged.
    ids = list(range(30))
    positions = {i: (10.0 + (i // 10) * 0.5, 2.0 + (i % 10) * 1e-3)
                 for i in ids}
    clusters = cluster_star_indices(ids, positions, stars_per_psf=10,
                                        min_stars=5)
    assert len(clusters) == 3
    assert sorted(len(c) for c in clusters) == [10, 10, 10]
    # Every id assigned exactly once.
    flat = sorted(i for c in clusters for i in c)
    assert flat == ids


def test_cluster_enforces_min_stars_floor():
    """No cluster ends up below the min floor: one sparse far-away clump is
    merged into a neighbour rather than forming a tiny under-sampled PSF."""
    # 200 stars in a tight blob + 10 stars in a far-away clump.
    ids = list(range(210))
    positions = {}
    for i in range(200):
        positions[i] = (10.0 + (i % 20) * 1e-3, 2.0 + (i // 20) * 1e-3)
    for i in range(200, 210):
        positions[i] = (50.0 + (i - 200) * 1e-3, 40.0)     # far clump of 10
    clusters = cluster_star_indices(ids, positions, stars_per_psf=100,
                                        min_stars=50)
    assert all(len(c) >= 50 for c in clusters), [len(c) for c in clusters]
    # Every id still assigned exactly once.
    assert sorted(i for c in clusters for i in c) == ids


def test_cluster_returns_single_group_without_positions():
    ids = list(range(30))
    clusters = cluster_star_indices(ids, {}, stars_per_psf=10)
    assert len(clusters) == 1
    assert sorted(clusters[0]) == ids


def test_cluster_single_group_when_too_few_positioned():
    ids = list(range(30))
    positions = {0: (1.0, 2.0)}            # only one star has a position
    clusters = cluster_star_indices(ids, positions, stars_per_psf=10)
    assert len(clusters) == 1
    assert sorted(clusters[0]) == ids


def test_cluster_k_one_when_n_exceeds_count():
    ids = list(range(8))
    positions = {i: (10.0 + i * 0.01, 2.0) for i in ids}
    # 8 stars, N=100 → fewer than N positioned → one cluster.
    clusters = cluster_star_indices(ids, positions, stars_per_psf=100)
    assert len(clusters) == 1


def test_load_star_positions_reads_id_ra_dec(tmp_path):
    csv_path = tmp_path / "stars.csv"
    csv_path.write_text(
        "id,ra,dec,magnitude\n"
        "0,150.1,2.2,19.0\n"
        "1,150.2,2.3,20.0\n"
        "2,,,\n"                # malformed row is skipped
    )
    positions = load_star_positions(str(csv_path))
    assert positions[0] == pytest.approx((150.1, 2.2))
    assert positions[1] == pytest.approx((150.2, 2.3))
    assert 2 not in positions


def test_load_star_positions_missing_file_is_empty(tmp_path):
    assert load_star_positions(str(tmp_path / "nope.csv")) == {}


# ---------------------------------------------------------------------------
# Phase 1 (load_accepted_band) + common clustering + per-PSF reporting
# ---------------------------------------------------------------------------

class _FakeStar:
    def __init__(self, side=5):
        self.data = np.zeros((side, side), dtype=np.float32)


def test_validation_releases_each_star_array(monkeypatch):
    """The path-only validation API must not retain normalized star data."""
    refs = []

    def fake_load(self, path):
        image = np.ones((5, 5), dtype=np.float32)
        refs.append(weakref.ref(image))
        return image

    def fake_extract(self, image):
        star = _FakeStar()
        star.data = image
        return star

    monkeypatch.setattr(PSFExtractor, "load_cutout", fake_load)
    monkeypatch.setattr(PSFExtractor, "extract_psf_star_from_cutout",
                        fake_extract)
    ext = PSFExtractor()
    accepted = ext.extract_accepted_files(
        [(i, f"star-{i}.fits") for i in range(3)]
    )
    gc.collect()

    assert accepted == [(i, f"star-{i}.fits") for i in range(3)]
    assert all(ref() is None for ref in refs)


def _fake_args(tmp_path, **over):
    base = {
        "num_stars": None, "cutout_size": 64, "vis_pixels": None, "output_size": None,
        "psf_dir": str(tmp_path / "psf"), "stars_per_psf": 100, "min_stars_per_psf": 50,
        "stars_csv": str(tmp_path / "stars.csv"), "max_procs": 1,
        "bands": "VIS,Y_E", "cache_dir": None, "keep_cache": False,
        "recipe": "legacy", "overwrite": False}
    base.update(over)
    return argparse.Namespace(**base)


def test_load_accepted_band_returns_paths_and_gates_tqdm(tmp_path, monkeypatch):
    """Validation retains file paths, not star pixel arrays, and disables
    tqdm under a job (events path set)."""
    cutdir = tmp_path / "cutouts"
    cutdir.mkdir()
    monkeypatch.setattr(gen, "_cutout_dir_for_band", lambda b: str(cutdir))
    monkeypatch.setattr(PSFExtractor, "get_cutout_files",
                        lambda self, d, cutout_size=None:
                        [(i, f"f{i}") for i in range(9)])
    monkeypatch.setattr(PSFExtractor, "extract_accepted_files",
                        lambda self, files, max_procs=1: list(files))

    seen = {}
    orig_init = PSFExtractor.__init__

    def spy_init(self, config=None):
        seen["progress_bar"] = config.progress_bar if config else None
        orig_init(self, config)
    monkeypatch.setattr(PSFExtractor, "__init__", spy_init)

    # Job context (events path) → tqdm OFF.
    d = gen.load_accepted_band(Config.BAND_VIS, _fake_args(tmp_path),
                               Reporter(events_path=str(tmp_path / "j.events")))
    assert seen["progress_bar"] is False
    assert set(d.accepted) == set(range(9))
    assert d.accepted[0] == "f0"

    # Interactive (no events path) → tqdm ON.
    gen.load_accepted_band(Config.BAND_VIS, _fake_args(tmp_path),
                           Reporter(events_path=None))
    assert seen["progress_bar"] is True


def _write_cutouts(folder, size=21):
    """Cutouts of which one in five is usable, saturated, unreadable, empty or too small."""
    folder.mkdir()
    rows, columns = np.indices((size, size)) - size // 2
    star = np.exp(-0.5 * (rows**2 + columns**2) / 1.5**2).astype(np.float32)
    saturated = star.copy()
    saturated[size // 2 - 1:size // 2 + 2, size // 2 - 1:size // 2 + 2] = 0.0
    kinds = [star, saturated, None, np.zeros_like(star), star[:9, :9]]
    for number in range(20):
        path = folder / f"star_{number:04d}_{size}.fits"
        if kinds[number % 5] is None:
            path.write_bytes(b"not a FITS file")
        else:
            fits.PrimaryHDU(kinds[number % 5] * (1 + number)).writeto(path)


def test_a_pool_accepts_the_same_stars_and_says_the_same(tmp_path, monkeypatch, capsys):
    _write_cutouts(tmp_path / "cutouts")
    monkeypatch.setattr(gen, "_cutout_dir_for_band", lambda b: str(tmp_path / "cutouts"))

    def check(max_procs):
        band = gen.load_accepted_band(Config.BAND_VIS, _fake_args(tmp_path, cutout_size=21,
                                                                  max_procs=max_procs),
                                      Reporter(events_path=str(tmp_path / "j.events")))
        return band.accepted, capsys.readouterr().out

    alone, said_alone = check(1)
    # The patch holds in this process only, so it shows that the workers read the cutouts.
    monkeypatch.setattr(PSFExtractor, "load_cutout", lambda *a: pytest.fail("read by the parent"))
    pooled, said_pooled = check(2)
    assert list(pooled.items()) == list(alone.items()) and len(alone) == 4
    assert said_pooled == said_alone
    assert "rejected 4 stars" in said_alone and said_alone.count("Warning: Could not load") == 4


def test_one_worker_needs_no_pool(tmp_path, monkeypatch):
    _write_cutouts(tmp_path / "cutouts")
    from euclid_polish_lab.psf import psf_extractor
    monkeypatch.setattr(psf_extractor, "ProcessPoolExecutor",
                        lambda *a, **k: pytest.fail("a pool was started"))
    extractor = PSFExtractor(PSFExtractionConfig(psf_size=19, progress_bar=False))
    files = extractor.get_cutout_files(str(tmp_path / "cutouts"), cutout_size=21)
    assert len(extractor.extract_accepted_files(files, max_procs=1)) == 4


def test_build_cluster_psf_loads_only_cluster_files(monkeypatch):
    """``_build_cluster_psf`` loads the files for its one cluster and returns
    a PSF (EPSFBuilder stubbed)."""
    seen = {}
    def fake_extract(self, files):
        seen["files"] = files
        return [_FakeStar() for _ in files]
    monkeypatch.setattr(PSFExtractor, "extract_psf_stars_from_files",
                        fake_extract)
    monkeypatch.setattr(PSFExtractor, "build_epsf_from_stars",
                        lambda self, stars: (object(), None))
    monkeypatch.setattr(
        PSFExtractor, "psf_from_epsf",
        staticmethod(lambda epsf, scale:
                     PSF(data=np.full((5, 5), 1.0 / 25, np.float32),
                         pixel_scale=scale)))
    cfg = PSFExtractionConfig(psf_size=5, progress_bar=False)
    psf = gen._build_cluster_psf((cfg, 0.025,
                                  [(1, "one.fits"), (2, "two.fits")]))
    assert isinstance(psf, PSF)
    assert psf.pixel_scale == 0.025
    assert seen["files"] == [(1, "one.fits"), (2, "two.fits")]


def _patch_main(tmp_path, monkeypatch, accepts, idx_clusters, positions=None):
    """Stub load_accepted_band / clustering / build / args so ``main`` runs
    over fake data. ``accepts`` maps band name → set of accepted star ids."""
    def fake_band(band, args, reporter):
        return gen.BandStars(PSFExtractionConfig(), band.epsf_pixel_scale_arcsec, band.psf_fits_filename,
                             {i: f"{band.name}-{i}.fits" for i in accepts[band.name]})
    monkeypatch.setattr(gen, "load_accepted_band", fake_band)
    monkeypatch.setattr(gen, "load_star_positions",
                        lambda csv: positions if positions is not None
                        else {i: (10.0 + i * 0.01, 2.0) for i in range(6)})
    monkeypatch.setattr(gen, "cluster_star_indices",
                        lambda ids, pos, spp, min_stars=50: idx_clusters)
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E", max_procs=1))


def test_main_builds_shared_clusters_with_one_bar(tmp_path, monkeypatch):
    """All four bands share the clustering: 2 bands × 2 clusters build under one
    monotonic bar, and both bands are saved with identical (consistent)
    numbering + star counts."""
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])
    monkeypatch.setattr(gen, "_build_cluster_psf",
                        lambda payload: PSF(
                            data=np.full((5, 5), 1.0 / 25, np.float32),
                            pixel_scale=payload[1]))
    ev = tmp_path / "job.events"
    monkeypatch.setenv("EUCLID_POLISH_EVENTS_PATH", str(ev))
    assert gen.main() == 0

    steps = [json.loads(l)["value"] for l in ev.read_text().splitlines()
             if json.loads(l)["kind"] == "step"]
    build = [s["current"] for s in steps if s["total"] == 4]   # 2 bands × 2
    assert build == [0, 1, 2, 3, 4]

    from euclid_polish.psf import PSFSet
    vis = PSFSet.from_fits(str(tmp_path / "psf" / Config.BAND_VIS.psf_fits_filename))
    y_e = PSFSet.from_fits(str(tmp_path / "psf" / Config.get_band("Y_E").psf_fits_filename))
    assert vis.n == y_e.n == 2
    assert vis.n_stars == y_e.n_stars == [3, 3]    # same clustering → same counts


def test_main_clusters_only_all_band_common_stars(tmp_path, monkeypatch):
    """Only stars accepted in EVERY band are clustered/built — so a band's
    cluster ci is the same stars in every band."""
    # VIS accepts 0..3, Y_E accepts 2..5 → common = {2, 3}.
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": {0, 1, 2, 3}, "Y_E": {2, 3, 4, 5}},
                idx_clusters=[[0, 1]])             # one cluster of the 2 common
    built_sizes = []
    monkeypatch.setattr(gen, "_build_cluster_psf",
                        lambda payload: built_sizes.append(len(payload[2])) or
                        PSF(data=np.full((5, 5), 1.0 / 25, np.float32),
                            pixel_scale=payload[1]))
    monkeypatch.setenv("EUCLID_POLISH_EVENTS_PATH", str(tmp_path / "e.events"))
    assert gen.main() == 0

    assert built_sizes == [2, 2]                   # each band built the 2 common stars
    from euclid_polish.psf import PSFSet
    vis = PSFSet.from_fits(str(tmp_path / "psf" / Config.BAND_VIS.psf_fits_filename))
    assert vis.n == 1 and vis.n_stars == [2]


def test_successful_extraction_invalidates_stale_rotation_pools(
    tmp_path, monkeypatch,
):
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])
    monkeypatch.setattr(gen, "_build_cluster_psf",
                        lambda payload: PSF(
                            data=np.full((5, 5), 1.0 / 25, np.float32),
                            pixel_scale=payload[1]))
    psf_dir = tmp_path / "psf"
    psf_dir.mkdir()
    stale = [psf_dir / f"euclid_psf_rotpool_{name}.fits"
             for name in ("VIS", "Y_E")]
    for path in stale:
        path.write_bytes(b"old percentile-cut pool")

    assert gen.main() == 0
    assert all(not path.exists() for path in stale)


def test_resume_reuses_cached_epsfs(tmp_path, monkeypatch):
    """A time-limited job that is re-submitted resumes: cached (band, cluster)
    ePSFs are reused and only the missing one is rebuilt."""
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])
    calls = {"n": 0}

    def fake_build(payload):
        calls["n"] += 1
        return PSF(data=np.full((5, 5), 1.0 / 25, np.float32),
                   pixel_scale=payload[1])
    monkeypatch.setattr(gen, "_build_cluster_psf", fake_build)
    # keep the cache after the (successful) first run so we can resume
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E",
                                           max_procs=1, keep_cache=True))

    # Run 1 — builds all 4 (2 bands × 2 clusters); cache retained.
    assert gen.main() == 0
    assert calls["n"] == 4
    cache = tmp_path / "psf" / ".epsf_cache"
    cached = sorted(p.name for p in cache.glob("*_PSF*.fits"))
    assert len(cached) == 4

    # Simulate a stop that left one ePSF unbuilt: drop one cache slot.
    (cache / cached[0]).unlink()

    # Run 2 — only the missing one is rebuilt; both bands' FITS still written
    # with consistent numbering.
    calls["n"] = 0
    assert gen.main() == 0
    assert calls["n"] == 1                          # resumed, not restarted

    from euclid_polish.psf import PSFSet
    vis = PSFSet.from_fits(str(tmp_path / "psf" / Config.BAND_VIS.psf_fits_filename))
    y_e = PSFSet.from_fits(str(tmp_path / "psf" / Config.get_band("Y_E").psf_fits_filename))
    assert vis.n == y_e.n == 2


def test_changed_inputs_invalidate_cache(tmp_path, monkeypatch):
    """If the clustering/params change, the stale cache is dropped (no reuse of
    a kernel that no longer matches its (band, cluster) slot)."""
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])
    calls = {"n": 0}

    def fake_build(payload):
        calls["n"] += 1
        return PSF(data=np.full((5, 5), 1.0 / 25, np.float32),
                   pixel_scale=payload[1])
    monkeypatch.setattr(gen, "_build_cluster_psf", fake_build)
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E",
                                           max_procs=1, keep_cache=True))
    assert gen.main() == 0
    assert calls["n"] == 4

    # Re-cluster differently → signature changes → cache invalidated → rebuild.
    monkeypatch.setattr(gen, "cluster_star_indices",
                        lambda ids, pos, spp, min_stars=50: [[0, 1, 2, 3, 4, 5]])
    calls["n"] = 0
    assert gen.main() == 0
    assert calls["n"] == 2                          # 1 cluster × 2 bands, fresh


# ---------------------------------------------------------------------------
# Parallel build path: chunked, worker-recycled, resilient to a broken pool.
# Real subprocesses can't see monkeypatches (spawn), so we drive the SAME
# control flow through a synchronous in-process fake executor.
# ---------------------------------------------------------------------------

class _SyncFuture:
    def __init__(self, fn, *args):
        try:
            self._val, self._exc = fn(*args), None
        except BaseException as e:                  # capture, re-raise on result()
            self._val, self._exc = None, e

    def result(self):
        if self._exc is not None:
            raise self._exc
        return self._val


class _SyncPool:
    def __init__(self, *a, **k):                    # accepts max_tasks_per_child
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, *args):
        return _SyncFuture(fn, *args)


def _use_sync_pool(monkeypatch):
    monkeypatch.setattr(gen, "ProcessPoolExecutor", _SyncPool)
    monkeypatch.setattr(gen, "as_completed", lambda futs: list(futs))


def test_parallel_path_builds_all_bands(tmp_path, monkeypatch):
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])
    monkeypatch.setattr(gen, "_build_cluster_psf",
                        lambda payload: PSF(np.full((5, 5), 1.0 / 25, np.float32),
                                            pixel_scale=payload[1]))
    _use_sync_pool(monkeypatch)
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E", max_procs=4))
    assert gen.main() == 0
    from euclid_polish.psf import PSFSet
    vis = PSFSet.from_fits(str(tmp_path / "psf" / Config.BAND_VIS.psf_fits_filename))
    assert vis.n == 2


def test_parallel_path_resumes_after_pool_break(tmp_path, monkeypatch):
    """A worker death (BrokenProcessPool) doesn't lose the run: the lost task is
    retried in a fresh pool and every cluster still survives."""
    from concurrent.futures.process import BrokenProcessPool
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])
    calls = {"n": 0}

    def flaky(payload):
        calls["n"] += 1
        if calls["n"] == 1:                          # first build "kills" the pool
            raise BrokenProcessPool("simulated worker death")
        return PSF(np.full((5, 5), 1.0 / 25, np.float32), pixel_scale=payload[1])
    monkeypatch.setattr(gen, "_build_cluster_psf", flaky)
    _use_sync_pool(monkeypatch)
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E", max_procs=4))
    assert gen.main() == 0
    from euclid_polish.psf import PSFSet
    vis = PSFSet.from_fits(str(tmp_path / "psf" / Config.BAND_VIS.psf_fits_filename))
    y_e = PSFSet.from_fits(str(tmp_path / "psf" / Config.get_band("Y_E").psf_fits_filename))
    assert vis.n == y_e.n == 2                        # the failed one was retried


# ---------------------------------------------------------------------------
# --output-size: an even side is bumped down to odd (help-text contract)
# ---------------------------------------------------------------------------

def test_load_accepted_band_accepts_even_output_size(tmp_path, monkeypatch):
    """``--output-size 1024`` builds 1023² ePSFs instead of aborting the band
    on the extractor's config validation."""
    cutdir = tmp_path / "cutouts"
    cutdir.mkdir()
    monkeypatch.setattr(gen, "_cutout_dir_for_band", lambda b: str(cutdir))
    monkeypatch.setattr(PSFExtractor, "get_cutout_files",
                        lambda self, d, cutout_size=None: [(0, "f0")])
    monkeypatch.setattr(PSFExtractor, "extract_accepted_files",
                        lambda self, files, max_procs=1: list(files))
    d = gen.load_accepted_band(Config.BAND_VIS, _fake_args(tmp_path, output_size=1024),
                               Reporter(events_path=None))
    assert d is not None
    assert d.cfg.output_size == 1024
    assert d.cfg.effective_output_size == 1023


def test_cache_signature_records_the_built_odd_size(tmp_path, monkeypatch):
    """1024 and 1023 build the same kernels, so they share one cache signature."""
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2, 3, 4, 5]])
    monkeypatch.setattr(gen, "_build_cluster_psf",
                        lambda payload: PSF(np.full((5, 5), 1.0 / 25, np.float32),
                                            pixel_scale=payload[1]))
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E", max_procs=1,
                                           output_size=1024, keep_cache=True))
    assert gen.main() == 0
    sig = json.loads((tmp_path / "psf" / ".epsf_cache" / "signature.json").read_text())
    assert sig["output_size"] == 1023


def test_help_text_describes_odd_bump_and_band_major_chunks(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["extract_all_band_psfs.py", "--help"])
    with pytest.raises(SystemExit):
        gen.parse_args()
    text = " ".join(capsys.readouterr().out.split())
    assert "Even values are bumped down to odd (e.g. 1024 → 1023)" in text
    start = text.rindex("--max-procs MAX_PROCS")          # the option entry, not usage
    max_procs = text[start:text.index("--cache-dir CACHE_DIR", start)]
    assert "one at a time" not in max_procs        # bands are NOT built one at a time
    assert "band-major" in max_procs and "span two bands" in max_procs


def test_parallel_chunks_are_band_major_and_can_span_bands(tmp_path, monkeypatch):
    """Pending (band, cluster) builds run band-major in chunks of --max-procs,
    so a chunk can hold the last clusters of one band and the first of the
    next (what the --max-procs help describes)."""
    _patch_main(tmp_path, monkeypatch,
                accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1], [2, 3], [4, 5]])
    built = []

    def record(payload):
        built.append(payload[2][0][1].split("-")[0])        # band of the payload
        return PSF(np.full((5, 5), 1.0 / 25, np.float32), pixel_scale=payload[1])
    monkeypatch.setattr(gen, "_build_cluster_psf", record)

    batches = []

    class _RecordingPool(_SyncPool):
        def __init__(self, *a, **k):
            batches.append([])

        def submit(self, fn, *args):
            fut = _SyncFuture(fn, *args)
            batches[-1].append(built[-1])
            return fut
    monkeypatch.setattr(gen, "ProcessPoolExecutor", _RecordingPool)
    monkeypatch.setattr(gen, "as_completed", lambda futs: list(futs))
    monkeypatch.setattr(gen, "parse_args",
                        lambda: _fake_args(tmp_path, bands="VIS,Y_E", max_procs=2))
    assert gen.main() == 0
    assert batches == [["VIS", "VIS"], ["VIS", "Y_E"], ["Y_E", "Y_E"]]


def test_non_positive_output_size_is_rejected_up_front(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "parse_args", lambda: _fake_args(tmp_path, output_size=0))
    monkeypatch.setattr(gen, "load_accepted_band",
                        lambda *a: pytest.fail("no band is loaded for a bad --output-size"))
    assert gen.main() == 1


def test_the_recipe_reaches_the_settings_of_each_band(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "_cutout_dir_for_band", lambda b: str(tmp_path))
    monkeypatch.setattr(PSFExtractor, "get_cutout_files", lambda self, d, cutout_size=None: [(0, "f0")])
    monkeypatch.setattr(PSFExtractor, "extract_accepted_files", lambda self, files, max_procs=1: list(files))
    settings = {}
    for recipe in ("legacy", "corrected"):
        for band in Config.BANDS:
            stars = gen.load_accepted_band(band, _fake_args(tmp_path, recipe=recipe), Reporter(events_path=None))
            settings[recipe, band.name] = (stars.cfg.smoothing_kernel, stars.cfg.local_background is not None)
    assert {settings["legacy", band.name] for band in Config.BANDS} == {(None, False)}
    assert settings["corrected", "VIS"] == (None, True)
    assert {settings["corrected", name] for name in ("Y_E", "J_E", "H_E")} == {("quadratic", True)}


def test_a_corrected_run_is_recorded_and_does_not_reuse_legacy_kernels(tmp_path, monkeypatch):
    _patch_main(tmp_path, monkeypatch, accepts={"VIS": set(range(6)), "Y_E": set(range(6))},
                idx_clusters=[[0, 1, 2], [3, 4, 5]])

    def fake_band(band, args, reporter):
        config = PSFExtractionConfig(**gen.EXTRACTION_RECIPES[args.recipe].settings(band.name))
        return gen.BandStars(config, band.epsf_pixel_scale_arcsec, band.psf_fits_filename,
                             {i: f"{i}.fits" for i in range(6)})
    monkeypatch.setattr(gen, "load_accepted_band", fake_band)
    built = []

    def fake_build(payload):
        built.append(payload[0].smoothing_kernel)
        return PSF(data=np.full((5, 5), 1.0 / 25, np.float32), pixel_scale=payload[1],
                   signed=payload[0].local_background is not None)
    monkeypatch.setattr(gen, "_build_cluster_psf", fake_build)
    signature = tmp_path / "psf" / ".epsf_cache" / "signature.json"
    recipes = []
    for recipe in ("legacy", "corrected", "corrected"):
        monkeypatch.setattr(gen, "parse_args", lambda recipe=recipe: _fake_args(
            tmp_path, bands="VIS,Y_E", keep_cache=True, recipe=recipe, overwrite=True))
        assert gen.main() == 0
        recipes.append(json.loads(signature.read_text()).get("recipe"))
        header = fits.getheader(tmp_path / "psf" / "euclid_psf_Y.fits")
        assert header.get("SMOOTHK") == (None if recipe == "legacy" else "quadratic")
        assert header.get("LOCALSKY", False) is (recipe != "legacy")
        assert header.get("SIGNED", False) is (recipe != "legacy")
    # Legacy runs keep the signature they had before the recipes; the second corrected run finds its cache.
    assert recipes[0] is None
    assert recipes[1] == recipes[2] and recipes[1]["Y_E"]["smoothing_kernel"] == "quadratic"
    assert built == [None] * 4 + [None, None, "quadratic", "quadratic"]


@pytest.mark.parametrize(("first", "second"), [("legacy", "corrected"), ("corrected", "legacy")])
def test_kernels_of_another_recipe_are_replaced_only_when_asked(tmp_path, monkeypatch, capsys, first, second):
    """Records and live training read these files and the pools made from them."""
    folder = tmp_path / "psf"
    kernels = PSFSet.from_psfs([PSF(np.full((5, 5), 1.0 / 25, np.float32), 0.05)])
    for band in Config.BANDS[:2]:
        saved = kernels.save(str(folder), band.psf_fits_filename)
        config = PSFExtractionConfig(**gen.EXTRACTION_RECIPES[first].settings(band.name))
        gen._write_recipe_cards(saved, config)
    before = (folder / "euclid_psf_Y.fits").read_bytes()
    pool = folder / "euclid_psf_rotpool_Y_E.fits"
    pool.write_text("in use")
    options = {"bands": "VIS,Y_E", "recipe": second}
    monkeypatch.setattr(gen, "parse_args", lambda: _fake_args(tmp_path, **options))
    monkeypatch.setattr(gen, "load_bands", lambda *a: pytest.fail("the stars were read"))
    assert gen.main() == 1
    assert "--overwrite" in capsys.readouterr().out
    assert (folder / "euclid_psf_Y.fits").read_bytes() == before and pool.exists()

    monkeypatch.setattr(gen, "load_bands", lambda *a: {})
    for allowed in ({"recipe": first}, {"overwrite": True}, {"psf_dir": str(tmp_path / "other")}):
        monkeypatch.setattr(gen, "parse_args", lambda allowed=allowed: _fake_args(tmp_path, **{**options, **allowed}))
        assert gen.main() == 0
