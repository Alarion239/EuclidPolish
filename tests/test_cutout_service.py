"""Cutout server (services/cutout) against a fake bucket of synthetic MER tiles."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest

aiohttp = pytest.importorskip("aiohttp")
fits = pytest.importorskip("astropy.io.fits")
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "cutout"))
import cutout_server as cs  # noqa: E402
import sr_cache  # noqa: E402
from disk_cache import DiskCache  # noqa: E402

from euclid_polish.config import Config  # noqa: E402

TILE = "102158892"
W, H = 300, 200                       # non-square, so swapped axes would show
MULTI, DEEP = "101373263", "101833452"
MAGZERO = {"VIS": 24.6, "Y_E": 29.8, "J_E": 29.9, "H_E": 30.0}


def _fits_bytes(data: np.ndarray, band: str, ppoid: str = "MER_ProcessTile_EUCLID_2.0.23-DATA_RELEASE-x",
                dataset: str = "Q1_R1") -> bytes:
    hdr = fits.Header()
    hdr["EQUINOX"] = 2000.0
    hdr["RADESYS"] = ("ICRS", "Astrometric system")
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    hdr["CRVAL1"], hdr["CRVAL2"] = 270.93008130, 65.5
    hdr["CRPIX1"], hdr["CRPIX2"] = 150, 100
    hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -2.7777777778e-05, 0.0, 0.0, 2.7777777778e-05
    hdr["MAGZERO"] = (MAGZERO[band], "AB zeropoint")
    hdr["FILTER"] = ("it's " + band, "quote escape")
    hdr["DATASETR"] = dataset
    hdr["PPOID"] = ppoid
    for i in range(60):               # push the header past one 2880-byte block
        hdr[f"PAD{i:03d}"] = (i, "padding card")
    buf = io.BytesIO()
    fits.PrimaryHDU(data.astype(">f4"), header=hdr).writeto(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def tile_files():
    rng = np.random.default_rng(3)
    files, arrays = {}, {}
    for band, inst, token in cs.BANDS:
        arrays[band] = rng.normal(0, 1, (H, W)).astype(np.float32)
        key = f"q1/MER/{TILE}/{inst}/EUC_MER_{token}_TILE{TILE}-ABC123_20241025T000000Z_00.00.fits"
        files[key] = _fits_bytes(arrays[band], band)
        decoy = f"q1/MER/{TILE}/{inst}/EUC_MER_{token}-RMS_TILE{TILE}-DEF456_20241025T000000Z_00.00.fits"
        files[decoy] = b"not this one"
    # DR1-style tiles with several runs: MULTI has two Wide Survey runs and a newer
    # deep one (the newest Wide run must win); DEEP has only a deep run.
    for band, inst, token in cs.BANDS:
        for tile, runs in ((MULTI, (("20250101T000000.0", "DATA_RELEASE", 1.0),
                                    ("20250601T000000.0", "DATA_RELEASE", 2.0),
                                    ("20250901T000000.0", "DATA_RELEASE_DEEP", 3.0))),
                           (DEEP, (("20250901T000000.0", "DATA_RELEASE_DEEP", 4.0),))):
            for stamp, plan, value in runs:
                key = f"dr1/MER/{tile}/{inst}/EUC_MER_{token}_TILE{tile}-{plan[-4:]}_{stamp}Z_00.00.fits"
                files[key] = _fits_bytes(np.full((H, W), value, np.float32), band,
                                         ppoid=f"MER_ProcessTile_EUCLID_2.0.32-{plan}-y", dataset="DR1_R2")
    return files, arrays


def _fake_bucket(files: dict[str, bytes], gets: list | None = None) -> web.Application:
    """S3 stand-in: ListObjectsV2 (2 keys per page, so paging is exercised) and Range GET
    (each one's key appended to ``gets`` when given)."""
    async def listing(request):
        prefix = request.query.get("prefix", "")
        keys = sorted(k for k in files if k.startswith(prefix))
        start = int(request.query.get("continuation-token", "0"))
        page = keys[start:start + 2]
        more = start + 2 < len(keys)
        xml = ('<?xml version="1.0" encoding="UTF-8"?>'
               '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
               + "".join(f"<Contents><Key>{escape(k)}</Key></Contents>" for k in page)
               + f"<IsTruncated>{'true' if more else 'false'}</IsTruncated>"
               + (f"<NextContinuationToken>{start + 2}</NextContinuationToken>" if more else "")
               + "</ListBucketResult>")
        return web.Response(text=xml, content_type="application/xml")

    async def get(request):
        if gets is not None:
            gets.append(request.match_info["key"])
        body = files.get(request.match_info["key"])
        if body is None:
            return web.Response(status=404)
        lo, hi = request.headers["Range"].removeprefix("bytes=").split("-")
        part = body[int(lo):int(hi) + 1]
        return web.Response(status=206, body=part,
                            headers={"Content-Range": f"bytes {lo}-{int(lo) + len(part) - 1}/{len(body)}"})

    app = web.Application()
    app.router.add_get("/", listing)
    app.router.add_get("/{key:.+}", get)
    return app


def _with_client(tile_files, check, *, sr=None, max_cutout=128, cutouts=None, gets=None):
    files, arrays = tile_files

    async def main():
        async with TestServer(_fake_bucket(files, gets)) as bucket:
            app = cs.create_app(str(bucket.make_url("")), origins=["*"], concurrency=8,
                                max_cutout=max_cutout, sr=sr, cutouts=cutouts)
            async with TestClient(TestServer(app)) as client:
                await check(client, arrays)

    asyncio.run(main())


def test_interior_cutout_matches_the_fits_pixels(tile_files):
    async def check(client, arrays):
        resp = await client.get("/v1/cutout", params={"tile": TILE, "x0": 37, "y0": 11, "w": 64, "h": 40})
        assert resp.status == 200
        assert resp.headers["Access-Control-Allow-Origin"] == "*"
        assert resp.headers["Content-Type"] == cs.CONTENT_TYPE
        meta, cube = cs.decode_frame(await resp.read())
        assert cube.shape == (4, 40, 64)
        for i, (band, _, _) in enumerate(cs.BANDS):
            np.testing.assert_array_equal(cube[i], arrays[band][11:51, 37:101])
            entry = meta["bands"][i]
            assert entry["band"] == band and entry["magzero"] == MAGZERO[band]
            assert entry["to_electrons"] == pytest.approx(
                10 ** ((Config.get_band(band).sim_zeropoint_e - MAGZERO[band]) / 2.5), rel=1e-12)
        assert (meta["wcs"]["CRPIX1"], meta["wcs"]["CRPIX2"]) == (150 - 37, 100 - 11)
        assert meta["wcs"]["CTYPE1"] == "RA---TAN"

    _with_client(tile_files, check)


def test_window_over_the_tile_edge_is_nan_outside(tile_files):
    async def check(client, arrays):
        resp = await client.get("/v1/cutout", params={"tile": TILE, "x0": W - 20, "y0": -10, "size": 32})
        meta, cube = cs.decode_frame(await resp.read())
        assert (meta["w"], meta["h"]) == (32, 32)
        assert np.isnan(cube[:, :10, :]).all() and np.isnan(cube[:, :, 20:]).all()
        np.testing.assert_array_equal(cube[2, 10:, :20], arrays["J_E"][0:22, W - 20:W])

    _with_client(tile_files, check)


def test_tile_info_lists_the_four_bands(tile_files):
    async def check(client, _arrays):
        resp = await client.get(f"/v1/tile/{TILE}")
        info = await resp.json()
        assert [b["band"] for b in info["bands"]] == ["VIS", "Y_E", "J_E", "H_E"]
        assert all((b["width"], b["height"]) == (W, H) for b in info["bands"])
        assert all("-RMS_" not in b["key"] for b in info["bands"])

    _with_client(tile_files, check)


def test_header_is_the_band_files_own(tile_files):
    files, _ = tile_files

    async def check(client, _arrays):
        resp = await client.get("/v1/header", params={"tile": TILE, "band": "J_E"})
        assert resp.status == 200
        text = await resp.text()
        name = resp.headers["X-Euclid-File"]
        assert "BGSUB-MOSAIC-NIR-J_" in name and "X-Euclid-File" in resp.headers["Access-Control-Expose-Headers"]
        raw = next(v for k, v in files.items() if k.endswith("/" + name))
        assert len(text) % 80 == 0 and text.endswith("END".ljust(80))
        assert text.encode() == raw[:len(text)]                     # verbatim, through END
        assert fits.Header.fromstring(text)["MAGZERO"] == MAGZERO["J_E"]
        assert (await client.get("/v1/header", params={"tile": TILE, "band": "K"})).status == 400

    _with_client(tile_files, check)


@pytest.mark.parametrize("params, status", [
    ({"tile": "../etc", "x0": 0, "y0": 0, "size": 8}, 400),
    ({"tile": TILE, "x0": 0, "y0": 0, "size": 129}, 400),        # over max_cutout
    ({"tile": TILE, "x0": "a", "y0": 0, "size": 8}, 400),
    ({"tile": TILE, "x0": W, "y0": 0, "size": 8}, 400),          # no overlap
    ({"tile": "999999999", "x0": 0, "y0": 0, "size": 8}, 404),
])
def test_bad_requests(tile_files, params, status):
    async def check(client, _arrays):
        resp = await client.get("/v1/cutout", params=params)
        assert resp.status == status
        assert resp.headers["Access-Control-Allow-Origin"] == "*"

    _with_client(tile_files, check)


def test_header_parser_reads_astropy_headers(tile_files):
    files, _ = tile_files
    raw = next(v for k, v in files.items() if "BGSUB-MOSAIC-VIS_" in k)
    cards = cs.parse_header_cards(raw)
    assert cards["NAXIS1"] == W and cards["BITPIX"] == -32 and cards["MAGZERO"] == 24.6
    assert cards["FILTER"] == "it's VIS"
    assert cs.parse_header_cards(raw[:2880]) is None      # END is in block 2


def test_server_zeropoints_match_the_band_config():
    assert {b.name: b.sim_zeropoint_e for b in Config.BANDS} == pytest.approx(cs.SIM_ZEROPOINT_E, abs=1e-12)


def test_viewer_page_is_served_cross_origin_isolated(tile_files):
    async def check(client, _arrays):
        page = await client.get("/")
        assert page.status == 200 and "POLISH" in await page.text()
        assert page.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        assert page.headers["Cross-Origin-Embedder-Policy"] == "credentialless"
        for path in ("/static/viewer.js", "/static/blocks_worker.js", "/static/m291.onnx", "/static/selftest.bin", "/v1/tiles?release=q1", "/v1/tiles?release=dr1"):
            resp = await client.get(path)
            assert resp.status == 200, path
            assert resp.headers["Cross-Origin-Embedder-Policy"] == "credentialless"

    _with_client(tile_files, check)


def test_release_choice_and_mosaic_runs(tile_files):
    async def check(client, _arrays):
        bad = await client.get("/v1/cutout", params={"release": "dr9", "tile": TILE, "x0": 0, "y0": 0, "size": 8})
        assert bad.status == 400
        missing = await client.get("/v1/cutout", params={"release": "dr1", "tile": TILE, "x0": 0, "y0": 0, "size": 8})
        assert missing.status == 404                 # the Q1 tile is not in DR1
        multi = await client.get("/v1/cutout", params={"release": "dr1", "tile": MULTI, "x0": 0, "y0": 0, "size": 8})
        meta, cube = cs.decode_frame(await multi.read())
        assert meta["release"] == "dr1" and not meta["deep"]
        assert (cube == 2.0).all()                   # newest Wide Survey run, not the newer deep one
        deep = await client.get(f"/v1/tile/{DEEP}", params={"release": "dr1"})
        assert (await deep.json())["deep"] is True

    _with_client(tile_files, check)


def test_tile_indexes_cover_the_releases():
    root = Path(__file__).resolve().parents[1]
    source = json.loads((root / "euclid_polish_lab/sky/observation/q1_mer_tiles.json").read_text())
    q1 = json.loads((root / "services/cutout/index/q1.json").read_text())
    col = {c: i for i, c in enumerate(q1["columns"])}
    centres = {r[col["tile"]]: (r[col["ra"]], r[col["dec"]]) for r in q1["tiles"]}
    assert set(centres) == {t["tile"] for t in source["tiles"]}
    for t in source["tiles"]:                       # header CRVAL vs the IRSA footprint centre
        ra, dec = centres[t["tile"]]
        assert abs(ra - t["ra"]) * np.cos(np.radians(dec)) < 1e-4 and abs(dec - t["dec"]) < 1e-4
    dr1 = json.loads((root / "services/cutout/index/dr1.json").read_text())
    assert dr1["columns"] == q1["columns"] and len(dr1["tiles"]) > 10_000
    assert len({r[0] for r in dr1["tiles"]}) == len(dr1["tiles"])


# ───────────────────────────── server-side SR cache ─────────────────────────────

class _FakeRunner:
    """Stands in for the ONNX model: a 2× nearest-neighbour upsample of the kept
    centre (÷4, flux-conserving), and a record of the electrons it was given."""
    model_id = "fake0model01"

    def __init__(self):
        self.seen = []

    def __call__(self, electrons):
        self.seen.append(electrons.copy())
        m = sr_cache.SR_MARGIN
        core = np.nan_to_num(electrons[:, m:-m, m:-m])
        return (np.repeat(np.repeat(core, 2, axis=1), 2, axis=2) / 4.0).astype(np.float32)


async def _wait_idle(cache, timeout=10.0):
    t0 = asyncio.get_running_loop().time()
    while cache.pending:
        assert asyncio.get_running_loop().time() - t0 < timeout, "SR never finished"
        await asyncio.sleep(0.01)


def test_bfloat16_frames_round_trip():
    rng = np.random.default_rng(0)
    a = (rng.lognormal(3, 3, (4, 8, 8)) * rng.choice([-1, 1], (4, 8, 8))).astype(np.float32)
    a[0, 0, 0], a[0, 0, 1] = 0.0, 3e7                  # beyond float16's range
    body = sr_cache.encode_sr({"shape": list(a.shape)}, sr_cache.to_bfloat16_bits(a))
    meta, b = sr_cache.decode_sr(body)
    assert meta["shape"] == [4, 8, 8] and b.dtype == np.float32
    np.testing.assert_allclose(b, a, rtol=2 ** -8)     # bfloat16: 8 significant bits
    assert b[0, 0, 0] == 0.0


def test_server_features_match_the_browser_layout():
    """blocks_worker.js superResolve: x[p·32 + k·4 + b] = asinh(e[b·hw + p] / KNEES[k]), NaN → 0."""
    rng = np.random.default_rng(1)
    e = rng.normal(0, 300, (4, 6, 6)).astype(np.float32)
    e[2, 3, 5] = np.nan
    hw, flat = 36, e.reshape(4, -1)
    ref = np.zeros(hw * 32, np.float32)
    for p in range(hw):
        for b in range(4):
            v = 0.0 if not np.isfinite(flat[b, p]) else float(flat[b, p])
            for k, q in enumerate(sr_cache.KNEES):
                ref[p * 32 + k * 4 + b] = np.arcsinh(v / q)
    np.testing.assert_allclose(sr_cache.features(e).ravel(), ref, rtol=1e-6)


def test_sr_cache_computes_repeat_blocks_and_serves_them(tile_files, tmp_path):
    runner = _FakeRunner()
    cache = sr_cache.SRCache(tmp_path, runner, min_hits=2)
    n = sr_cache.SR_BLOCK_SIZE
    block = {"tile": TILE, "x0": -32, "y0": -32, "size": n}
    sr_q = {"tile": TILE, "x0": -32, "y0": -32, "m": runner.model_id}

    async def check(client, arrays):
        info = await (await client.get("/v1/sr/info")).json()
        assert info["enabled"] and info["model"] == runner.model_id
        first = await client.get("/v1/cutout", params=block)
        meta, cube = cs.decode_frame(await first.read())
        assert (await client.get("/v1/sr", params=sr_q)).status == 404      # one fetch: not yet
        small = await client.get("/v1/cutout", params={**block, "size": 64})
        assert small.status == 200 and not cache.pending and not runner.seen  # other sizes don't count
        await client.get("/v1/cutout", params=block)                        # the second fetch
        await _wait_idle(cache)
        assert len(runner.seen) == 1
        factors = np.array([b["to_electrons"] for b in meta["bands"]], np.float32)
        np.testing.assert_allclose(runner.seen[0], cube * factors[:, None, None], rtol=1e-6)
        resp = await client.get("/v1/sr", params=sr_q)
        assert resp.status == 200 and resp.headers["Content-Type"] == sr_cache.CONTENT_TYPE
        assert "immutable" in resp.headers["Cache-Control"]
        smeta, sr = sr_cache.decode_sr(await resp.read())
        assert smeta["model"] == runner.model_id and sr.shape == (4, 2 * (n - 64), 2 * (n - 64))
        np.testing.assert_allclose(sr, runner(cube * factors[:, None, None]), rtol=2 ** -8)
        stale = await client.get("/v1/sr", params={**sr_q, "m": "oldmodel0000"})
        assert stale.status == 404 and stale.headers["Cache-Control"] == "no-store"
        await client.get("/v1/cutout", params=block)                        # cached: not recomputed
        await _wait_idle(cache)
        assert len(runner.seen) == 2                                         # (+1: the comparison above)
        info = await (await client.get("/v1/sr/info")).json()
        assert info["computed"] == 1 and info["served"] == 1 and info["entries_bytes"] > 0

    _with_client(tile_files, check, sr=cache, max_cutout=512)


def test_sr_cache_evicts_least_recently_used(tile_files, tmp_path):
    runner = _FakeRunner()
    entry = 4 * 4 * 256 * 256 * 2                     # one block's bfloat16 payload (+ a small header)
    cache = sr_cache.SRCache(tmp_path, runner, min_hits=1, max_bytes=int(2.5 * entry))
    n = sr_cache.SR_BLOCK_SIZE

    async def check(client, _arrays):
        for x0 in (-32, -16, 0):
            await client.get("/v1/cutout", params={"tile": TILE, "x0": x0, "y0": -32, "size": n})
            await _wait_idle(cache)
            await asyncio.sleep(0.02)                 # distinct mtimes
        assert cache.stats["evicted"] >= 1 and cache.bytes <= 2.5 * entry
        assert not cache.path(("q1", TILE, -32, -32)).exists()       # the oldest went first
        assert cache.path(("q1", TILE, 0, -32)).exists()

    _with_client(tile_files, check, sr=cache, max_cutout=512)


def test_no_cache_means_404_not_an_error(tile_files):
    async def check(client, _arrays):
        resp = await client.get("/v1/sr", params={"tile": TILE, "x0": 0, "y0": 0, "m": "x"})
        assert resp.status == 404
        assert (await (await client.get("/v1/sr/info")).json()) == {"enabled": False}

    _with_client(tile_files, check, sr=None)


# ───────────────────── cutout cache, CDN headers and workers ─────────────────────

def test_cutout_cache_serves_repeats_without_the_bucket(tile_files, tmp_path):
    gets = []
    block = {"tile": TILE, "x0": 10, "y0": 20, "w": 40, "h": 30}

    async def check(client, arrays):
        first = await client.get("/v1/cutout", params=block)
        body = await first.read()
        assert first.headers["Server-Timing"].startswith("fetch;dur=")
        n = len(gets)
        assert n >= 4 * 30                                       # one read per row and band
        again = await client.get("/v1/cutout", params=block)
        assert await again.read() == body and len(gets) == n     # from disk: no bucket reads
        assert again.headers["Server-Timing"] == "cache;desc=disk"
        assert again.headers["Cache-Control"] == "public, max-age=31536000, immutable"
        _, cube = cs.decode_frame(body)
        np.testing.assert_array_equal(cube[0], arrays["VIS"][20:50, 10:50])
        health = await (await client.get("/health")).json()
        assert health["cutouts"] == {"hits": 1, "misses": 1, "shared": 0}

    _with_client(tile_files, check, cutouts=DiskCache(tmp_path, 1 << 30, ".cut"), gets=gets)


def test_simultaneous_requests_for_a_window_share_one_fetch(tile_files):
    gets = []
    block = {"tile": TILE, "x0": 0, "y0": 0, "size": 16}

    async def check(client, _arrays):
        await client.get("/v1/tile/" + TILE)                     # tile headers in hand
        before = len(gets)
        resps = await asyncio.gather(*(client.get("/v1/cutout", params=block) for _ in range(5)))
        bodies = {await r.read() for r in resps}
        assert len(bodies) == 1 and all(r.status == 200 for r in resps)
        assert len(gets) - before == 4 * 16                      # one window's rows, once
        health = await (await client.get("/health")).json()
        assert health["cutouts"]["shared"] == 4

    _with_client(tile_files, check, gets=gets)


def test_sr_starts_on_a_repeat_view_behind_a_cdn(tile_files, tmp_path):
    """Behind a CDN the second fetch of a cutout never reaches the server; the
    viewer's /v1/sr miss on a block whose cutout is cached starts its SR instead."""
    runner = _FakeRunner()
    cache = sr_cache.SRCache(tmp_path / "sr", runner, min_hits=2)
    n = sr_cache.SR_BLOCK_SIZE
    block = {"tile": TILE, "x0": -32, "y0": -32, "size": n}
    sr_q = {"tile": TILE, "x0": -32, "y0": -32, "m": runner.model_id}

    async def check(client, _arrays):
        await client.get("/v1/cutout", params=block)                       # the first view
        await _wait_idle(cache)
        assert not runner.seen
        assert (await client.get("/v1/sr", params=sr_q)).status == 404     # a second view's check
        await _wait_idle(cache)
        assert len(runner.seen) == 1
        assert (await client.get("/v1/sr", params=sr_q)).status == 200

    _with_client(tile_files, check, sr=cache, max_cutout=512,
                 cutouts=DiskCache(tmp_path / "cut", 1 << 30, ".cut"))


def test_a_cutout_another_worker_fetched_counts_as_a_repeat(tile_files, tmp_path):
    """Hit counts are per process; the shared cutout cache tells a worker that
    another one has already fetched the block."""
    files, _ = tile_files
    n = sr_cache.SR_BLOCK_SIZE
    block = {"tile": TILE, "x0": -32, "y0": -32, "size": n}
    runners = [_FakeRunner(), _FakeRunner()]

    async def main():
        async with TestServer(_fake_bucket(files)) as bucket:
            workers = []
            for runner in runners:                     # two workers, one cache directory each kind
                cache = sr_cache.SRCache(tmp_path / "sr", runner, min_hits=2)
                app = cs.create_app(str(bucket.make_url("")), origins=["*"], concurrency=8,
                                    max_cutout=512, sr=cache,
                                    cutouts=DiskCache(tmp_path / "cut", 1 << 30, ".cut"))
                workers.append((await TestClient(TestServer(app)).__aenter__(), cache))
            try:
                (a, cache_a), (b, cache_b) = workers
                assert (await a.get("/v1/cutout", params=block)).status == 200
                await _wait_idle(cache_a)
                assert (await b.get("/v1/cutout", params=block)).status == 200
                await _wait_idle(cache_b)
                assert [len(r.seen) for r in runners] == [0, 1]
                assert cache_a.get(("q1", TILE, -32, -32)) is not None    # shared on disk
            finally:
                for client, _ in workers:
                    await client.close()

    asyncio.run(main())


def test_workers_sharing_the_sr_directory_compute_a_block_once(tmp_path):
    runners = [_FakeRunner(), _FakeRunner()]
    caches = [sr_cache.SRCache(tmp_path, r, min_hits=1) for r in runners]
    key, n = ("q1", TILE, 0, 0), sr_cache.SR_BLOCK_SIZE
    electrons = np.ones((4, n, n), np.float32)

    async def main():
        assert caches[0].start(key, electrons)
        assert not caches[1].start(key, electrons)     # claimed by the other worker
        await _wait_idle(caches[0])
        assert not caches[1].wants(key) and caches[1].get(key) is not None
        assert not list(tmp_path.rglob("*.claim"))      # released
        stale = caches[1]._claim_path(("q1", TILE, 256, 0))
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.touch()
        os.utime(stale, (0, 0))                         # a dead worker's claim
        assert caches[1].start(("q1", TILE, 256, 0), electrons)
        await _wait_idle(caches[1])

    asyncio.run(main())
    assert [len(r.seen) for r in runners] == [1, 1]


def test_only_cacheable_responses_say_so(tile_files):
    """A CDN in front must never keep an error or /health."""
    async def check(client, _arrays):
        health = await client.get("/health")
        assert health.headers["Cache-Control"] == "no-store"
        for params in ({"tile": TILE, "x0": 0, "y0": 0, "size": 0},
                       {"tile": TILE, "x0": 99999, "y0": 0, "size": 8},
                       {"tile": "123456789", "x0": 0, "y0": 0, "size": 8}):
            resp = await client.get("/v1/cutout", params=params)
            assert resp.status in (400, 404) and resp.headers["Cache-Control"] == "no-store", params
        missing = await client.get("/no/such/path")
        assert missing.status == 404 and missing.headers["Cache-Control"] == "no-store"
        ok = await client.get("/v1/cutout", params={"tile": TILE, "x0": 0, "y0": 0, "size": 8})
        assert ok.headers["Cache-Control"] == "public, max-age=31536000, immutable"
        assert (await client.get("/")).headers["Cache-Control"] == "no-cache"
        assert (await client.get("/v1/tiles")).headers["Cache-Control"] == "public, max-age=86400"

    _with_client(tile_files, check)


def test_disk_cache_shared_by_two_processes_keeps_to_its_budget(tmp_path):
    """Each instance counts only its own writes between rescans of the directory, so
    two of them overshoot the budget by at most 2 × RESCAN_EVERY entries."""
    entry, budget = b"x" * 1000, 10_500
    a, b = DiskCache(tmp_path, budget, ".cut"), DiskCache(tmp_path, budget, ".cut")
    a.RESCAN_EVERY = b.RESCAN_EVERY = 3
    for i in range(60):
        (a if i % 2 else b).put(f"t/{i}", entry)
        os.utime(a.path(f"t/{i}"), (i, i))             # distinct, increasing mtimes
        assert sum(p.stat().st_size for p in tmp_path.rglob("*.cut")) <= budget + 2 * 3 * len(entry)
    assert a.get("t/59") == entry and a.get("t/0") is None   # least recently used went first
    assert a.evicted + b.evicted >= 40
    assert not list(tmp_path.rglob("*.tmp"))


def test_cgroup_cpu_limit(tmp_path):
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "cpu.max").write_text("max 100000\n")
    assert cs.cgroup_cpu_limit(v2) is None
    (v2 / "cpu.max").write_text("250000 100000\n")
    assert cs.cgroup_cpu_limit(v2) == 2.5
    v1 = tmp_path / "v1" / "cpu"
    v1.mkdir(parents=True)
    (v1 / "cpu.cfs_quota_us").write_text("400000\n")
    (v1 / "cpu.cfs_period_us").write_text("100000\n")
    assert cs.cgroup_cpu_limit(v1.parent) == 4.0
    (v1 / "cpu.cfs_quota_us").write_text("-1\n")
    assert cs.cgroup_cpu_limit(v1.parent) is None
    assert cs.cgroup_cpu_limit(tmp_path / "none") is None
    assert cs.available_cpus() >= 1


@pytest.mark.skipif(sys.platform != "linux",
                    reason="SO_REUSEPORT spreads connections across processes only on Linux "
                           "(macOS hands them all to one socket); production runs on Linux")
def test_workers_share_the_port_and_stop_on_sigterm(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "WORKERS": "2", "PORT": str(port), "SR_CACHE": "off",
           "CUTOUT_CACHE_DIR": str(tmp_path / "cut"), "EUCLID_BUCKET_URL": "http://127.0.0.1:9"}
    proc = subprocess.Popen([sys.executable, cs.__file__], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        pids, deadline = set(), time.monotonic() + 60
        while len(pids) < 2 and time.monotonic() < deadline:
            try:                                       # a new connection each time
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    info = json.load(r)
                assert info["workers"] == 2
                pids.add(info["pid"])
            except OSError:
                time.sleep(0.2)
        assert len(pids) == 2 and proc.pid not in pids
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
