"""A stand-in for IRSA's Euclid buckets with a synthetic sky, for the viewer's
performance scenarios (scenarios.mjs, run.py): every tile of the real Q1 and DR1
indexes (index/*.json), with its real size and WCS, answered the way S3 answers
the cutout server (ListObjectsV2 and Range GETs, after ``--latency-ms``).

The pixels are a periodic 2048² sky per band in electrons (MAGZERO is each band's
electron zeropoint, so ``to_electrons`` is 1): MER-level noise, a few hundred
galaxies (exponential discs) and stars, coloured per band. Every tile shows the
same sky; what matters here is the work per block, which is the same as for
real data.

    python sky_bucket.py --port 9100 [--latency-ms 25]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from aiohttp import web

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cutout_server import BANDS, SIM_ZEROPOINT_E  # noqa: E402

SIDE = 2048                                      # the sky repeats every SIDE pixels
NOISE_E = {"VIS": 21.7, "Y_E": 2.6, "J_E": 2.8, "H_E": 2.7}
FITS_BLOCK = 2880


def make_sky(seed: int = 7) -> np.ndarray:
    """(4, SIDE, SIDE) float32 electrons per pixel, periodic (sources wrap around)."""
    rng = np.random.default_rng(seed)
    sky = np.stack([rng.normal(0, NOISE_E[b], (SIDE, SIDE)) for b, _, _ in BANDS]).astype(np.float32)
    yy, xx = np.mgrid[-24:25, -24:25].astype(np.float32)
    for k in range(700):
        x, y = rng.uniform(0, SIDE, 2)
        star = k % 5 == 0
        flux = 10 ** rng.uniform(3, 6.5 if star else 5.5)
        r = np.hypot(xx - (x % 1), yy - (y % 1))
        if star:
            prof = np.exp(-0.5 * (r / 0.9) ** 2)
        else:
            q, th = rng.uniform(0.3, 1), rng.uniform(0, np.pi)
            u = (xx - x % 1) * np.cos(th) + (yy - y % 1) * np.sin(th)
            v = (-(xx - x % 1) * np.sin(th) + (yy - y % 1) * np.cos(th)) / q
            prof = np.exp(-np.hypot(u, v) / rng.uniform(1.0, 6.0))
        prof /= prof.sum()
        colour = rng.uniform(0.3, 1.5, 4) * np.array([1.0, 0.25, 0.3, 0.35])   # VIS, Y, J, H
        rows = (np.arange(-24, 25) + int(y)) % SIDE
        cols = (np.arange(-24, 25) + int(x)) % SIDE
        for c in range(4):
            sky[c][np.ix_(rows, cols)] += (flux * colour[c] * prof).astype(np.float32)
    return sky


def header(tile: list, cd: list, band: str, release: str) -> bytes:
    """A MER mosaic's primary header: the tile's size and WCS from the index."""
    _, ra, dec, n1, n2, crpix1, crpix2, deep = tile

    def card(key: str, value) -> str:
        if isinstance(value, str):
            value = f"'{value}'"
        elif isinstance(value, bool):
            value = "T" if value else "F"
        return f"{key:<8}= {value:>20}".ljust(80)

    cards = [card("SIMPLE", True), card("BITPIX", -32), card("NAXIS", 2), card("NAXIS1", n1),
             card("NAXIS2", n2), card("CTYPE1", "RA---TAN"), card("CTYPE2", "DEC--TAN"),
             card("CRVAL1", float(ra)), card("CRVAL2", float(dec)),
             card("CRPIX1", float(crpix1)), card("CRPIX2", float(crpix2)),
             card("CD1_1", cd[0]), card("CD1_2", cd[1]), card("CD2_1", cd[2]), card("CD2_2", cd[3]),
             card("RADESYS", "ICRS"), card("EQUINOX", 2000.0),
             card("MAGZERO", SIM_ZEROPOINT_E[band]),
             card("DATASETR", "DR1_R1" if release == "dr1" else "Q1_R1"),
             card("PPOID", "MER_DATA_RELEASE_DEEP-x" if deep else "MER_DATA_RELEASE-x"),
             "END".ljust(80)]
    return "".join(cards).encode().ljust(FITS_BLOCK, b" ")


def create_app(latency_s: float = 0.025) -> web.Application:
    sky = make_sky()
    tiles, cds = {}, {}
    for release in ("q1", "dr1"):
        idx = json.loads((HERE.parent / "index" / f"{release}.json").read_text())
        cds[release] = idx["cd"]
        tiles[release] = {row[0]: row for row in idx["tiles"]}
    token = {inst_tok: band for band, _, inst_tok in BANDS}

    def key_of(release: str, tile: str, band: str, inst: str, tok: str) -> str:
        return f"{release}/MER/{tile}/{inst}/EUC_MER_{tok}_TILE{tile}-SYN_20250101T000000Z_00.00.fits"

    async def listing(request: web.Request) -> web.Response:
        parts = request.query.get("prefix", "").strip("/").split("/")     # release/MER/tile/inst
        keys = []
        if len(parts) == 4 and parts[2] in tiles.get(parts[0], {}):
            keys = [key_of(parts[0], parts[2], b, inst, tok) for b, inst, tok in BANDS if inst == parts[3]]
        xml = ('<?xml version="1.0" encoding="UTF-8"?>'
               '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
               + "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
               + "<IsTruncated>false</IsTruncated></ListBucketResult>")
        await asyncio.sleep(latency_s)
        return web.Response(text=xml, content_type="application/xml")

    async def get(request: web.Request) -> web.Response:
        key = request.match_info["key"]
        release, _, tile_id, _, name = key.split("/")
        tok = name.removeprefix("EUC_MER_").split("_TILE")[0]
        tile = tiles[release].get(tile_id)
        if tile is None or tok not in token:
            return web.Response(status=404)
        band = token[tok]
        c = [b for b, _, _ in BANDS].index(band)
        head = header(tile, cds[release], band, release)
        n1, n2 = tile[3], tile[4]
        total = len(head) + 4 * n1 * n2
        lo, hi = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        hi = min(hi, total - 1)
        out = bytearray()
        if lo < len(head):
            out += head[lo:min(hi + 1, len(head))]
        p0 = max(lo, len(head)) - len(head)
        p1 = hi + 1 - len(head)
        if p1 > p0:                                  # whole pixels (the server reads rows)
            idx = np.arange(p0 // 4, (p1 + 3) // 4)
            vals = sky[c][(idx // n1) % SIDE, (idx % n1) % SIDE].astype(">f4").tobytes()
            out += vals[p0 % 4:p0 % 4 + (p1 - p0)]
        await asyncio.sleep(latency_s)
        return web.Response(status=206, body=bytes(out),
                            headers={"Content-Range": f"bytes {lo}-{hi}/{total}"})

    app = web.Application()
    app.router.add_get("/", listing)
    app.router.add_get("/{key:.+}", get)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--latency-ms", type=float, default=25.0)
    args = ap.parse_args()
    web.run_app(create_app(args.latency_ms / 1000), host="127.0.0.1", port=args.port,
                access_log=None, print=None, reuse_port=True)
