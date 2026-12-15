"""Euclid MER cutout server (Q1 and DR1) for the in-browser super-resolution viewer.

A browser page can read IRSA's public Euclid buckets (``nasa-irsa-euclid-q1``,
``nasa-irsa-euclid-dr1`` on S3 send ``Access-Control-Allow-Origin: *`` and
honour ``Range``), but a MER mosaic is one large float32 image (19200² in Q1,
10200² in DR1) stored row by row, so a small
cutout is hundreds of separate 1–4 KB pieces per band. Over HTTP/1.1 from
a browser (6 connections per host) that is ~15 s per 4-band cutout. This
server does those row reads next to the bucket and returns the four bands
of one cutout in a single response.

Endpoints
---------
``GET /health``
    Liveness check, with the answering worker process and its cutout-cache counts.
Every data endpoint takes ``release=q1|dr1`` (default ``q1``).

``GET /v1/tiles?release=…``
    The release's MER tile index (``index/<release>.json``, built by
    ``scripts/build_mer_tile_index.py``): every tile's centre, size and CRPIX.
``GET /v1/tile/{tile}``
    The four band files of a MER tile with their image size, ``MAGZERO``,
    ADU/s → electrons factor and WCS.
``GET /v1/header?tile=…&band=VIS|Y_E|J_E|H_E``
    The primary FITS header of the band file the cutouts of ``tile`` come from,
    verbatim through its ``END`` card (the viewer's FITS export copies it).
``GET /v1/cutout?tile=…&x0=…&y0=…&w=…&h=…``  (or ``size=`` for a square)
    The ``w×h`` pixel window starting at 0-based column ``x0`` and row
    ``y0`` of the tile, in all four bands (VIS, Y_E, J_E, H_E), as the
    binary frame described below. Pixels outside the tile are NaN, so a
    window may hang over the tile edge (the viewer's tile margins do).

Cutout frame (``application/x-euclid-cutout``)::

    b"EPCT"                     4 bytes  magic
    uint32 little-endian        4 bytes  length n of the JSON metadata
    JSON metadata               n bytes  UTF-8
    zero padding                to an 8-byte boundary
    float32 little-endian       4·h·w values, band-major: [band][row][col]

Pixel values are the archive's ADU/s, untouched. Row 0 of a band is FITS
row ``y0 + 1`` (numpy order of the file: the first stored row is the
bottom of the image). The metadata's per-band ``to_electrons`` factor
converts to electrons over the stack the way ``euclid_polish.photometry``
does, ``10^((sim_zeropoint_e − MAGZERO)/2.5)``; ``SIM_ZEROPOINT_E`` below is
pinned to ``euclid_polish.config`` by ``tests/test_cutout_service.py``.

Capacity and caching
--------------------
One Python process handles ~5 viewer blocks a second (1,280 range reads each):
it is CPU-bound on its event loop. ``python cutout_server.py`` therefore starts
``WORKERS`` copies of the server on the same port (``SO_REUSEPORT``: the kernel
spreads connections across them) and restarts any that exits.

Cutouts are cached on disk (``CUTOUT_CACHE_DIR``, shared by the workers), so a
window fetched once is served again without touching the bucket, and
simultaneous requests for one window in a worker share a single fetch. Their
responses are ``immutable`` for a year, so a CDN in front (Railway's honours the
origin's ``Cache-Control``, query string included in the key) serves repeats
without reaching the server at all. Every response that sets no
``Cache-Control`` of its own, and every error, is sent ``no-store``, so a CDN
never keeps a transient 502 or ``/health``.

Configuration (environment)
---------------------------
``PORT``                port to listen on (Railway sets it; default 8080)
``WORKERS``             server processes (default: the container's CPUs, at most 4)
``EUCLID_BUCKET_URL``   one bucket base URL for every release (tests; default: IRSA's)
``ALLOWED_ORIGINS``     comma-separated CORS origins (default ``*``)
``S3_CONCURRENCY``      simultaneous range requests to the bucket, per worker (default 64)
``MAX_CUTOUT``          largest allowed window side in pixels (default 1024)
``CUTOUT_CACHE``        ``off`` disables the cutout cache (default on)
``CUTOUT_CACHE_DIR``    where cached cutouts live (default /tmp/polish-cutouts)
``CUTOUT_CACHE_MAX_GB`` its disk budget, least recently used entries go first (2)
``SR_CACHE``            ``off`` disables the server-side SR cache (default on when
                        onnxruntime is installed; see sr_cache.py)
``SR_CACHE_DIR``        where cached SR blocks live (default /tmp/polish-sr; a mounted
                        volume keeps them across deploys)
``SR_CACHE_MIN_HITS``   fetches of a viewer block before the server super-resolves it (2)
``SR_CACHE_MAX_GB``     disk budget, least recently used entries go first (5)
``SR_THREADS``          CPU threads for each worker's model runs (default: the
                        container's CPUs with one worker, else 1)

``GET /v1/sr?release=…&tile=…&x0=…&y0=…&m=<model id>``
    The block's super-resolution if the server has it (sr_cache.py frame),
    else 404 (``no-store``). A miss on a block whose cutout is already cached is
    a repeat view, and starts its SR: behind a CDN the only sign of one.
    ``GET /v1/sr/info`` gives the model id and cache statistics.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import re
import signal
import struct
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import aiohttp
import numpy as np
import sr_cache
from aiohttp import web
from disk_cache import DiskCache

# Each release: its IRSA bucket and the key prefix of its MER tiles.
RELEASES: dict[str, dict[str, str]] = {
    "q1": {"bucket": "https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com", "prefix": "q1/MER"},
    "dr1": {"bucket": "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com", "prefix": "dr1/MER"},
}
# Some DR1 tiles carry several runs of a mosaic. Deep-field runs come from a
# "…-DATA_RELEASE_DEEP-…" processing plan (header PPOID); the model was trained on
# Wide Survey depth, so a non-deep run is preferred, newest first (``Bucket.choose``).
DEEP_PLAN = "DATA_RELEASE_DEEP"
DEFAULT_RELEASE = "q1"
FITS_BLOCK = 2880
CARD = 80
MAGIC = b"EPCT"
CONTENT_TYPE = "application/x-euclid-cutout"

# (band name, instrument directory, product token in the file name)
BANDS: tuple[tuple[str, str, str], ...] = (
    ("VIS", "VIS", "BGSUB-MOSAIC-VIS"),
    ("Y_E", "NISP", "BGSUB-MOSAIC-NIR-Y"),
    ("J_E", "NISP", "BGSUB-MOSAIC-NIR-J"),
    ("H_E", "NISP", "BGSUB-MOSAIC-NIR-H"),
)

# Magnitude of one electron over the stack, per band: ``BandConfig.sim_zeropoint_e``
# (zeropoint e⁻/s + 2.5·log10 of the stack exposure time). Pinned by a test.
SIM_ZEROPOINT_E: dict[str, float] = {
    "VIS": 34.29662776165843,
    "Y_E": 31.396441190651323,
    "J_E": 31.616441190651326,
    "H_E": 31.566441190651325,
}

WCS_KEYS = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
            "CD1_1", "CD1_2", "CD2_1", "CD2_2", "RADESYS", "EQUINOX")
# The viewer (static/): the page, its script, the tile index and the ONNX model.
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_DIR = Path(__file__).resolve().parent / "index"
RETRY_STATUS = (500, 502, 503, 504)
RETRIES = 5
RETRY_BASE_S = 0.2              # doubled per retry, jittered ×0.5–1.5: ~6 s over five retries
TILE_RE = re.compile(r"^\d{6,12}$")
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


class UpstreamError(Exception):
    """The bucket answered unexpectedly (missing file, bad FITS, HTTP error)."""


@dataclass(frozen=True)
class BandImage:
    """One band file of a tile: where its pixels start and how to read them."""

    band: str
    key: str
    width: int
    height: int
    data_offset: int
    bscale: float
    bzero: float
    magzero: float
    wcs: dict
    dataset: str = ""
    plan: str = ""

    @property
    def deep(self) -> bool:
        return DEEP_PLAN in self.plan

    @property
    def to_electrons(self) -> float:
        return 10.0 ** ((SIM_ZEROPOINT_E[self.band] - self.magzero) / 2.5)

    def describe(self) -> dict:
        return {"band": self.band, "key": self.key, "width": self.width, "height": self.height,
                "magzero": self.magzero, "to_electrons": self.to_electrons, "wcs": self.wcs,
                "dataset": self.dataset, "deep": self.deep}


def parse_header_cards(raw: bytes) -> dict | None:
    """The keyword → value map of a FITS header, or ``None`` if ``raw`` does
    not yet reach the ``END`` card. Only the simple scalar forms the MER
    mosaics use are parsed (logical, integer, float, quoted string)."""
    cards: dict = {}
    for i in range(0, len(raw) - CARD + 1, CARD):
        card = raw[i:i + CARD].decode("ascii", errors="replace")
        key = card[:8].strip()
        if key == "END":
            return cards
        if card[8:10] != "= " or not key:
            continue
        value = card[10:]
        if value.lstrip().startswith("'"):
            text = value.lstrip()[1:]
            end = text.find("'")
            while end != -1 and text[end + 1:end + 2] == "'":
                end = text.find("'", end + 2)
            cards[key] = text[:end].replace("''", "'").rstrip()
            continue
        token = value.split("/", 1)[0].strip()
        if token in ("T", "F"):
            cards[key] = token == "T"
            continue
        try:
            cards[key] = int(token)
        except ValueError:
            try:
                cards[key] = float(token.replace("D", "E"))
            except ValueError:
                cards[key] = token
    return None


class Bucket:
    """Range reads, listings and per-file header cache against the bucket."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str, prefix: str,
                 concurrency: int = 64, limit: asyncio.Semaphore | None = None):
        self.session = session
        self.base_url = base_url.rstrip("/")
        self.prefix = prefix.rstrip("/")
        self.limit = limit or asyncio.Semaphore(concurrency)
        self._tiles: OrderedDict[str, dict[str, BandImage]] = OrderedDict()
        self._tile_locks: dict[str, asyncio.Lock] = {}

    async def _get(self, url: str, what: str, **kwargs) -> tuple[int, bytes]:
        """GET with retries on S3's transient 500/503 ("SlowDown") answers. The
        jitter keeps the rows of a throttled block from retrying in lockstep."""
        for attempt in range(RETRIES + 1):
            async with self.limit, self.session.get(url, **kwargs) as resp:
                if resp.status not in RETRY_STATUS or attempt == RETRIES:
                    if resp.status >= 400:
                        raise UpstreamError(f"{what}: HTTP {resp.status}")
                    return resp.status, await resp.read()
            await asyncio.sleep(RETRY_BASE_S * 2 ** attempt * (0.5 + random.random()))
        raise AssertionError("unreachable")

    async def read(self, key: str, start: int, length: int) -> bytes:
        headers = {"Range": f"bytes={start}-{start + length - 1}"}
        status, body = await self._get(f"{self.base_url}/{key}", f"GET {key} bytes {start}+{length}",
                                       headers=headers)
        if status not in (200, 206):
            raise UpstreamError(f"GET {key} bytes {start}+{length}: HTTP {status}")
        if status == 200:               # server ignored Range: take our slice
            body = body[start:start + length]
        if len(body) != length:
            raise UpstreamError(f"GET {key}: wanted {length} bytes, got {len(body)}")
        return body

    async def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token = None
        while True:
            params = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            _, body = await self._get(f"{self.base_url}/", f"list {prefix}", params=params)
            root = ElementTree.fromstring(body)
            keys += [el.text for el in root.iter(f"{S3_NS}Key") if el.text]
            truncated = root.findtext(f"{S3_NS}IsTruncated") == "true"
            token = root.findtext(f"{S3_NS}NextContinuationToken")
            if not truncated or not token:
                return keys

    async def header(self, band: str, key: str) -> BandImage:
        raw = b""
        cards = None
        while cards is None:
            if len(raw) >= 40 * FITS_BLOCK:
                raise UpstreamError(f"{key}: no END card in the first {len(raw)} bytes")
            raw += await self.read(key, len(raw), 2 * FITS_BLOCK)
            cards = parse_header_cards(raw)
        end = next(i for i in range(0, len(raw), CARD) if raw[i:i + 8] == b"END     ")
        data_offset = (end // FITS_BLOCK + 1) * FITS_BLOCK
        if cards.get("NAXIS") != 2 or cards.get("BITPIX") != -32:
            raise UpstreamError(f"{key}: expected a 2-D float32 primary image, got "
                                f"NAXIS={cards.get('NAXIS')} BITPIX={cards.get('BITPIX')}")
        magzero = cards.get("MAGZERO")
        if not isinstance(magzero, (int, float)) or not math.isfinite(magzero):
            raise UpstreamError(f"{key}: no finite MAGZERO")
        return BandImage(
            band=band, key=key, width=int(cards["NAXIS1"]), height=int(cards["NAXIS2"]),
            data_offset=data_offset, bscale=float(cards.get("BSCALE", 1.0)),
            bzero=float(cards.get("BZERO", 0.0)), magzero=float(magzero),
            wcs={k: cards[k] for k in WCS_KEYS if k in cards},
            dataset=str(cards.get("DATASETR", "")),
            plan=str(cards.get("PPOID", "")),
        )

    async def tile(self, tile: str) -> dict[str, BandImage]:
        """The four band images of ``tile`` (the most recent 512 tiles are cached)."""
        if tile in self._tiles:
            self._tiles.move_to_end(tile)
            return self._tiles[tile]
        lock = self._tile_locks.setdefault(tile, asyncio.Lock())
        async with lock:
            if tile in self._tiles:
                return self._tiles[tile]
            listings = {}
            for inst in sorted({inst for _, inst, _ in BANDS}):
                listings[inst] = await self.list_keys(f"{self.prefix}/{tile}/{inst}/")
            matches = {}
            for band, inst, token in BANDS:
                matches[band] = mosaic_keys(listings[inst], token, tile)
                if not matches[band]:
                    raise LookupError(f"tile {tile}: no {token} file")
            images = await asyncio.gather(*(self.choose(b, keys) for b, keys in matches.items()))
            shapes = {(im.width, im.height) for im in images}
            if len(shapes) != 1:
                raise UpstreamError(f"tile {tile}: bands differ in shape {shapes}")
            self._tiles[tile] = {im.band: im for im in images}
            while len(self._tiles) > 512:
                self._tiles.popitem(last=False)
            return self._tiles[tile]

    async def choose(self, band: str, keys: list[str]) -> BandImage:
        """The one mosaic of ``band`` to use among ``keys``: the only one, else the
        most recently processed (timestamp in the file name) Wide Survey run,
        else the most recent deep run (``BandImage.deep`` tells the client)."""
        images = await asyncio.gather(*(self.header(band, k) for k in keys))
        if len(images) == 1:
            return images[0]
        preferred = [im for im in images if not im.deep] or images
        return max(preferred, key=lambda im: processing_time(im.key))

    async def window(self, image: BandImage, x0: int, y0: int, w: int, h: int) -> np.ndarray:
        """``image[y0:y0+h, x0:x0+w]`` as float32 with NaN outside the image."""
        out = np.full((h, w), np.nan, dtype=np.float32)
        xa, xb = max(x0, 0), min(x0 + w, image.width)
        ya, yb = max(y0, 0), min(y0 + h, image.height)
        if xa >= xb or ya >= yb:
            return out
        n = xb - xa

        async def row(y: int) -> None:
            start = image.data_offset + 4 * (y * image.width + xa)
            values = np.frombuffer(await self.read(image.key, start, 4 * n), dtype=">f4")
            out[y - y0, xa - x0:xb - x0] = values

        await asyncio.gather(*(row(y) for y in range(ya, yb)))
        if image.bscale != 1.0 or image.bzero != 0.0:
            out = out * np.float32(image.bscale) + np.float32(image.bzero)
        return out


PROCESSED_RE = re.compile(r"_(\d{8}T\d{6}(?:\.\d+)?)Z_")


def processing_time(key: str) -> str:
    """The processing timestamp in a Euclid product file name (sortable text)."""
    m = PROCESSED_RE.search(key.rsplit("/", 1)[-1])
    return m.group(1) if m else ""


def mosaic_keys(keys: list[str], token: str, tile: str) -> list[str]:
    """The ``token`` mosaics of ``tile`` among bucket ``keys`` (one, or two in DR1 deep fields)."""
    return sorted(k for k in keys if k.endswith(".fits")
                  and k.rsplit("/", 1)[-1].startswith(f"EUC_MER_{token}_TILE{tile}-"))


BUCKETS = web.AppKey("buckets", dict)
INDEXES = web.AppKey("indexes", dict)
MAX_CUTOUT = web.AppKey("max_cutout", int)
SR_CACHE = web.AppKey("sr_cache", object)
CUTOUT_CACHE = web.AppKey("cutout_cache", object)
CUTOUT_STATS = web.AppKey("cutout_stats", dict)
INFLIGHT = web.AppKey("inflight", dict)
MODEL_FILE = STATIC_DIR / "m291.onnx"


def encode_frame(meta: dict, cube: np.ndarray) -> bytes:
    head = json.dumps(meta, separators=(",", ":")).encode()
    pad = (-(8 + len(head))) % 8
    return MAGIC + struct.pack("<I", len(head)) + head + b"\0" * pad + cube.astype("<f4").tobytes()


def decode_frame(body: bytes) -> tuple[dict, np.ndarray]:
    """Inverse of :func:`encode_frame` (used by tests and Python clients)."""
    if body[:4] != MAGIC:
        raise ValueError("not a cutout frame")
    (n,) = struct.unpack("<I", body[4:8])
    meta = json.loads(body[8:8 + n])
    start = 8 + n + (-(8 + n)) % 8
    cube = np.frombuffer(body[start:], dtype="<f4").reshape(len(meta["bands"]), meta["h"], meta["w"])
    return meta, cube


def _int_param(request: web.Request, name: str, default: int | None = None) -> int:
    raw = request.query.get(name)
    if raw is None:
        if default is None:
            raise web.HTTPBadRequest(text=f"missing parameter {name}")
        return default
    try:
        return int(raw)
    except ValueError:
        raise web.HTTPBadRequest(text=f"{name} must be an integer") from None


def _release_param(request: web.Request) -> str:
    release = request.query.get("release", DEFAULT_RELEASE).lower()
    if release not in RELEASES:
        raise web.HTTPBadRequest(text=f"release must be one of {', '.join(RELEASES)}")
    return release


def _tile_param(value: str) -> str:
    if not TILE_RE.match(value or ""):
        raise web.HTTPBadRequest(text="tile must be a MER tile id (digits)")
    return value


async def _tile_images(request: web.Request, release: str, tile: str) -> dict[str, BandImage]:
    try:
        return await request.app[BUCKETS][release].tile(tile)
    except LookupError as exc:
        raise web.HTTPNotFound(text=str(exc)) from None
    except (TimeoutError, UpstreamError, aiohttp.ClientError) as exc:
        raise web.HTTPBadGateway(text=f"bucket error: {exc}") from None


async def health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "pid": os.getpid(),
                              "worker": int(os.environ.get("WORKER_INDEX", "0")),
                              "workers": int(os.environ.get("WORKER_TOTAL", "1")),
                              "cutouts": request.app[CUTOUT_STATS]})


async def tile_index(request: web.Request) -> web.Response:
    release = _release_param(request)
    body = request.app[INDEXES].get(release)
    if body is None:
        raise web.HTTPNotFound(text=f"no tile index for {release} (run scripts/build_mer_tile_index.py)")
    resp = web.Response(body=body, content_type="application/json",
                        headers={"Cache-Control": "public, max-age=86400"})
    resp.enable_compression()
    return resp


async def tile_info(request: web.Request) -> web.Response:
    release = _release_param(request)
    tile = _tile_param(request.match_info["tile"])
    images = await _tile_images(request, release, tile)
    return web.json_response(
        {"release": release, "tile": tile, "dataset": images[BANDS[0][0]].dataset,
         "deep": images[BANDS[0][0]].deep,
         "bands": [images[b].describe() for b, _, _ in BANDS]},
        headers={"Cache-Control": "public, max-age=86400"},
    )


def _cutout_rel(release: str, tile: str, x0: int, y0: int, w: int, h: int) -> str:
    """A cutout's name in the cutout cache."""
    return f"{release}/{tile}/{x0}_{y0}_{w}x{h}"


def _frame_electrons(body: bytes) -> np.ndarray:
    """The (4, h, w) electrons of a cutout frame: its ADU/s times each band's ``to_electrons``."""
    meta, cube = decode_frame(body)
    factors = np.array([b["to_electrons"] for b in meta["bands"]], np.float32)
    return cube * factors[:, None, None]


async def _fetch_frame(app: web.Application, images: dict[str, BandImage],
                       key: tuple) -> tuple[bytes, np.ndarray | None]:
    """Read one window from the bucket and encode it (stored in the cutout cache):
    the frame, and its electrons for a viewer block (else None)."""
    release, tile, x0, y0, w, h = key
    first = images[BANDS[0][0]]
    t0 = time.perf_counter()
    planes = await asyncio.gather(*(app[BUCKETS][release].window(images[b], x0, y0, w, h)
                                    for b, _, _ in BANDS))
    fetch_ms = round(1000 * (time.perf_counter() - t0), 1)
    cube = np.stack(planes)
    meta = {
        "format": 1, "release": release, "dataset": first.dataset, "deep": first.deep, "tile": tile,
        "x0": x0, "y0": y0, "w": w, "h": h,
        "order": "band,row,col", "units": "ADU/s", "fill": "NaN outside the tile",
        "bands": [{"band": images[b].band, "key": images[b].key, "magzero": images[b].magzero,
                   "to_electrons": images[b].to_electrons} for b, _, _ in BANDS],
        # WCS of the cutout itself: the tile's with CRPIX moved to the window.
        "wcs": {**first.wcs, "CRPIX1": first.wcs.get("CRPIX1", 0) - x0,
                "CRPIX2": first.wcs.get("CRPIX2", 0) - y0},
        "fetch_ms": fetch_ms,
    }
    body = encode_frame(meta, cube)
    store = app[CUTOUT_CACHE]
    if store is not None:
        try:
            await asyncio.to_thread(store.put, _cutout_rel(*key), body)
        except OSError as exc:                         # a full disk must not fail the request
            logging.getLogger("aiohttp.server").warning("cutout cache: %s", exc)
    if w == h == sr_cache.SR_BLOCK_SIZE:
        factors = np.array([images[b].to_electrons for b, _, _ in BANDS], np.float32)
        return body, cube * factors[:, None, None]
    return body, None


async def _fetched_cutout(request: web.Request, release: str, tile: str, x0: int, y0: int,
                          w: int, h: int) -> tuple[bytes, np.ndarray | None]:
    """The window read from the bucket (see ``_fetch_frame``). Requests for a window
    that this worker is already reading wait for that read instead of starting another."""
    app, key = request.app, (release, tile, x0, y0, w, h)
    task = app[INFLIGHT].get(key)
    if task is None:
        images = await _tile_images(request, release, tile)
        first = images[BANDS[0][0]]
        if not (-w < x0 < first.width and -h < y0 < first.height):
            raise web.HTTPBadRequest(text="window does not overlap the tile")
        task = app[INFLIGHT].get(key)                  # another request may have started it
        if task is None:
            task = asyncio.ensure_future(_fetch_frame(app, images, key))
            app[INFLIGHT][key] = task
            task.add_done_callback(lambda _t: app[INFLIGHT].pop(key, None))
        else:
            app[CUTOUT_STATS]["shared"] += 1
    else:
        app[CUTOUT_STATS]["shared"] += 1
    try:
        return await asyncio.shield(task)
    except (TimeoutError, UpstreamError, aiohttp.ClientError) as exc:
        raise web.HTTPBadGateway(text=f"bucket error: {exc}") from None


async def cutout(request: web.Request) -> web.Response:
    release = _release_param(request)
    tile = _tile_param(request.query.get("tile", ""))
    size = request.query.get("size")
    x0, y0 = _int_param(request, "x0"), _int_param(request, "y0")
    w = _int_param(request, "w", int(size) if size and size.isdigit() else None)
    h = _int_param(request, "h", w)
    limit = request.app[MAX_CUTOUT]
    if not (1 <= w <= limit and 1 <= h <= limit):
        raise web.HTTPBadRequest(text=f"w and h must be 1..{limit}")
    store, stats = request.app[CUTOUT_CACHE], request.app[CUTOUT_STATS]
    body = None
    if store is not None:
        body = await asyncio.to_thread(store.get, _cutout_rel(release, tile, x0, y0, w, h))
    cached = body is not None
    if cached:
        stats["hits"] += 1
        electrons = None
    else:
        stats["misses"] += 1
        body, electrons = await _fetched_cutout(request, release, tile, x0, y0, w, h)
    cache = request.app[SR_CACHE]
    if cache is not None and w == h == sr_cache.SR_BLOCK_SIZE:   # a viewer block
        key = (release, tile, x0, y0)
        if not cached:
            cache.note(key, electrons)
        elif cache.wants(key):                         # fetched before, maybe by another worker
            cache.note(key, _frame_electrons(body), at_least=2)
    timing = "cache;desc=disk" if cached else f"fetch;dur={decode_frame_meta(body)['fetch_ms']}"
    return web.Response(
        body=body, content_type=CONTENT_TYPE,
        headers={"Cache-Control": "public, max-age=31536000, immutable", "Server-Timing": timing},
    )


def decode_frame_meta(body: bytes) -> dict:
    """The JSON metadata of a cutout frame, without its pixels."""
    (n,) = struct.unpack("<I", body[4:8])
    return json.loads(body[8:8 + n])


async def fits_header(request: web.Request) -> web.Response:
    """The primary header of the band file a tile's cutouts come from, as the
    archive has it (80-character cards through ``END``, no padding): the viewer
    writes its FITS cutouts with it, so they carry Euclid's own keywords."""
    release = _release_param(request)
    tile = _tile_param(request.query.get("tile", ""))
    band = request.query.get("band", "")
    if band not in {b for b, _, _ in BANDS}:
        raise web.HTTPBadRequest(text=f"band must be one of {', '.join(b for b, _, _ in BANDS)}")
    image = (await _tile_images(request, release, tile))[band]
    try:
        raw = await request.app[BUCKETS][release].read(image.key, 0, image.data_offset)
    except (TimeoutError, UpstreamError, aiohttp.ClientError) as exc:
        raise web.HTTPBadGateway(text=f"bucket error: {exc}") from None
    end = next(i for i in range(0, len(raw), CARD) if raw[i:i + 8] == b"END     ")
    return web.Response(body=raw[:end + CARD], content_type="text/plain", charset="ascii",
                        headers={"Cache-Control": "public, max-age=86400",
                                 "X-Euclid-File": image.key.rsplit("/", 1)[-1]})


async def sr_block(request: web.Request) -> web.Response:
    cache = request.app[SR_CACHE]
    no_store = {"Cache-Control": "no-store"}
    if cache is None:
        raise web.HTTPNotFound(text="no SR cache on this server", headers=no_store)
    release = _release_param(request)
    tile = _tile_param(request.query.get("tile", ""))
    x0, y0 = _int_param(request, "x0"), _int_param(request, "y0")
    if request.query.get("m") != cache.model_id:
        raise web.HTTPNotFound(text=f"the cache holds model {cache.model_id}", headers=no_store)
    key = (release, tile, x0, y0)
    body = cache.get(key)
    if body is None:
        store = request.app[CUTOUT_CACHE]
        if store is not None and cache.wants(key):
            n = sr_cache.SR_BLOCK_SIZE
            frame = await asyncio.to_thread(store.get, _cutout_rel(release, tile, x0, y0, n, n))
            if frame is not None:                      # fetched before: a repeat view
                cache.note(key, _frame_electrons(frame), at_least=2)
        raise web.HTTPNotFound(text="not cached", headers=no_store)
    # The URL names the model, so a cached copy can never be stale.
    return web.Response(body=body, content_type=sr_cache.CONTENT_TYPE,
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})


async def sr_info(request: web.Request) -> web.Response:
    cache = request.app[SR_CACHE]
    return web.json_response({"enabled": cache is not None, **(cache.describe() if cache else {})},
                             headers={"Cache-Control": "no-store"})


def default_sr_cache() -> sr_cache.SRCache | None:
    """The cache the environment asks for (module doc), or None."""
    if os.environ.get("SR_CACHE", "on").lower() in ("off", "0", "no") or sr_cache.ort is None \
            or not MODEL_FILE.is_file():
        return None
    threads = int(os.environ.get("SR_THREADS", "0")) or available_cpus()
    runner = sr_cache.OnnxRunner(MODEL_FILE, threads)
    return sr_cache.SRCache(Path(os.environ.get("SR_CACHE_DIR", "/tmp/polish-sr")), runner,
                            min_hits=int(os.environ.get("SR_CACHE_MIN_HITS", "2")),
                            max_bytes=int(float(os.environ.get("SR_CACHE_MAX_GB", "5")) * (1 << 30)))


def default_cutout_cache() -> DiskCache | None:
    """The cutout cache the environment asks for (module doc), or None."""
    if os.environ.get("CUTOUT_CACHE", "on").lower() in ("off", "0", "no"):
        return None
    return DiskCache(Path(os.environ.get("CUTOUT_CACHE_DIR", "/tmp/polish-cutouts")),
                     int(float(os.environ.get("CUTOUT_CACHE_MAX_GB", "2")) * (1 << 30)), ".cut")


def cors_middleware(origins: list[str]):
    def add_cors(request: web.Request, headers) -> None:
        origin = request.headers.get("Origin")
        if "*" in origins:
            headers["Access-Control-Allow-Origin"] = "*"
        elif origin in origins:
            headers["Access-Control-Allow-Origin"] = origin
            headers["Vary"] = "Origin"
        headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        headers["Access-Control-Expose-Headers"] = "Server-Timing, X-Euclid-File"

    @web.middleware
    async def middleware(request: web.Request, handler):
        if request.method == "OPTIONS":
            response = web.Response(status=204)
        else:
            try:
                response = await handler(request)
            except web.HTTPException as exc:
                add_cors(request, exc.headers)   # browsers can read the error text too
                raise
        add_cors(request, response.headers)
        return response

    return middleware


def create_app(bucket_url: str | None = None, *, origins: list[str] | None = None,
               concurrency: int | None = None, max_cutout: int | None = None,
               sr: sr_cache.SRCache | None | str = "env",
               cutouts: DiskCache | None | str = "env") -> web.Application:
    """``sr``: the SR cache, None for none, or "env" for :func:`default_sr_cache`;
    ``cutouts`` likewise for :func:`default_cutout_cache`."""
    bucket_url = bucket_url or os.environ.get("EUCLID_BUCKET_URL")
    if origins is None:
        origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
    concurrency = concurrency or int(os.environ.get("S3_CONCURRENCY", "64"))
    app = web.Application(middlewares=[no_store_by_default, isolation_middleware,
                                       cors_middleware(origins)])
    app[MAX_CUTOUT] = max_cutout or int(os.environ.get("MAX_CUTOUT", "1024"))
    app[SR_CACHE] = default_sr_cache() if sr == "env" else sr
    app[CUTOUT_CACHE] = default_cutout_cache() if cutouts == "env" else cutouts
    app[CUTOUT_STATS] = {"hits": 0, "misses": 0, "shared": 0}
    app[INFLIGHT] = {}
    # Tile indexes are read once and served as-is (compressed per request).
    app[INDEXES] = {r: (INDEX_DIR / f"{r}.json").read_bytes()
                    for r in RELEASES if (INDEX_DIR / f"{r}.json").is_file()}

    async def lifecycle(app: web.Application):
        connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(total=60, sock_read=20)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            shared = asyncio.Semaphore(concurrency)     # one budget across releases
            app[BUCKETS] = {r: Bucket(session, bucket_url or conf["bucket"], conf["prefix"], limit=shared)
                            for r, conf in RELEASES.items()}
            yield
        if app[SR_CACHE] is not None:
            app[SR_CACHE].close()

    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/tiles", tile_index)
    app.router.add_get("/v1/tile/{tile}", tile_info)
    app.router.add_get("/v1/cutout", cutout)
    app.router.add_get("/v1/header", fits_header)
    app.router.add_get("/v1/sr", sr_block)
    app.router.add_get("/v1/sr/info", sr_info)
    if STATIC_DIR.is_dir():
        app.router.add_get("/", viewer_page)
        app.router.add_static("/static/", STATIC_DIR)
    return app


async def viewer_page(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


@web.middleware
async def no_store_by_default(request: web.Request, handler):
    """``Cache-Control: no-store`` on every response that sets none of its own, and
    on every error. A CDN in front (Railway's has a default TTL for responses
    without one) must never keep a transient 502, a 500, or ``/health``."""
    try:
        response = await handler(request)
    except web.HTTPException as exc:
        exc.headers["Cache-Control"] = "no-store"
        raise
    except Exception:
        logging.getLogger("aiohttp.server").exception("Error handling request")
        raise web.HTTPInternalServerError(headers={"Cache-Control": "no-store"}) from None
    response.headers.setdefault("Cache-Control", "no-store")
    return response


@web.middleware
async def isolation_middleware(request: web.Request, handler):
    """Cross-origin isolation for the viewer: multi-threaded WebAssembly (the
    model's CPU fallback) needs SharedArrayBuffer, which needs COOP + COEP.
    ``credentialless`` rather than ``require-corp``: the map (Aladin Lite)
    loads HiPS tiles and assets from CDS/ESA servers that send CORS but not
    CORP. Browsers without credentialless (Safari) are simply not isolated and
    the model's CPU fallback runs single-threaded there."""
    response = await handler(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
    response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


MAX_AUTO_WORKERS = 4


def cgroup_cpu_limit(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """The container's CPU quota in CPUs (cgroup v2 ``cpu.max``, else the v1 CFS
    quota), or None when there is none."""
    try:
        quota, period = (root / "cpu.max").read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota = int((root / "cpu" / "cpu.cfs_quota_us").read_text())
        period = int((root / "cpu" / "cpu.cfs_period_us").read_text())
        return None if quota <= 0 else quota / period
    except (OSError, ValueError):
        return None


def available_cpus() -> int:
    """CPUs this process may use: its CPU affinity, lowered to the container's quota
    (``os.cpu_count()`` counts the host's CPUs, not the container's)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                             # pragma: no cover - not Linux
        n = os.cpu_count() or 1
    limit = cgroup_cpu_limit()
    if limit is not None:
        n = min(n, math.ceil(limit))
    return max(1, n)


def worker_count() -> int:
    """``WORKERS``, else the container's CPUs, at most ``MAX_AUTO_WORKERS``."""
    raw = os.environ.get("WORKERS", "").strip()
    return max(1, int(raw)) if raw else min(available_cpus(), MAX_AUTO_WORKERS)


def serve(port: int) -> None:
    """One worker: this process serves the app (sharing the port when ``REUSE_PORT=1``)."""
    web.run_app(create_app(), host="0.0.0.0", port=port, reuse_port=os.environ.get("REUSE_PORT") == "1",
                access_log_format='%a "%r" %s %b %Tf')


def run_workers(n: int, port: int) -> int:
    """Run ``n`` workers (this script with ``WORKERS=1 REUSE_PORT=1``) on one port, restart
    any that exits, pass SIGTERM/SIGINT on to them, and return the exit status: 1 if
    workers kept exiting (more than 2n times in a minute), else 0."""
    procs: dict[int, subprocess.Popen] = {}
    stopping = False

    def spawn(i: int) -> None:
        env = {**os.environ, "WORKERS": "1", "REUSE_PORT": "1", "PORT": str(port),
               "WORKER_INDEX": str(i), "WORKER_TOTAL": str(n)}
        env.setdefault("SR_THREADS", "1")               # one low-priority model thread per worker
        procs[i] = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], env=env)

    def stop(signum, _frame) -> None:
        nonlocal stopping
        stopping = True
        for proc in procs.values():
            if proc.poll() is None:
                proc.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"cutout server: {n} workers on port {port} ({available_cpus()} CPUs available)", flush=True)
    for i in range(n):
        spawn(i)
    exits: list[float] = []
    failed = False
    while not stopping:
        time.sleep(0.5)
        for i, proc in list(procs.items()):
            if stopping or proc.poll() is None:
                continue
            now = time.monotonic()
            exits = [t for t in exits if now - t < 60] + [now]
            if len(exits) > 2 * n:
                print("cutout server: workers keep exiting; stopping", flush=True)
                failed = True
                stop(signal.SIGTERM, None)
                break
            print(f"cutout server: worker {i} exited with {proc.returncode}; restarting", flush=True)
            spawn(i)
    for proc in procs.values():
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return 1 if failed else 0


if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", "8080"))
    WORKERS = worker_count()
    if WORKERS == 1:
        serve(PORT)
    else:
        sys.exit(run_workers(WORKERS, PORT))
