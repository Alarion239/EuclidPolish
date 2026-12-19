"""Server-side super-resolution cache for the viewer.

The browser super-resolves every block itself. When the same viewer block (a
``SR_BLOCK_SIZE``-pixel cutout: 256² kept + 32-pixel margins) has been fetched
``min_hits`` times, the server runs the same ONNX model on it in the
background (ONNX Runtime, CPU) and keeps the result on disk; from then on
``GET /v1/sr`` serves it and the browser skips its own inference.

The server also starts a block (``wants`` + ``start``) when it sees a repeat in a
way every worker process can tell: a viewer block already in its cutout cache is
fetched again, or ``/v1/sr`` misses on one (the case behind a CDN, which answers
repeat cutouts itself). The model runs on one background thread per process at
a lowered priority (nice +10), so it only takes CPU the cutout requests leave.

What is stored is exactly what the browser would compute: the model's output
on the block's asinh features (``features``, the same as ``features`` in
static/model_worker.js and ``scripts/viewer_selftest.py``) after the same
single-band artefact mask (``single_band_artefacts``, ``artefactMask`` there),
cropped to the kept 512²
centre, band-major (4, 512, 512) electrons per 0.05″ pixel, as bfloat16 (3
significant digits, float32's range: display precision, and half the bytes).
The browser masks NaN input pixels itself, as for its own results.

Entries live under ``<dir>/<model id>/<release>/<tile>/<x0>_<y0>.sr`` (model
id = the ONNX file's hash, so a new model starts a fresh cache) in a
``disk_cache.DiskCache`` the worker processes share; the least recently used
entries are deleted beyond ``max_bytes``. Hit counts are in memory, per process.

SR frame (``application/x-euclid-sr``)::

    b"EPSR"                     4 bytes  magic
    uint32 little-endian        4 bytes  length n of the JSON metadata
    JSON metadata               n bytes  UTF-8 (model, shape, dtype)
    zero padding                to an 8-byte boundary
    uint16 little-endian        bfloat16 bits, band-major (4, 2B, 2B)
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from disk_cache import DiskCache

try:                                   # the server runs without it (no cache)
    import onnxruntime as ort
except ImportError:                    # pragma: no cover - depends on the image
    ort = None

MAGIC = b"EPSR"
CONTENT_TYPE = "application/x-euclid-sr"
KNEES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)    # blocks_worker.js KNEES
SR_MARGIN = 32                          # viewer.js M
SR_BLOCK_SIZE = 256 + 2 * SR_MARGIN     # viewer.js N
MAX_HIT_KEYS = 200_000
CLAIM_S = 120                           # an older claim is a worker that died mid-run
# Single-band NISP artefacts (DR1's unmasked persistence arcs, cosmic-ray remnants):
# a pixel above ARTEFACT_SIGMA in one NISP band while every other band, smoothed
# by a 1-px Gaussian, stays below ARTEFACT_OTHERS. No real source does that (it
# would show in the neighbouring NISP band); the model reads such an arc as a
# bright source and darkens the light around it in every band (the viewer's
# "holes"). Grown by ARTEFACT_GROW px (4-connected) and set to 0, i.e. a blank,
# in the MODEL INPUT only: the Euclid side still shows the data as it is.
ARTEFACT_SIGMA, ARTEFACT_OTHERS, ARTEFACT_GROW = 5.0, 2.0, 2
ARTEFACT_RIM, ARTEFACT_RIM_SIGMA = (3, 6, 12), 10.0   # star cores: see artefact_cores
ARTEFACT_STRIDE = 4                     # noise from every 4th non-zero pixel (speed in the browser)
# Part of the model id: SRs cached for another model input are never served for this one.
INPUT_VERSION = b"input:artefact-mask-2"
_GAUSS1 = np.exp(-0.5 * np.arange(-4, 5) ** 2)
_GAUSS1 /= _GAUSS1.sum()                # scipy.ndimage.gaussian_filter(sigma=1): radius 4


def features(electrons: np.ndarray) -> np.ndarray:
    """(4, n, n) electrons, band-major → (1, n, n, 32) float32 model input:
    asinh(e/q) per knee, knee-major channels (k·4 + band), NaN → 0."""
    e = np.nan_to_num(np.asarray(electrons, np.float64), nan=0.0)
    e = np.moveaxis(e, 0, -1)                                    # (n, n, 4)
    x = np.concatenate([np.arcsinh(e / q) for q in KNEES], axis=-1)
    return x[None].astype(np.float32)


def _smooth1(img: np.ndarray) -> np.ndarray:
    """1-px Gaussian, mirror edges (scipy's ``reflect``), as artefactMask in model_worker.js."""
    n, w = img.shape
    p = np.pad(img, 4, mode="symmetric")
    h = sum(_GAUSS1[i] * p[:, i:i + w] for i in range(9))
    return sum(_GAUSS1[i] * h[i:i + n] for i in range(9))


def _grow4(m: np.ndarray) -> np.ndarray:
    g = m.copy()
    g[1:] |= m[:-1]
    g[:-1] |= m[1:]
    g[:, 1:] |= m[:, :-1]
    g[:, :-1] |= m[:, 1:]
    return g


def single_band_artefacts(electrons: np.ndarray) -> np.ndarray:
    """(4, n, n) electrons, band-major → bool (4, n, n): single-band NISP artefact
    pixels (see ARTEFACT_SIGMA). Noise per band = 1.4826 × MAD of every
    ARTEFACT_STRIDE-th of its non-zero, finite pixels in raster order (blanks are
    exact zeros); nothing is flagged in a band with fewer than 100 such pixels.
    A pixel where another band is blank (0) is NOT flagged when that band's
    nearest non-blank pixels (within 3, else 6, else 12 px: ARTEFACT_RIM) have a
    median above ARTEFACT_RIM_SIGMA:
    a saturated star's core, blank in some bands and still measured in others,
    ringed by its bright wings. Persistence blanks sit in sky, so the arcs beside
    them stay flagged."""
    e = np.nan_to_num(np.asarray(electrons, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    good = e != 0
    out = np.zeros(e.shape, bool)
    z = np.zeros_like(e)
    for b in range(4):
        v = e[b][good[b]]
        if v.size < 100:
            return out
        v = v[::ARTEFACT_STRIDE]
        sig = 1.4826 * float(np.median(np.abs(v - np.median(v))))
        if not sig > 0:
            return out
        z[b] = e[b] / sig
    zs = np.stack([_smooth1(z[b]) for b in range(4)])
    for b in (1, 2, 3):
        others = np.max(zs[[j for j in range(4) if j != b]], axis=0)
        m = (z[b] > ARTEFACT_SIGMA) & (others < ARTEFACT_OTHERS) & good[b]
        for y, x in zip(*np.nonzero(m), strict=True):
            for j in range(4):
                if j == b or good[j, y, x]:
                    continue
                for r in ARTEFACT_RIM:                  # the nearest measured ring
                    y0, y1 = max(y - r, 0), y + r + 1
                    x0, x1 = max(x - r, 0), x + r + 1
                    rim = z[j, y0:y1, x0:x1][good[j, y0:y1, x0:x1]]
                    if rim.size:
                        break
                if rim.size and np.median(rim) > ARTEFACT_RIM_SIGMA:
                    m[y, x] = False
                    break
        for _ in range(ARTEFACT_GROW):
            m = _grow4(m)
        out[b] = m & good[b]
    return out


def model_input(electrons: np.ndarray) -> np.ndarray:
    """``features`` of the block with its single-band artefacts blanked."""
    e = np.array(electrons, np.float32)
    e[single_band_artefacts(e)] = 0.0
    return features(e)


def to_bfloat16_bits(a: np.ndarray) -> np.ndarray:
    """float32 → bfloat16 bit patterns (uint16), rounded to nearest even."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bfloat16_bits(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, np.uint32) << 16).view(np.float32)


def encode_sr(meta: dict, bits: np.ndarray) -> bytes:
    head = json.dumps(meta, separators=(",", ":")).encode()
    pad = (-(8 + len(head))) % 8
    return MAGIC + struct.pack("<I", len(head)) + head + b"\0" * pad + bits.astype("<u2").tobytes()


def decode_sr(body: bytes) -> tuple[dict, np.ndarray]:
    """Inverse of :func:`encode_sr`, as float32 (4, 2B, 2B) (tests, Python clients)."""
    if body[:4] != MAGIC:
        raise ValueError("not an SR frame")
    (n,) = struct.unpack("<I", body[4:8])
    meta = json.loads(body[8:8 + n])
    start = 8 + n + (-(8 + n)) % 8
    bits = np.frombuffer(body[start:], dtype="<u2").reshape(meta["shape"])
    return meta, from_bfloat16_bits(bits)


class OnnxRunner:
    """The viewer's ONNX model on the CPU: features → kept SR centre (4, 2B, 2B)."""

    def __init__(self, model_path: Path, threads: int):
        if ort is None:
            raise RuntimeError("onnxruntime is not installed")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # Without the arena a worker holds ~110 MB instead of ~370 MB between runs
        # (each run ~18% slower: it is a background job).
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.model_id = hashlib.sha256(model_path.read_bytes() + INPUT_VERSION).hexdigest()[:12]
        self.threads = threads

    def __call__(self, electrons: np.ndarray) -> np.ndarray:
        y = self.session.run(None, {self.input: model_input(electrons)})[0][0]  # (2n, 2n, 4)
        m, k = 2 * SR_MARGIN, 2 * (electrons.shape[-1] - 2 * SR_MARGIN)
        return np.ascontiguousarray(np.moveaxis(y[m:m + k, m:m + k], -1, 0), np.float32)


def _lower_priority() -> None:
    """Pool initializer: nice +10 for this thread (Linux: priority is per thread)."""
    with contextlib.suppress(AttributeError, OSError):  # not Linux
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)


class SRCache:
    """Hit counting, background SR, and the on-disk store (see the module doc)."""

    def __init__(self, root: Path, runner, *, min_hits: int = 2, max_bytes: int = 5 << 30,
                 workers: int = 1, max_pending: int = 64):
        self.runner = runner
        self.model_id = runner.model_id
        self.store = DiskCache(Path(root) / self.model_id, max_bytes, ".sr")
        self.dir = self.store.dir
        self.min_hits, self.max_bytes, self.max_pending = min_hits, max_bytes, max_pending
        self.hits: OrderedDict[tuple, int] = OrderedDict()
        self.pending: set[tuple] = set()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sr",
                                       initializer=_lower_priority)
        self.lock = threading.Lock()
        self.stats = {"computed": 0, "served": 0, "failed": 0, "dropped": 0, "evicted": 0}
        self.compute_s = 0.0

    @property
    def bytes(self) -> int:
        return self.store.bytes

    @staticmethod
    def _rel(key: tuple) -> str:
        release, tile, x0, y0 = key
        return f"{release}/{tile}/{x0}_{y0}"

    def path(self, key: tuple) -> Path:
        return self.store.path(self._rel(key))

    def get(self, key: tuple) -> bytes | None:
        body = self.store.get(self._rel(key))
        if body is not None:
            self.stats["served"] += 1
        return body

    def note(self, key: tuple, electrons: np.ndarray, *, at_least: int = 0) -> bool:
        """Count one fetch of a viewer block; at ``min_hits`` start its SR in the
        background (with the electrons already in hand). True if it started.
        ``at_least``: what the count is known to be at least (2 for a block that
        is already in the cutout cache, whichever worker fetched it)."""
        n = max(self.hits.pop(key, 0) + 1, at_least)
        self.hits[key] = n
        while len(self.hits) > MAX_HIT_KEYS:
            self.hits.popitem(last=False)
        return n >= self.min_hits and self.wants(key) and self.start(key, electrons)

    def wants(self, key: tuple) -> bool:
        """Neither cached nor being computed in this process."""
        return key not in self.pending and not self.store.has(self._rel(key))

    def start(self, key: tuple, electrons: np.ndarray) -> bool:
        """Super-resolve ``key`` in the background unless it is already under way or too
        many blocks are queued. True if it started."""
        if key in self.pending:
            return False
        if len(self.pending) >= self.max_pending:
            self.stats["dropped"] += 1
            return False
        if not self._claim(key):                       # another worker is on it
            return False
        self.pending.add(key)
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(self.pool, self._compute, key, electrons)
        fut.add_done_callback(lambda f, k=key: self._done(k, f))
        return True

    def _claim_path(self, key: tuple) -> Path:
        return self.path(key).with_suffix(".claim")

    def _claim(self, key: tuple) -> bool:
        """Take ``key`` for this process: a file created with O_EXCL next to its entry,
        so that workers sharing the directory do not compute one block twice. A claim
        older than ``CLAIM_S`` belonged to a worker that died, and is taken over."""
        p = self._claim_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return True
            except FileExistsError:
                try:
                    if time.time() - p.stat().st_mtime < CLAIM_S:
                        return False
                    p.unlink()
                except FileNotFoundError:              # released meanwhile: try again
                    pass
        return False

    def _done(self, key: tuple, fut) -> None:
        self.pending.discard(key)
        if fut.exception() is not None:
            self.stats["failed"] += 1

    def _compute(self, key: tuple, electrons: np.ndarray) -> None:
        try:
            self._run(key, electrons)
        finally:
            self._claim_path(key).unlink(missing_ok=True)

    def _run(self, key: tuple, electrons: np.ndarray) -> None:
        t0 = time.perf_counter()
        sr = self.runner(electrons)
        dt = time.perf_counter() - t0
        meta = {"format": 1, "model": self.model_id, "release": key[0], "tile": key[1],
                "x0": key[2], "y0": key[3], "size": SR_BLOCK_SIZE, "margin": SR_MARGIN,
                "shape": list(sr.shape), "dtype": "bfloat16", "order": "band,row,col",
                "units": "electrons per SR pixel"}
        evicted = self.store.put(self._rel(key), encode_sr(meta, to_bfloat16_bits(sr)))
        with self.lock:
            self.stats["computed"] += 1
            self.stats["evicted"] += evicted
            self.compute_s += dt

    def describe(self) -> dict:
        done = self.stats["computed"]
        return {"model": self.model_id, "min_hits": self.min_hits, "entries_bytes": self.bytes,
                "max_bytes": self.max_bytes, "pending": len(self.pending), **self.stats,
                "mean_compute_ms": round(1000 * self.compute_s / done, 1) if done else None,
                "threads": getattr(self.runner, "threads", None)}

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
