"""Single-band NISP artefacts: real DR1 stamps for live training, and the
viewer's input mask, so the model is trained on what it is given.

DR1 mosaics hold bright light in ONE NISP band with nothing in the others:
unmasked persistence arcs (25-240 sigma crescents beside or between masked
persistence), cosmic-ray and hot-pixel remnants. No real source does that (it
would show in the neighbouring NISP band). Read as a bright source, an arc makes
the model darken the light around it in every band (the viewer's "holes",
2026-12-10).

* :func:`single_band_artefacts` is the viewer's mask (services/cutout/sr_cache.py
  ``single_band_artefacts``, static/model_worker.js ``artefactMask``; a test keeps
  the three equal): a pixel above ``ARTEFACT_SIGMA`` in one NISP band while every
  other band, smoothed by a 1-px Gaussian, stays below ``ARTEFACT_OTHERS``, grown
  ``ARTEFACT_GROW`` px (4-connected). Masked pixels are set to 0, a blank.
* :class:`ArtefactLibrary` pastes real artefacts into a training input: stamps
  cut from 255 DR1 windows by the same criterion (``scripts/build_nisp_artefact_library.py``),
  in units of their window's noise, at the per-field densities of the random and
  deep DR1 windows (Euclid-only data).

Live training (``nisp_artefacts``): ``"real"`` pastes library stamps into the LR
input, then masks it; ``"mask"`` only masks; ``"off"`` does neither. The HR
target is never touched.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

ARTEFACT_SIGMA, ARTEFACT_OTHERS, ARTEFACT_GROW = 5.0, 2.0, 2
ARTEFACT_RIM, ARTEFACT_RIM_SIGMA = (3, 6, 12), 10.0   # star cores: see artefact_cores
ARTEFACT_STRIDE = 4                     # noise from every 4th non-zero pixel
#: The viewer's model-input version (sr_cache.INPUT_VERSION): a real tile set
#: masked for training records it, and must match.
INPUT_VERSION = "input:artefact-mask-2"
MODES = ("off", "mask", "real")
LIBRARY_PATH = Path(__file__).with_name("nisp_artefact_library.npz")
MIN_PIXELS = 100

_GAUSS1 = np.exp(-0.5 * np.arange(-4, 5) ** 2)
_GAUSS1 /= _GAUSS1.sum()                # scipy.ndimage.gaussian_filter(sigma=1): radius 4


def validate_mode(mode) -> str:
    m = "off" if mode in (None, False, "") else str(mode)
    if m not in MODES:
        raise ValueError(f"nisp_artefacts must be one of {MODES}, got {mode!r}")
    return m


def _smooth1(img: np.ndarray) -> np.ndarray:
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


def band_noise(plane: np.ndarray) -> float:
    """1.4826 x MAD of every ARTEFACT_STRIDE-th non-zero finite pixel (raster
    order); 0 when fewer than MIN_PIXELS."""
    v = plane[np.isfinite(plane) & (plane != 0)]
    if v.size < MIN_PIXELS:
        return 0.0
    v = v[::ARTEFACT_STRIDE].astype(np.float64)
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def artefact_cores(electrons: np.ndarray):
    """(4, n, m) electrons, band-major (VIS, Y, J, H) -> (cores, z, good): the
    flagged pixels before growing (bool (4, n, m)), each band in units of its
    noise, and the non-blank pixels; cores is None when a band has fewer than
    MIN_PIXELS measured pixels (nothing is flagged then).

    A NISP pixel is flagged above ARTEFACT_SIGMA while every other band, smoothed
    by a 1-px Gaussian, stays below ARTEFACT_OTHERS, unless another band is blank
    (0) there and that band's nearest non-blank pixels (within 3, else 6, else
    12 px: ARTEFACT_RIM) have a median above ARTEFACT_RIM_SIGMA: a saturated star's core, blank in some bands
    and still measured in others, ringed by its bright wings. Persistence blanks
    sit in sky, so the arcs beside them stay flagged."""
    e = np.nan_to_num(np.asarray(electrons, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    good = e != 0
    z = np.zeros_like(e)
    for b in range(4):
        sig = band_noise(e[b])
        if not sig > 0:
            return None, z, good
        z[b] = e[b] / sig
    zs = np.stack([_smooth1(z[b]) for b in range(4)])
    cores = np.zeros(e.shape, bool)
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
        cores[b] = m
    return cores, z, good


def single_band_artefacts(electrons: np.ndarray) -> np.ndarray:
    """(4, n, m) electrons, band-major (VIS, Y, J, H) -> bool (4, n, m): the
    single-band NISP artefact pixels (:func:`artefact_cores` grown by
    ARTEFACT_GROW px, 4-connected, within measured pixels). Identical to the
    viewer's mask."""
    cores, _, good = artefact_cores(electrons)
    out = np.zeros(good.shape, bool)
    if cores is None:
        return out
    for b in (1, 2, 3):
        m = cores[b]
        for _ in range(ARTEFACT_GROW):
            m = _grow4(m)
        out[b] = m & good[b]
    return out


def mask_field(lr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 4) electrons -> (masked copy, bool (H, W, 4) mask): the
    artefacts set to 0, as the viewer does to its model input."""
    lr = np.asarray(lr, np.float32)
    m = np.moveaxis(single_band_artefacts(np.moveaxis(lr, -1, 0)), 0, -1)
    out = lr.copy()
    out[m] = 0.0
    return out, m


class ArtefactLibrary:
    """Real DR1 single-band artefact stamps and per-field densities."""

    def __init__(self, path: Path = LIBRARY_PATH) -> None:
        d = np.load(path, allow_pickle=False)
        self.band = d["band"].astype(np.int64)              # 1..3 (Y, J, H)
        self.shape = d["shape"].astype(np.int64)            # (n, 2)
        self.offset = d["offset"].astype(np.int64)          # into values
        self.values = d["values"].astype(np.float32)        # sigma units, flattened
        self.density = d["density_per_mpx"].astype(np.float64)
        self.n = int(self.band.size)

    def stamp(self, k: int) -> np.ndarray:
        h, w = self.shape[k]
        o = self.offset[k]
        return self.values[o:o + h * w].reshape(h, w)

    def inject(self, lr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(H, W, 4) electrons -> a copy with real artefacts pasted in: their
        number ~ Poisson(density x area), the density one real DR1 window's;
        each a random stamp, rotated by a random multiple of 90 degrees and
        maybe flipped, at a random position, in its own band, times that band's
        noise here. Blank pixels (exact 0) stay blank."""
        out = np.array(lr, np.float32)
        h, w = out.shape[:2]
        dens = float(self.density[rng.integers(self.density.size)])
        n = int(rng.poisson(dens * h * w / 1e6))
        if n == 0:
            return out
        sig = [band_noise(out[..., b]) for b in range(4)]
        for k in rng.integers(0, self.n, n):
            b = int(self.band[k])
            s = np.rot90(self.stamp(int(k)), int(rng.integers(4)))
            if rng.random() < 0.5:
                s = s[:, ::-1]
            sh, sw = s.shape
            if sh > h or sw > w or not sig[b] > 0:
                continue
            y, x = int(rng.integers(0, h - sh + 1)), int(rng.integers(0, w - sw + 1))
            plane = out[y:y + sh, x:x + sw, b]
            plane += np.where(plane != 0, s * np.float32(sig[b]), 0).astype(np.float32)
        return out


@lru_cache(maxsize=1)
def load_library(path: str = str(LIBRARY_PATH)) -> ArtefactLibrary:
    return ArtefactLibrary(Path(path))
