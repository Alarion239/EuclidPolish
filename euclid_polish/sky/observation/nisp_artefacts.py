"""Artifacts in a single NISP band: the mask of the viewer, and real stamps for training.

DR1 mosaics show bright light in one NISP band with nothing in the others: arcs of unmasked persistence,
25 to 240 sigma high, and remnants of cosmic rays and hot pixels. No real source does that. A model that
takes an arc for a source darkens the light around it in every band.

* :func:`single_band_artefacts` finds such pixels. The viewer masks its input in the same way
  (``single_band_artefacts`` in services/cutout/sr_cache.py and ``artefactMask`` in
  static/model_worker.js), and a test keeps the three equal.
* :class:`ArtefactLibrary` pastes real artifacts into a training input. The stamps were cut from 255 DR1
  windows with the same criterion by ``scripts/build_nisp_artefact_library.py``.

The training setting ``nisp_artefacts`` has four values. ``"pasted"`` pastes stamps into the observation, so
that the network learns to leave them out by itself. ``"real"`` pastes stamps and then masks the observation,
``"mask"`` only masks it, and a network trained with one of these two needs the mask on every input. ``"off"``
does nothing. The target is never changed.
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
MODES = ("off", "mask", "real", "pasted")
#: The modes that mask, and that paste.
MASKING, PASTING = ("mask", "real"), ("real", "pasted")
LIBRARY_PATH = Path(__file__).with_name("nisp_artefact_library.npz")
MIN_PIXELS = 100
#: :func:`sky_noise` compares pixels this far apart. On nearly empty DR1 crops their differences give a noise
#: smaller by this factor (1.18, 1.21 and 1.23 in Y, J and H), because the noise of neighbors is correlated.
SKY_NOISE_LAG, SKY_NOISE_FACTOR = 3, 1.2

_GAUSS1 = np.exp(-0.5 * np.arange(-4, 5) ** 2)
_GAUSS1 /= _GAUSS1.sum()                # scipy.ndimage.gaussian_filter(sigma=1): radius 4


def validate_mode(mode) -> str:
    """Return the setting ``nisp_artefacts`` as one of :data:`MODES`.

    Parameters
    ----------
    mode : str, bool or None
        None, False and the empty string mean ``"off"``.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the mode is unknown.
    """
    m = "off" if mode in (None, False, "") else str(mode)
    if m not in MODES:
        raise ValueError(f"nisp_artefacts must be one of {MODES}, got {mode!r}")
    return m


def _smooth1(img: np.ndarray) -> np.ndarray:
    """Smooth an image with a Gaussian of one pixel, mirrored at the edges."""
    n, w = img.shape
    p = np.pad(img, 4, mode="symmetric")
    h = np.zeros((p.shape[0], w))
    for i in range(9):
        h += _GAUSS1[i] * p[:, i:i + w]
    smooth = np.zeros((n, w))
    for i in range(9):
        smooth += _GAUSS1[i] * h[i:i + n]
    return smooth


def _nearest_measured(z: np.ndarray, good: np.ndarray, y: int, x: int) -> np.ndarray:
    """The measured pixels of the smallest square around ``(y, x)`` that has any, or none."""
    for r in ARTEFACT_RIM:
        square = np.s_[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        rim = z[square][good[square]]
        if rim.size:
            return rim
    return np.zeros(0)


def grow4(m: np.ndarray) -> np.ndarray:
    """Grow a mask by its four neighbors."""
    g = m.copy()
    g[1:] |= m[:-1]
    g[:-1] |= m[1:]
    g[:, 1:] |= m[:, :-1]
    g[:, :-1] |= m[:, 1:]
    return g


def band_noise(plane: np.ndarray) -> float:
    """Noise of one band, from the median absolute deviation.

    Parameters
    ----------
    plane : ndarray, shape (H, W)
        The band. Pixels that are 0 or not finite do not count.

    Returns
    -------
    float
        1.4826 times the deviation of every :data:`ARTEFACT_STRIDE`-th pixel, in the unit of ``plane``. 0
        with fewer than :data:`MIN_PIXELS` pixels.
    """
    v = plane[np.isfinite(plane) & (plane != 0)]
    if v.size < MIN_PIXELS:
        return 0.0
    v = v[::ARTEFACT_STRIDE].astype(np.float64)
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def sky_noise(plane: np.ndarray) -> float:
    """Noise of one band that the light of a large galaxy or a halo does not raise.

    On a crop full of light the deviation of :func:`band_noise` is that of the light, several times the noise.
    The differences between pixels :data:`SKY_NOISE_LAG` apart, along every second row and column, hardly see
    it.

    Parameters
    ----------
    plane : ndarray, shape (H, W)
        The band. Pixels that are 0 or not finite do not count.

    Returns
    -------
    float
        The smaller of the two estimates, in the unit of ``plane``. 0 with fewer than :data:`MIN_PIXELS`
        pixels.
    """
    noise, lag = band_noise(plane), SKY_NOISE_LAG
    pairs = [(lines[:, lag:], lines[:, :-lag]) for lines in (plane[::2], plane[:, ::2].T)]
    differences = np.concatenate([(a - b)[np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)]
                                  for a, b in pairs])
    if differences.size < MIN_PIXELS:
        return noise
    spread = 1.4826 * float(np.median(np.abs(differences.astype(np.float64)))) / np.sqrt(2)
    return min(noise, SKY_NOISE_FACTOR * spread)


def artefact_cores(electrons: np.ndarray):
    """Find the artifact pixels before the mask is grown.

    A NISP pixel is flagged above :data:`ARTEFACT_SIGMA` if every other band, smoothed by a Gaussian of one
    pixel, is below :data:`ARTEFACT_OTHERS`. The core of a saturated star is an exception, because it can be
    blank in some bands and measured in others. It is recognized by its bright wings: the nearest measured
    pixels of the blank band, within 3, 6 or 12 pixels (:data:`ARTEFACT_RIM`), have a median above
    :data:`ARTEFACT_RIM_SIGMA`. Blanks of persistence lie in empty sky, so the arcs beside them stay flagged.

    Parameters
    ----------
    electrons : ndarray, shape (4, H, W), electrons
        Bands VIS, Y, J, H on the first axis. 0 means blank.

    Returns
    -------
    cores : ndarray of bool, shape (4, H, W), or None
        The flagged pixels. None if a band has fewer than :data:`MIN_PIXELS` measured pixels.
    z : ndarray, shape (4, H, W)
        Every band in units of its noise.
    good : ndarray of bool, shape (4, H, W)
        The pixels that are not blank.
    """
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
                rim = _nearest_measured(z[j], good[j], int(y), int(x))
                if rim.size and np.median(rim) > ARTEFACT_RIM_SIGMA:
                    m[y, x] = False
                    break
        cores[b] = m
    return cores, z, good


def single_band_artefacts(electrons: np.ndarray) -> np.ndarray:
    """Mask of the single-band artifacts, as the viewer makes it.

    Parameters
    ----------
    electrons : ndarray, shape (4, H, W), electrons
        Bands VIS, Y, J, H on the first axis. 0 means blank.

    Returns
    -------
    ndarray of bool, shape (4, H, W)
        The pixels of :func:`artefact_cores`, grown :data:`ARTEFACT_GROW` times by their four neighbors,
        without blank pixels. VIS is never masked.
    """
    cores, _, good = artefact_cores(electrons)
    out = np.zeros(good.shape, bool)
    if cores is None:
        return out
    for b in (1, 2, 3):
        m = cores[b]
        for _ in range(ARTEFACT_GROW):
            m = grow4(m)
        out[b] = m & good[b]
    return out


def mask_field(lr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Set the single-band artifacts of an observation to 0.

    Parameters
    ----------
    lr : ndarray, shape (H, W, 4), electrons
        The observation. It is not changed.

    Returns
    -------
    masked : ndarray, shape (H, W, 4), float32, electrons
        Copy with the artifacts at 0.
    mask : ndarray of bool, shape (H, W, 4)
        The pixels that were set.
    """
    lr = np.asarray(lr, np.float32)
    m = np.moveaxis(single_band_artefacts(np.moveaxis(lr, -1, 0)), 0, -1)
    out = lr.copy()
    out[m] = 0.0
    return out, m


class ArtefactLibrary:
    """Stamps of real single-band artifacts in DR1, with their density on the sky.

    Parameters
    ----------
    path : path-like, optional
        The ``.npz`` file with the stamps.

    Attributes
    ----------
    band : ndarray of int, shape (n,)
        Band of each stamp: 1, 2 or 3 for Y, J or H.
    shape : ndarray of int, shape (n, 2)
        Height and width of each stamp.
    density : ndarray
        Artifacts per million pixels in each DR1 window.
    n : int
        Number of stamps.
    """

    def __init__(self, path: Path = LIBRARY_PATH) -> None:
        d = np.load(path, allow_pickle=False)
        self.band = d["band"].astype(np.int64)              # 1..3 (Y, J, H)
        self.shape = d["shape"].astype(np.int64)            # (n, 2)
        self.offset = d["offset"].astype(np.int64)          # into values
        self.values = d["values"].astype(np.float32)        # sigma units, flattened
        self.density = d["density_per_mpx"].astype(np.float64)
        self.n = int(self.band.size)

    def stamp(self, k: int) -> np.ndarray:
        """Stamp ``k``, shape ``(h, w)``, in units of the noise of the window it came from."""
        h, w = self.shape[k]
        o = self.offset[k]
        return self.values[o:o + h * w].reshape(h, w)

    def stamp_above_surroundings(self, k: int) -> np.ndarray:
        """Stamp ``k`` without the light around the artifact.

        Some stamps, most of them faint ones in H, are peaks of the noise on the extended light of a red
        galaxy. What a stamp holds two pixels outside its core is taken away from all of it, so that only the
        artifact is left.
        """
        stamp = self.stamp(k)
        inner = grow4(stamp > ARTEFACT_SIGMA)
        ring = grow4(inner) & ~inner
        return np.maximum(stamp - np.median(stamp[ring]), 0) if ring.any() else stamp

    def inject(self, lr: np.ndarray, rng: np.random.Generator, *, masked: bool = True) -> np.ndarray:
        """Paste real artifacts into an observation.

        The density is that of a random DR1 window. Every stamp is turned by a multiple of 90 degrees, flipped
        in half of the cases, and put at a random place in its own band, scaled to the noise of that band.

        Parameters
        ----------
        lr : ndarray, shape (H, W, 4), electrons
            The observation. It is not changed.
        rng : numpy.random.Generator
            Random source.
        masked : bool, optional
            Whether the mask of the viewer follows. If it does not, the network sees every stamp and learns
            that nothing is there. The light of sources must then not count as artifact, nor make the stamps
            brighter: they are pasted :meth:`above their surroundings <stamp_above_surroundings>`, in units
            of :func:`sky_noise`. Otherwise they are pasted whole, in units of :func:`band_noise`. Both draw
            the same random numbers.

        Returns
        -------
        ndarray, shape (H, W, 4), float32, electrons
            Copy with the artifacts. Blank pixels stay 0.
        """
        out = np.array(lr, np.float32)
        h, w = out.shape[:2]
        dens = float(self.density[rng.integers(self.density.size)])
        n = int(rng.poisson(dens * h * w / 1e6))
        if n == 0:
            return out
        noise, stamp = (band_noise, self.stamp) if masked else (sky_noise, self.stamp_above_surroundings)
        drawn = rng.integers(0, self.n, n)
        sig = {b: noise(out[..., b]) for b in set(self.band[drawn].tolist())}
        for k in drawn:
            b = int(self.band[k])
            s = np.rot90(stamp(int(k)), int(rng.integers(4)))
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
    """The stamps of :data:`LIBRARY_PATH`, read once."""
    return ArtefactLibrary(Path(path))
