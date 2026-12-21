"""Detector artifacts that survive into a delivered mosaic band.

:func:`inject_artifacts` adds four kinds to one band:

* **Cosmic rays.** Each hit leaves its charge along a straight track, mostly 1 to 4 pixels long with an
  exponential tail of oblique tracks. The combination of dithered exposures removes nearly all hits;
  ``Band.cr_rate_factor`` is the share that survives.
* **Hot pixels** with extra charge that the detector masks missed.
* **Long faint streaks.** The MER pipeline (Romelli+ 2025, arXiv:2503.15305) masks the trails of cosmic
  rays, satellites and asteroids and the NISP persistence, then interpolates across the mask. The filled
  stripe has no noise of its own and shows as a ridge below one sigma. Roughly 30 to 50% of the Q1 VIS
  cutouts have one.
* **Dead pixels**, which lose the light that fell on them.

Mosaics have already been masked and resampled, so these are the rare leftovers.
:func:`~euclid_polish.sky.observation.noise.apply_archive_noise` adds them after the noise on the final
0.10 arcsec grid. Cosmic-ray rates are per area of detector; the band gives the pixel sizes to scale them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from euclid_polish.config import BandConfig


@dataclass(frozen=True)
class ArtifactConfig:
    """Per-frame artifact injection knobs.

    The defaults follow flight measurements (Schirmer+ 2025 NISP Instrument paper; Holmes+ 2012 SREM CR
    rate). Disable a class of artifacts by passing its ``add_*`` flag as False.
    ``cr_charge_median_e`` is the mean charge of a hit despite its name,
    which stored configurations rely on.
    """

    # Cosmic rays at L2, over the whole spectrum (Holmes+ 1989 and 2012; Euclid noise budget). About 1.6%
    # of the pixels of one VIS frame are flagged (Romelli+ 2025, arXiv:2503.15305), and the median over
    # four dithers leaves ~0.1%, the fraction the simulated stack should show.
    add_cosmic_rays:        bool  = True
    cr_rate_per_s_per_cm2:  float = 5.0             # hits/cm²/s
    # Scale, and so the mean, of the exponential distribution of the charge of one hit: a minimum-ionizing
    # particle through the 100 µm depleted layer.
    cr_charge_median_e:     float = 1500.0          # e⁻
    # Track length is drawn from Exp(mean=cr_track_length_mean) and
    # rounded to int (≥1). Most CR hits are short (1-2 native pixels),
    # but oblique-incidence GCR muons leave long tracks — the exponential
    # tail captures both regimes. Capped at cr_max_track_length to
    # bound the per-hit work.
    cr_track_length_mean:   float = 3.0             # native pixels
    cr_max_track_length:    int   = 25              # native pixels

    # Hot pixels left in a delivered mosaic, as a fraction and their mean charge. Real 256 x 256 tiles
    # show well below one per band.
    add_hot_pixels:         bool  = True
    hot_pixel_fraction:     float = 5.0e-6
    hot_pixel_charge_mean_e: float = 10000.0        # e⁻

    # Dead pixels lose their signal: they read ~0 with a scatter of this many local noise sigmas, so that
    # the network learns the spatial anomaly and not a constant (see :func:`inject_dead_pixels`).
    add_dead_pixels:         bool  = True
    dead_pixel_fraction:     float = 3.0e-4
    dead_pixel_jitter_sigma: float = 0.3            # dead-pixel value ~ N(0, this·σ_floor)

    # Long, faint, oblique streaks (see the module docstring): additive lines below 1 sigma, which show
    # only under a tight stretch. The amplitude is Uniform(min, max) in units of the local noise sigma,
    # with a random sign.
    add_streaks:               bool  = True
    streak_rate_per_kpix2:     float = 4.0          # streaks per (1000×1000) LR-pixel area
    streak_length_mean_pix:    float = 250.0        # exponentially distributed
    streak_length_min_pix:     int   = 40
    streak_length_max_pix:     int   = 2000
    streak_width_pix_min:      int   = 1
    streak_width_pix_max:      int   = 3
    streak_amp_sigma_min:      float = 0.3
    streak_amp_sigma_max:      float = 0.8

    def __post_init__(self) -> None:
        if self.cr_rate_per_s_per_cm2 < 0:
            raise ValueError("cr_rate_per_s_per_cm2 must be ≥ 0")
        if self.cr_charge_median_e <= 0:
            raise ValueError("cr_charge_median_e must be > 0")
        if self.cr_track_length_mean <= 0:
            raise ValueError("cr_track_length_mean must be > 0")
        if not (0.0 <= self.hot_pixel_fraction <= 1.0):
            raise ValueError("hot_pixel_fraction must be in [0, 1]")
        if self.hot_pixel_charge_mean_e <= 0:
            raise ValueError("hot_pixel_charge_mean_e must be > 0")
        if not (0.0 <= self.dead_pixel_fraction <= 1.0):
            raise ValueError("dead_pixel_fraction must be in [0, 1]")
        if self.dead_pixel_jitter_sigma < 0:
            raise ValueError("dead_pixel_jitter_sigma must be ≥ 0")
        if self.cr_max_track_length < 1:
            raise ValueError("cr_max_track_length must be ≥ 1")
        if self.streak_rate_per_kpix2 < 0:
            raise ValueError("streak_rate_per_kpix2 must be ≥ 0")
        if not (1 <= self.streak_length_min_pix <= self.streak_length_max_pix):
            raise ValueError("require 1 ≤ streak_length_min_pix ≤ streak_length_max_pix")
        if self.streak_length_mean_pix < self.streak_length_min_pix:
            raise ValueError("streak_length_mean_pix must be ≥ streak_length_min_pix")
        if not (1 <= self.streak_width_pix_min <= self.streak_width_pix_max):
            raise ValueError("require 1 ≤ streak_width_pix_min ≤ streak_width_pix_max")
        if not (0.0 <= self.streak_amp_sigma_min <= self.streak_amp_sigma_max):
            raise ValueError("require 0 ≤ streak_amp_sigma_min ≤ streak_amp_sigma_max")


# ---------------------------------------------------------------------------
# Cosmic-ray injection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CosmicRayHits:
    """Cosmic rays on one 2-D image, one entry per hit.

    Parameters
    ----------
    x, y : ndarray of int, shape (N,)
        Pixel where the track starts.
    charge_e : ndarray, shape (N,), electrons
        Charge of the whole track.
    angle : ndarray, shape (N,), radians
        Direction of the track from the x axis.
    length : ndarray of int, shape (N,), pixels
        Length of the track, at least 1.
    """

    x: np.ndarray
    y: np.ndarray
    charge_e: np.ndarray
    angle: np.ndarray
    length: np.ndarray


def draw_cosmic_rays(
    shape: tuple[int, int],
    mean_count: float,
    rng: np.random.Generator,
    *,
    charge_mean_e: float,
    length_mean: float,
    length_max: int,
) -> CosmicRayHits:
    """Draw the cosmic rays of one image.

    The number is Poisson, positions and directions are uniform, charges and lengths exponential. The
    tail of the lengths holds the few particles that cross the detector at a shallow angle.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the image.
    mean_count : float
        Expected number of hits on the image.
    rng : numpy.random.Generator
        Random source.
    charge_mean_e : float
        Mean charge of a hit in electrons.
    length_mean : float
        Mean of the exponential law of track lengths in pixels.
    length_max : int
        Longest track in pixels.

    Returns
    -------
    CosmicRayHits
    """
    height, width = shape
    n_hits = int(rng.poisson(mean_count)) if mean_count > 0 else 0
    return CosmicRayHits(
        x=rng.integers(0, width, size=n_hits),
        y=rng.integers(0, height, size=n_hits),
        charge_e=rng.exponential(scale=charge_mean_e, size=n_hits),
        angle=rng.uniform(0.0, np.pi, size=n_hits),
        length=np.clip(np.round(rng.exponential(scale=length_mean, size=n_hits)).astype(int), 1, length_max),
    )


def deposit_cosmic_rays(image_e: np.ndarray, hits: CosmicRayHits) -> np.ndarray:
    """Return a copy of a 2-D image with the charge of ``hits``, spread evenly along each track.

    The part of a track outside the image is lost.
    """
    height, width = image_e.shape
    out = image_e.astype(np.float64, copy=True)
    for x0, y0, charge, angle, length in zip(
            hits.x, hits.y, hits.charge_e, hits.angle, hits.length, strict=True):
        dx, dy = np.cos(angle), np.sin(angle)
        for step in range(length):
            x, y = int(round(x0 + step * dx)), int(round(y0 + step * dy))
            if 0 <= x < width and 0 <= y < height:
                out[y, x] += charge / length
    return out.astype(image_e.dtype, copy=False)


def expected_cosmic_ray_count(
    image_shape: tuple[int, int],
    band: BandConfig,
    cfg: ArtifactConfig,
) -> float:
    """Expected number of CR hits for one frame at this band's exposure.

    ``image_shape`` is in LR archive pixels (typically 0.10″/pix). VIS 1:1,
    NISP 1:9.
    """
    if not cfg.add_cosmic_rays or cfg.cr_rate_per_s_per_cm2 == 0:
        return 0.0
    H, W = image_shape
    # Detector pixel area in cm² (1 µm = 1e-4 cm).
    det_area_cm2 = (band.detector_pixel_um * 1e-4) ** 2
    # Number of *native* detector pixels covered by the frame.
    pix_ratio   = band.native_detector_scale_arcsec / band.pixel_scale_lr_arcsec
    n_native_pixels = (H * W) / (pix_ratio ** 2)
    t_total = band.exposure_time_s * band.n_exposures
    return (cfg.cr_rate_per_s_per_cm2 * det_area_cm2 * n_native_pixels * t_total
            * float(band.cr_rate_factor))


def inject_cosmic_rays(
    image_e: np.ndarray,
    band: BandConfig,
    rng: np.random.Generator,
    cfg: ArtifactConfig,
) -> np.ndarray:
    """Return one band with its cosmic rays, at the rate of ``cfg`` and ``band``."""
    if not cfg.add_cosmic_rays:
        return image_e
    hits = draw_cosmic_rays(
        image_e.shape, expected_cosmic_ray_count(image_e.shape, band, cfg), rng,
        charge_mean_e=cfg.cr_charge_median_e, length_mean=cfg.cr_track_length_mean,
        length_max=cfg.cr_max_track_length)
    return deposit_cosmic_rays(image_e, hits) if hits.x.size else image_e


# ---------------------------------------------------------------------------
# Hot pixels
# ---------------------------------------------------------------------------

def draw_hot_pixels(
    shape: tuple[int, ...], fraction: float, charge_mean_e: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw which pixels are hot and their extra charge.

    The positions are new in every image, unlike on a real detector, so that a network cannot learn them
    by heart.

    Parameters
    ----------
    shape : tuple of int
        Shape of the image.
    fraction : float
        Probability of each pixel to be hot.
    charge_mean_e : float
        Mean of the exponential law of the extra charge in electrons.
    rng : numpy.random.Generator
        Random source.

    Returns
    -------
    mask : ndarray of bool, shape ``shape``
        The hot pixels.
    charge_e : ndarray, shape (N,), electrons
        Their extra charge, in the order of ``image[mask]``.
    """
    mask = rng.random(shape) < fraction
    return mask, rng.exponential(scale=charge_mean_e, size=int(mask.sum()))


def inject_hot_pixels(
    image_e: np.ndarray,
    rng: np.random.Generator,
    cfg: ArtifactConfig,
) -> np.ndarray:
    """Return one band with its hot pixels."""
    if not cfg.add_hot_pixels or cfg.hot_pixel_fraction <= 0:
        return image_e
    mask, charge_e = draw_hot_pixels(
        image_e.shape, cfg.hot_pixel_fraction, cfg.hot_pixel_charge_mean_e, rng)
    out = image_e.copy()
    out[mask] += charge_e.astype(image_e.dtype)
    return out


# ---------------------------------------------------------------------------
# Dead / unresponsive pixels
# ---------------------------------------------------------------------------

def inject_dead_pixels(
    image_e: np.ndarray,
    rng: np.random.Generator,
    cfg: ArtifactConfig,
    local_sigma_e: float = 0.0,
) -> np.ndarray:
    """Return one band in which random pixels have lost their light.

    Each pixel is dead with probability ``cfg.dead_pixel_fraction``. It reads the background, not its own
    light, so a network has to fill it in from its neighbors. The value comes from
    ``N(0, dead_pixel_jitter_sigma * local_sigma_e)`` rather than being exactly 0, so that the network
    looks for the anomaly and not for one constant. Without a ``local_sigma_e`` it is 0. The positions are
    new in every image, as for hot pixels.
    """
    if not cfg.add_dead_pixels or cfg.dead_pixel_fraction <= 0:
        return image_e
    mask = rng.random(image_e.shape) < cfg.dead_pixel_fraction
    if not mask.any():
        return image_e
    n = int(mask.sum())
    sigma = max(0.0, cfg.dead_pixel_jitter_sigma * float(local_sigma_e))
    vals = (rng.normal(0.0, sigma, size=n) if sigma > 0
            else np.zeros(n)).astype(image_e.dtype)
    out = image_e.copy()
    out[mask] = vals
    return out


# ---------------------------------------------------------------------------
# Long faint masked-trail streaks
# ---------------------------------------------------------------------------

def expected_streak_count(
    image_shape: tuple[int, int],
    cfg: ArtifactConfig,
) -> float:
    """Mean number of streaks per frame for this image area.

    ``streak_rate_per_kpix2`` is normalized to a (1000×1000)-pixel area so
    the same setting applies regardless of the actual LR frame size.
    """
    if not cfg.add_streaks or cfg.streak_rate_per_kpix2 == 0:
        return 0.0
    H, W = image_shape
    return cfg.streak_rate_per_kpix2 * (H * W) / 1.0e6


def inject_streaks(
    image_e: np.ndarray,
    rng: np.random.Generator,
    cfg: ArtifactConfig,
    local_sigma_e: float,
) -> np.ndarray:
    """Add long faint additive ridges that mimic MER-masked trail interpolation.

    Each streak has:
      - random midpoint anywhere in the frame
      - random orientation in [0, π) (no preferred direction — these come
        from cosmic rays, satellites, asteroids, persistence — all unrelated
        to the readout axis)
      - exponentially distributed length, clamped to [min, max]
      - integer width drawn uniform on [w_min, w_max]
      - signed amplitude ``A`` drawn from
        ``Uniform([sigma_min, sigma_max]) · sign · local_sigma_e``
      - Gaussian cross-section across the spine (full width ≈ width_pix)

    ``local_sigma_e`` is the sky scatter of single pixels. The caller gives
    it, because an estimate from the image would be biased by the sources.

    The amplitude is intentionally sub-σ (typically 0.3–0.8 σ): the
    streaks are invisible at normal stretches and only emerge under tight
    background clipping, matching the real Q1 cutouts.
    """
    if not cfg.add_streaks:
        return image_e
    H, W = image_e.shape
    mean_n = expected_streak_count((H, W), cfg)
    if mean_n <= 0:
        return image_e
    n_streaks = int(rng.poisson(mean_n))
    if n_streaks == 0:
        return image_e

    out = image_e.astype(np.float64, copy=True)
    for _ in range(n_streaks):
        # Geometry: midpoint anywhere, angle anywhere, length exponential.
        cy = rng.uniform(0.0, H)
        cx = rng.uniform(0.0, W)
        theta = rng.uniform(0.0, np.pi)
        raw_len = rng.exponential(scale=cfg.streak_length_mean_pix)
        L = float(np.clip(raw_len,
                          cfg.streak_length_min_pix,
                          cfg.streak_length_max_pix))
        width = int(rng.integers(cfg.streak_width_pix_min,
                                 cfg.streak_width_pix_max + 1))
        # Amplitude: uniform in [min, max] σ, sign ±1.
        amp_sigma = rng.uniform(cfg.streak_amp_sigma_min, cfg.streak_amp_sigma_max)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        peak_e = sign * amp_sigma * local_sigma_e

        # Walk the spine in one-pixel-per-step increments along the
        # dominant axis. Stepping ``1/max(|dx|,|dy|)`` along the spine
        # yields ~one new integer pixel per step regardless of angle, so
        # consecutive steps do not land in the same integer cell (cos/sin
        # steps along a 45° spine would revisit every other cell).
        dx = np.cos(theta)
        dy = np.sin(theta)
        n_unit = max(abs(dx), abs(dy), 1e-9)
        n_steps = int(np.ceil(L * n_unit))
        step_scale = 1.0 / n_unit
        sigma_cross = max(width / 2.355, 0.6)   # FWHM ≈ width
        half_cross = max(1, int(np.ceil(3.0 * sigma_cross)))
        px, py = -dy, dx
        for k in range(n_steps):
            t = (k - n_steps / 2.0) * step_scale
            yc = cy + t * dy
            xc = cx + t * dx
            # Within one spine step, deposit at most once per integer
            # pixel; otherwise a narrow Gaussian cross-section (sigma_cross
            # < 1) puts all j-offsets into the same int cell, stacking
            # depositions to exceed peak_e.
            seen: set[tuple[int, int]] = set()
            for j in range(-half_cross, half_cross + 1):
                yi = int(round(yc + j * py))
                xi = int(round(xc + j * px))
                if (yi, xi) in seen:
                    continue
                seen.add((yi, xi))
                if 0 <= xi < W and 0 <= yi < H:
                    w = np.exp(-0.5 * (j / sigma_cross) ** 2)
                    out[yi, xi] += peak_e * w
    return out.astype(image_e.dtype, copy=False)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def inject_artifacts(
    image_e: np.ndarray,
    band: BandConfig,
    rng: np.random.Generator,
    cfg: ArtifactConfig | None = None,
    local_sigma_e: float = 0.0,
) -> np.ndarray:
    """Apply the full artifact stack (CR + hot + streaks + dead pixels) to one band frame.

    ``local_sigma_e`` is the per-pixel noise RMS for the current band's
    LR grid (see :func:`inject_streaks`); needed by :func:`inject_streaks`
    to calibrate its sub-σ amplitude and by :func:`inject_dead_pixels` for
    its jitter. It must be positive while ``cfg.add_streaks`` is True
    (``ValueError`` otherwise); set ``add_streaks=False`` to skip streaks.
    """
    cfg = cfg or ArtifactConfig()
    if cfg.add_streaks and local_sigma_e <= 0:
        raise ValueError(
            "inject_artifacts: cfg.add_streaks is True but local_sigma_e <= 0; "
            "provide a positive per-pixel noise RMS or set add_streaks=False."
        )
    out = inject_cosmic_rays(image_e, band, rng, cfg)
    out = inject_hot_pixels(out, rng, cfg)
    out = inject_streaks(out, rng, cfg, local_sigma_e)
    # Dead pixels LAST: an unresponsive pixel reads ~0 regardless of any CR /
    # hot / streak charge that "landed" on it, so it overwrites them.
    out = inject_dead_pixels(out, rng, cfg, local_sigma_e)
    return out
