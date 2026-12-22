"""Noise of the observation model.

:func:`apply_archive_noise` gives one band the noise of a delivered MER mosaic: Euclid's own noise level,
with the pixel correlation of a dithered, resampled, median-combined stack. :class:`MosaicNoise` is the
same behind the :class:`~euclid_polish.sky.observation.parts.NoiseModel` interface, with the levels of a
whole scene.

:func:`apply_band_noise` is the plain detector noise of independent pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from euclid_polish.config import BandConfig
from euclid_polish.instrument import SOURCE_NOISE_SLOPES, Instrument
from euclid_polish.sky.observation.artifacts import (
    ArtifactConfig,
    inject_artifacts,
)
from euclid_polish.sky.observation.defect_rates import check_defect_rates, measured_rates
from euclid_polish.sky.observation.field_variations import DepthVariation
from euclid_polish.sky.observation.mer_noise_levels import load_mer_noise_levels
from euclid_polish.sky.observation.parts import NoiseModel

#: Name of the mosaic noise model, :func:`apply_archive_noise`. It is stamped into records and training
#: runs, and records of another model are refused: change it whenever that function changes its output.
NOISE_MODEL = "euclid-q1-mer-noise-levels-dithered-bilinear-median-v6"

# ---------------------------------------------------------------------------
# Detector noise of independent pixels
# ---------------------------------------------------------------------------

def _background_e(band: BandConfig) -> float:
    """Sky and dark electrons per LR pixel over the whole stack."""
    sky_e_per_s = band.sky_e_per_s_per_arcsec2 * band.pixel_scale_lr_arcsec ** 2
    return (sky_e_per_s + band.dark_e_per_s_per_pix) * band.t_total_s


def background_sigma_e(band: BandConfig) -> float:
    """Blank-sky scatter of :func:`apply_band_noise`, in electrons per LR pixel.

    Sky and dark current are Poisson over the whole stack, and every exposure adds its read noise. The
    value depends on no scene, so calibrations use it as a reference level.
    """
    return math.sqrt(_background_e(band) + band.n_exposures * band.read_noise_e ** 2)


def apply_band_noise(
    signal_e: np.ndarray, band: BandConfig, rng: np.random.Generator
) -> np.ndarray:
    """Give one band photon, dark and read noise, independent from pixel to pixel.

    Parameters
    ----------
    signal_e : ndarray, shape (H, W), electrons per LR pixel
        Noiseless image above the sky.
    band : Band
        Gives sky, dark current, read noise and exposure times. Detector values count per LR pixel.
    rng : numpy.random.Generator
        Random source.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per LR pixel
        The sky and dark level is subtracted again.
    """
    background_e = _background_e(band)
    expected = np.clip(signal_e.astype(np.float64) + background_e, 0.0, None)
    photons = rng.poisson(expected) - background_e
    read_sigma = band.read_noise_e * math.sqrt(band.n_exposures)
    return (photons + rng.normal(0.0, read_sigma, size=signal_e.shape)).astype(np.float32)


# ---------------------------------------------------------------------------
# Delivered-MER noise
# ---------------------------------------------------------------------------
#
# Level: Euclid's MER RMS maps (a per-scene level drawn from the measured Q1
# table, else the median ``Band.mer_rms_e``) combined with the photon noise
# of the sources, or with the larger noise that the mosaics show (``source_noise``).
# The maps quote per-pixel noise as if pixels were
# independent, which is the noise that adds up over an aperture.
#
# Texture: the MER pipeline (CT_SWarp, RESAMPT=BILINEAR, COMBINET=MEDIAN in
# every Q1 mosaic header) interpolates every exposure onto the 0.10" grid
# with bilinear weights at some sub-pixel offset, so neighboring pixels
# share noise, and takes the per-pixel median of the exposures. The median
# picks a different pair of exposures in neighboring pixels, so it keeps
# less of the correlation than a mean. :func:`dithered_unit_noise` rebuilds
# that without fitting any correlation parameter. The comparison with empty
# Q1 sky is in docs/decisions/forward_model.md.


def _detector_factor(band: BandConfig) -> int:
    """Detector pixels over mosaic pixels, which must be a whole number."""
    ratio = band.native_detector_scale_arcsec / band.pixel_scale_lr_arcsec
    factor = round(ratio)
    if factor < 1 or not math.isclose(ratio, factor, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            "native/archive pixel-scale ratio must be a positive integer; "
            f"got {band.native_detector_scale_arcsec:g}/"
            f"{band.pixel_scale_lr_arcsec:g}={ratio:g} for {band.name}"
        )
    return factor


def _bilinear_axis(
    n_out: int, factor: int, offset: float, pad: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower detector index and weight of the upper neighbor for one output axis."""
    position = (
        (np.arange(n_out, dtype=np.float64) + 0.5) / factor - 0.5
        + offset + pad
    )
    lower = np.floor(position).astype(np.int64)
    return lower, position - lower


def _shifted_bilinear(
    detector: np.ndarray,
    factor: int,
    offset_y: float,
    offset_x: float,
    shape: tuple[int, int],
    pad: int,
) -> np.ndarray:
    """Resample a detector image onto the mosaic grid with a sub-pixel offset.

    Mosaic pixel ``j`` takes the detector at ``(j + 0.5) / factor - 0.5 + offset``. The weights of an output
    pixel sum to one, so every detector pixel spreads a total weight of ``factor**2``. ``pad`` detector
    pixels of margin keep all samples inside the array.
    """
    y0, wy = _bilinear_axis(shape[0], factor, offset_y, pad)
    x0, wx = _bilinear_axis(shape[1], factor, offset_x, pad)
    rows = (
        detector[y0] * (1.0 - wy)[:, None]
        + detector[y0 + 1] * wy[:, None]
    )
    return rows[:, x0] * (1.0 - wx) + rows[:, x0 + 1] * wx


def resampled_exposures(
    shape: tuple[int, int],
    factor: int,
    n_exposures: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unit white detector noise of every exposure, resampled onto the mosaic grid.

    The result has shape ``(n_exposures, H, W)``. The offsets are stratified along each axis, so that the
    exposures spread over the detector pixel. Offsets that all have one phase would leave a fixed variance
    pattern of period ``factor``.
    """
    height, width = shape
    pad = 2
    detector_shape = (
        math.ceil(height / factor) + 2 * pad,
        math.ceil(width / factor) + 2 * pad,
    )
    offsets_y = (rng.permutation(n_exposures) + rng.random(n_exposures)) / n_exposures
    offsets_x = (rng.permutation(n_exposures) + rng.random(n_exposures)) / n_exposures
    layers = np.empty((n_exposures, height, width), dtype=np.float64)
    for k, (offset_y, offset_x) in enumerate(zip(offsets_y, offsets_x, strict=True)):
        white = rng.standard_normal(detector_shape)
        layers[k] = _shifted_bilinear(
            white, factor, float(offset_y), float(offset_x), (height, width), pad,
        )
    return layers


@lru_cache(maxsize=64)
def median_stack_scale(factor: int, n_exposures: int) -> float:
    """Large-area noise of a median stack over that of the mean of the same exposures.

    Up to two exposures the median is the mean. Beyond, the median is noisier. The value is measured once,
    with a fixed seed, from sums over boxes in pairs of stacks, so the losses at the box edges cancel.
    """
    if n_exposures <= 2:
        return 1.0
    rng = np.random.default_rng(20261028)
    side, box = 384, 32

    def box_var(stack: np.ndarray) -> float:
        return float(np.var(stack.reshape(side // box, box, side // box, box).sum(axis=(1, 3))))

    median_var = mean_var = 0.0
    for _ in range(32):
        layers = resampled_exposures((side, side), factor, n_exposures, rng)
        median_var += box_var(np.median(layers, axis=0))
        mean_var += box_var(layers.mean(axis=0))
    return math.sqrt(median_var / mean_var)


# Figure scripts outside the repository import this name.
_median_stack_scale = median_stack_scale


def dithered_unit_noise(
    shape: tuple[int, int],
    band: BandConfig,
    rng: np.random.Generator,
    n_exposures: int | None = None,
) -> np.ndarray:
    """Noise with the texture of a merged mosaic and unit variance on large scales.

    White noise is drawn for every exposure on the detector grid (0.10 arcsec for VIS, 0.30 for NISP),
    resampled bilinearly at its own sub-pixel offset and combined with the median, as the Euclid pipeline
    does. It is scaled so that the variance of a sum over a large area equals its number of pixels.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the LR grid.
    band : Band
        Gives the detector pixel and the usual number of exposures.
    rng : numpy.random.Generator
        Random source.
    n_exposures : int, optional
        Exposures in the stack. Default ``band.n_exposures``.

    Returns
    -------
    ndarray, shape (H, W)
        Single pixels scatter less than one, about 0.71 in VIS and 0.23 in NISP, because neighbors share the
        noise of a detector pixel. Empty Q1 sky has 0.67 and 0.23 of the level of its noise map.

    Raises
    ------
    ValueError
        If the shape or the number of exposures is not positive, or the detector pixel is no whole number of
        LR pixels.
    """
    height, width = int(shape[0]), int(shape[1])
    if height < 1 or width < 1:
        raise ValueError(f"shape must be positive, got {shape}")
    n_exposures = int(band.n_exposures if n_exposures is None else n_exposures)
    if n_exposures < 1:
        raise ValueError(f"{band.name} needs at least one exposure")
    factor = _detector_factor(band)
    layers = resampled_exposures((height, width), factor, n_exposures, rng)
    scale = math.sqrt(n_exposures) / (factor * median_stack_scale(factor, n_exposures))
    return np.median(layers, axis=0) * scale


@dataclass(frozen=True)
class NoiseTextureJitter:
    """Ranges of the random noise texture of :func:`jittered_unit_noise`.

    Live training with ``noise_texture_jitter`` draws the number of stacked exposures per scene and band
    from this range, so that a member cannot fit one texture. The default range is centered on real Q1
    sky: NISP lag-1 correlation 0.74-0.86 against 0.80 on the sky, VIS 0.17-0.29 against 0.205.

    Parameters
    ----------
    exposures : tuple of int, optional
        Smallest and largest number of exposures in the stack.
    white_max : float, optional
        Largest variance of the added white noise, as a fraction of the pixel variance of the stack.
    """

    exposures: tuple[int, int] = (2, 6)
    white_max: float = 0.0

    def __post_init__(self) -> None:
        lo, hi = (int(v) for v in self.exposures)
        if not 1 <= lo <= hi:
            raise ValueError(f"exposures must be 1 <= lo <= hi, got {self.exposures}")
        if not 0.0 <= float(self.white_max) <= 1.0:
            raise ValueError(f"white_max must be in [0, 1], got {self.white_max}")


def jittered_unit_noise(
    shape: tuple[int, int],
    band: BandConfig,
    rng: np.random.Generator,
    jitter: NoiseTextureJitter,
) -> np.ndarray:
    """Noise like :func:`dithered_unit_noise`, with a texture that changes from draw to draw.

    The number of exposures is random, which changes the variance pattern of the dithers. A random amount of
    white noise is added, which lowers the correlation between pixels.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the LR grid.
    band : Band
        Gives the detector pixel.
    rng : numpy.random.Generator
        Random source.
    jitter : NoiseTextureJitter
        The ranges.

    Returns
    -------
    ndarray, shape (H, W)
        The variance on large scales stays one.
    """
    lo, hi = (int(v) for v in jitter.exposures)
    n_exposures = int(rng.integers(lo, hi + 1))
    white = float(rng.uniform(0.0, float(jitter.white_max)))
    unit = dithered_unit_noise(shape, band, rng, n_exposures=n_exposures)
    if white <= 0.0:
        return unit
    extra = white * float(np.var(unit))          # per-pixel variance of the white part
    unit = unit + rng.standard_normal(unit.shape) * math.sqrt(extra)
    return unit / math.sqrt(1.0 + extra)


#: Exposure counts a scene's stack may have (:func:`coverage_exposures`).
COVERAGE_EXPOSURES_RANGE = (2, 12)


def coverage_exposures(band: BandConfig, sky_rms_e: float | None) -> int:
    """Number of exposures behind the noise level of a scene.

    The variance of a stack falls as one over the number of exposures. A scene at the median level of the
    band has ``band.n_exposures``, a deeper one more and a shallower one fewer. Over the measured Q1 levels
    this gives mostly 3 to 6, as in the inventory of single exposures.

    Parameters
    ----------
    band : Band
        Gives the median level ``mer_rms_e`` and the usual number of exposures.
    sky_rms_e : float or None
        Noise level of the scene in electrons per LR pixel. None means the median.

    Returns
    -------
    int
        Clipped to :data:`COVERAGE_EXPOSURES_RANGE`.
    """
    if sky_rms_e is None:
        return int(band.n_exposures)
    lo, hi = COVERAGE_EXPOSURES_RANGE
    n = band.n_exposures * (band.mer_rms_e / float(sky_rms_e)) ** 2
    return int(np.clip(np.rint(n), lo, hi))


@lru_cache(maxsize=8)
def pixel_scatter_factor(band: BandConfig) -> float:
    """Single-pixel scatter of :func:`dithered_unit_noise` for a band, about 0.71 in VIS and 0.23 in NISP.

    Times ``band.mer_rms_e`` it is the scatter of sky pixels in electrons.
    """
    return float(np.std(dithered_unit_noise((256, 256), band, np.random.default_rng(0))))


#: How the light of sources adds noise, see :func:`source_variance_slope`.
SOURCE_NOISE = ("photon", *SOURCE_NOISE_SLOPES)


def check_source_noise(source_noise: str) -> None:
    """Raise ValueError unless ``source_noise`` is one of :data:`SOURCE_NOISE`."""
    if source_noise not in SOURCE_NOISE:
        raise ValueError(f"source_noise must be one of {', '.join(SOURCE_NOISE)}; got {source_noise!r}")


def source_variance_slope(band: BandConfig, sky_rms_e: float, source_noise: str = "photon") -> float:
    """Variance of a pixel per electron of source light in it.

    MER delivers a median of resampled exposures, which is noisier than their sum, and light and sky lose
    alike. The slope therefore follows the depth of the scene as the variance of the sky does.

    Parameters
    ----------
    band : Band
        Gives the median sky level ``mer_rms_e``.
    sky_rms_e : float
        Sky noise of the scene in electrons per LR pixel.
    source_noise : {"photon", "mer_rms", "smooth_light"}
        ``"photon"`` gives 1. The others give the measured slope of the band in
        :data:`~euclid_polish.instrument.SOURCE_NOISE_SLOPES` times ``(sky_rms_e / mer_rms_e)**2``.

    Returns
    -------
    float
        Electrons squared per electron.

    Raises
    ------
    ValueError
        If ``source_noise`` is unknown, or the band has no measured slope or no ``mer_rms_e``.
    """
    check_source_noise(source_noise)
    if source_noise == "photon":
        return 1.0
    slopes = SOURCE_NOISE_SLOPES[source_noise]
    if band.name not in slopes or not band.mer_rms_e > 0.0:
        raise ValueError(
            f"source_noise={source_noise!r} needs a measured slope and mer_rms_e; there are slopes for "
            f"{', '.join(slopes)}, not for {band.name} with mer_rms_e={band.mer_rms_e!r}")
    return slopes[band.name] * (float(sky_rms_e) / band.mer_rms_e) ** 2


def inject_mosaic_artifacts(
    observed_e: np.ndarray,
    band: BandConfig,
    rng: np.random.Generator,
    artifact_config: ArtifactConfig | None = None,
    *,
    pixel_sigma_e: float,
    defect_rates: str = "nominal",
    sky_rms_e: float | None = None,
) -> np.ndarray:
    """Give one noisy band the detector artifacts that survive the mosaic.

    A surviving hit is the charge of one detector pixel spread over the mosaic pixels that cover it. It is
    kept as a single mosaic pixel with the charge each of them gets.

    Parameters
    ----------
    observed_e : ndarray, shape (H, W), electrons per LR pixel
        The band with its noise.
    band : Band
        Gives the detector pixel and the exposure time.
    rng : numpy.random.Generator
        Random source.
    artifact_config : ArtifactConfig, optional
        Rates and charges per detector pixel. None means the calibrated ones.
    pixel_sigma_e : float
        Sky scatter of single pixels in electrons, which sets the height of the streaks. At 0 there are
        none.
    defect_rates : {"nominal", "measured"}, optional
        ``"measured"`` replaces the rates of cosmic rays, hot and dead pixels by those of real mosaics with
        as many exposures, see :mod:`~euclid_polish.sky.observation.defect_rates`.
    sky_rms_e : float, optional
        Sky noise of the scene, which tells the number of exposures (:func:`coverage_exposures`).

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per LR pixel
    """
    check_defect_rates(defect_rates)
    cfg = artifact_config or ArtifactConfig()
    if defect_rates == "measured":
        cfg = measured_rates(cfg, band.name, coverage_exposures(band, sky_rms_e))
    area_ratio = float(_detector_factor(band) ** 2)
    per_mosaic_pixel = replace(
        cfg,
        cr_charge_median_e=cfg.cr_charge_median_e / area_ratio,
        hot_pixel_charge_mean_e=cfg.hot_pixel_charge_mean_e / area_ratio,
        add_streaks=cfg.add_streaks and pixel_sigma_e > 0.0,
    )
    return np.asarray(
        inject_artifacts(observed_e, band, rng, per_mosaic_pixel, local_sigma_e=pixel_sigma_e), np.float32)


def apply_archive_noise(
    signal_e: np.ndarray,
    band: BandConfig,
    rng: np.random.Generator,
    *,
    add_artifacts: bool = False,
    artifact_config: ArtifactConfig | None = None,
    noise_scale_map: np.ndarray | None = None,
    sky_rms_e: float | None = None,
    noise_texture: NoiseTextureJitter | None = None,
    source_noise: str = "photon",
    defect_rates: str = "nominal",
) -> np.ndarray:
    """Give one band the noise of a delivered mosaic.

    The level of a pixel is ``sqrt(sky_rms_e**2 + slope * signal)``, times ``noise_scale_map``. It multiplies
    a field of :func:`dithered_unit_noise`, so that sums over an aperture scatter by the level and single
    pixels by less. The signal itself is not resampled, because the measured PSFs already contain the detector
    pixel and the interpolation of the mosaic.

    Parameters
    ----------
    signal_e : ndarray, shape (H, W), electrons per LR pixel
        Noiseless image above the sky.
    band : Band
        Gives the detector pixel, the number of exposures and the median noise level.
    rng : numpy.random.Generator
        Random source.
    add_artifacts : bool, optional
        Add the detector artifacts of :func:`inject_mosaic_artifacts` at the end.
    artifact_config : ArtifactConfig, optional
        Their rates. None means the calibrated ones.
    noise_scale_map : ndarray, shape (H, W), optional
        Factor on the level of every pixel, for the depth of the field and pointing seams.
    sky_rms_e : float, optional
        Sky noise of the scene, in electrons per LR pixel. It also sets the number of exposures, see
        :func:`coverage_exposures`. Default ``band.mer_rms_e``.
    noise_texture : NoiseTextureJitter, optional
        Draw the texture with :func:`jittered_unit_noise` instead.
    source_noise : {"photon", "mer_rms", "smooth_light"}, optional
        Picks the slope, see :func:`source_variance_slope`. The default is photon noise, a slope of 1.
    defect_rates : {"nominal", "measured"}, optional
        How often the artifacts occur, as for :func:`inject_mosaic_artifacts`.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per LR pixel

    Raises
    ------
    ValueError
        If the signal is not 2-D, the band has no noise level or no slope, or the map has another shape or
        values that are not positive.
    """
    signal = np.asarray(signal_e, dtype=np.float32)
    if signal.ndim != 2:
        raise ValueError(f"signal_e must be 2-D, got shape {signal.shape}")
    sky_rms = float(band.mer_rms_e if sky_rms_e is None else sky_rms_e)
    if not math.isfinite(sky_rms) or sky_rms <= 0.0:
        raise ValueError(
            f"{band.name} needs a positive sky noise level "
            f"(sky_rms_e or mer_rms_e), got {sky_rms!r}"
        )
    slope = source_variance_slope(band, sky_rms, source_noise)
    noise_scale = None
    if noise_scale_map is not None:
        noise_scale = np.asarray(noise_scale_map, dtype=np.float32)
        if noise_scale.shape != signal.shape:
            raise ValueError(
                f"noise_scale_map shape {noise_scale.shape} must match "
                f"signal shape {signal.shape}"
            )
        if not np.all(np.isfinite(noise_scale)) or np.any(noise_scale <= 0.0):
            raise ValueError("noise_scale_map must contain finite positive values")

    unit = (jittered_unit_noise(signal.shape, band, rng, noise_texture)
            if noise_texture is not None
            else dithered_unit_noise(signal.shape, band, rng,
                                     n_exposures=coverage_exposures(band, sky_rms_e)))
    level = np.sqrt(sky_rms * sky_rms + slope * np.clip(signal.astype(np.float64), 0.0, None))
    if noise_scale is not None:
        level = level * noise_scale
    observed = (signal + level * unit).astype(np.float32)

    if add_artifacts:
        depth = 1.0 if noise_scale is None else float(np.median(noise_scale))
        observed = inject_mosaic_artifacts(
            observed, band, rng, artifact_config, pixel_sigma_e=sky_rms * depth * float(np.std(unit)),
            defect_rates=defect_rates, sky_rms_e=sky_rms_e)
    return np.asarray(observed, dtype=np.float32)


# ---------------------------------------------------------------------------
# The same noise as a part of a forward model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MosaicNoiseState:
    """Noise levels of one scene, by band name. A band that is missing has the default.

    Parameters
    ----------
    scale_maps : dict of str to ndarray, shape (H, W)
        Factor on the noise level of every LR pixel: depth of the field and pointing seams. Default 1.
    sky_rms_e : dict of str to float, electrons per LR pixel
        Level of the MER noise map. Default ``Band.mer_rms_e``.
    """

    scale_maps: dict[str, np.ndarray] = field(default_factory=dict)
    sky_rms_e: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class MosaicNoise(NoiseModel):
    """Noise of Euclid's delivered mosaics, as measured on Q1.

    See :func:`apply_archive_noise` for what it does to a band. Bands need ``Band.mer_rms_e`` and a
    detector pixel that is a whole number of LR pixels.

    Parameters
    ----------
    measured_levels : bool, optional
        Draw the sky noise of a scene from the levels measured at Q1 sky positions, one position for all
        bands. Only for the four Euclid bands. False uses ``Band.mer_rms_e``.
    variation : DepthVariation or None, optional
        Small change of depth from scene to scene and pointing seams. None leaves the level uniform.
    texture : NoiseTextureJitter or None, optional
        Randomize the number of exposures and the white share. None takes the number of exposures from
        the noise level.
    source_noise : {"photon", "mer_rms", "smooth_light"}, optional
        Noise of the source light, see :func:`source_variance_slope`.
    """

    measured_levels: bool = True
    variation: DepthVariation | None = field(default_factory=DepthVariation)
    texture: NoiseTextureJitter | None = None
    source_noise: str = "photon"

    def __post_init__(self) -> None:
        check_source_noise(self.source_noise)

    def draw(
        self, shape: tuple[int, int], instrument: Instrument, rng: np.random.Generator
    ) -> MosaicNoiseState:
        """Draw the depth, the seams and the sky levels of one scene."""
        scale_maps = {} if self.variation is None else self.variation.draw(shape, instrument.band_names, rng)
        if not self.measured_levels:
            return MosaicNoiseState(scale_maps)
        table = load_mer_noise_levels()
        unknown = [name for name in instrument.band_names if name not in table.bands]
        if unknown:
            raise ValueError(
                f"there are no measured noise levels for {unknown}, only for {list(table.bands)}; "
                "use MosaicNoise(measured_levels=False) with Band.mer_rms_e, or another noise model")
        return MosaicNoiseState(scale_maps, table.draw(rng))

    def apply(
        self, signal_e: np.ndarray, band: BandConfig, state: MosaicNoiseState, rng: np.random.Generator
    ) -> np.ndarray:
        """Return one band with mosaic noise."""
        return apply_archive_noise(
            signal_e, band, rng, noise_scale_map=state.scale_maps.get(band.name),
            sky_rms_e=state.sky_rms_e.get(band.name), noise_texture=self.texture,
            source_noise=self.source_noise)
