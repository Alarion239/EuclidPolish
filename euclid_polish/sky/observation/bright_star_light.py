"""What the bright stars of one scene add to it and take from it, in the field and around it.

The kernel stamp holds the light of a star out to a few arcsec. :class:`FarFieldLight` draws the halo and the
spikes beyond it, for the stars and the galaxies. :class:`OffFieldStars` draws the stars outside the field
whose light reaches in, and :class:`BrightStarTrails` blanks the bleed and persistence trails. All three
follow the spikes of the scene's kernel, which :class:`KernelSpikes` measures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from euclid_polish.config import BandConfig, Config
from euclid_polish.image import Image
from euclid_polish.instrument import Instrument
from euclid_polish.photometry import ab_mag_to_electrons, electrons_to_ab_mag
from euclid_polish.psf import PSF
from euclid_polish.psf.core import PSF_TAPER_INNER_FRAC
from euclid_polish.psf.fast_ops import same_convolve
from euclid_polish.psf.model import EnsemblePSF, PSFModel
from euclid_polish.psf.psf_set import PSFSample, PSFSet
from euclid_polish.sky.observation.bright_star_trails import (
    draw_trail_masks,
    load_trail_params,
    trail_axis,
)
from euclid_polish.sky.observation.far_field import (
    FarFieldPainter,
    FarFieldParams,
    FarFieldStars,
    draw_jitter,
    far_field_flux,
    join_radii,
    spike_ridges,
)
from euclid_polish.sky.observation.mer_noise_levels import load_mer_noise_levels
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish.sky.observation.off_field_stars import (
    draw_off_field_stars,
    load_off_field_prior,
    ridge_reach_arcsec,
)
from euclid_polish.sky.observation.star_points import StarPoints
from euclid_polish.sky.observation.steady_psf import with_kernels

#: Spikes of the kernels where no far field says how many.
DEFAULT_SPIKES = 6


@dataclass(frozen=True)
class SceneStars:
    """Stars whose far field is drawn, one entry per star.

    ``row`` and ``column`` are HR pixels and may lie outside the field. ``flux_e`` has shape
    ``(N, C)``. The jitters are factors on the halo and on the spikes, shared by the bands.
    """

    row: np.ndarray
    column: np.ndarray
    flux_e: np.ndarray
    halo_jitter: np.ndarray
    spike_jitter: np.ndarray


def measured_kernels(psf: PSFModel) -> EnsemblePSF:
    """``psf`` itself, or a ValueError if it has no measured kernels."""
    if not isinstance(psf, EnsemblePSF):
        raise ValueError(
            "bright_star_far_field, nisp_psf_taper, off_field_stars and bright_star_trails need "
            f"measured kernels (EnsemblePSF), got {type(psf).__name__}")
    return psf


def join_annuli(config: ObservationSimulatorConfig, psf: EnsemblePSF,
                instrument: Instrument) -> dict[str, tuple[float, float]]:
    """Radii in arcsec between which the kernel of each band hands over to the far field.

    VIS, and NISP with ``nisp_psf_taper``, join at ``bright_star_join_arcsec``. NISP without it keeps its
    stamp and joins just inside the stamp's own edge taper. Bands without a far field and without a taper
    are left out.
    """
    annuli = {}
    for band in instrument.bands:
        nisp = band.name != Config.BAND_VIS.name
        taper_nisp = nisp and config.nisp_psf_taper
        if not (config.bright_star_far_field or taper_nisp):
            continue
        pset = psf.sets[band.name]
        half = 0.5 * min(pset.shape) * pset.pixel_scale
        requested = config.bright_star_join_arcsec
        if nisp and not taper_nisp:
            edge = PSF_TAPER_INNER_FRAC * half
            requested = (edge - (requested[1] - requested[0]), edge)
        annuli[band.name] = join_radii(half, requested, PSF_TAPER_INNER_FRAC)
    return annuli


def tapered_at(psf: EnsemblePSF, annuli: Mapping[str, tuple[float, float]]) -> EnsemblePSF:
    """``psf`` with the kernels of every band in ``annuli`` tapered there."""
    sets = dict(psf.sets)
    for name, (r_in, r_out) in annuli.items():
        sets[name] = sets[name].radially_tapered(r_in, r_out)
    return with_kernels(psf, sets)


def _median_noise_levels() -> dict[str, float]:
    """Median sky noise of every band over the measured positions, in electrons per LR pixel."""
    table = load_mer_noise_levels()
    return {band: float(np.median(table.levels_e[:, i])) for i, band in enumerate(table.bands)}


def _on_lr_grid(hr_position: np.ndarray, instrument: Instrument) -> np.ndarray:
    """LR pixel coordinate of an HR pixel coordinate; pixel centers are whole numbers on both."""
    return (hr_position + 0.5) / float(instrument.rebin) - 0.5


class KernelSpikes:
    """Angles and heights of the diffraction spikes of scene kernels.

    The first kernel that comes for a band, a member of the set and a roll is measured, and its spikes serve
    every later scene with the same three. The elastic warp is not part of this key, although it moves the
    spikes. With a warp, the far field and the trails of a scene therefore depend on the scenes that the
    same simulator rendered before.
    """

    def __init__(self, n_spikes: int = DEFAULT_SPIKES) -> None:
        self._n_spikes = n_spikes
        self._measured: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def of(self, band_name: str, psf: PSF, sample: PSFSample | None) -> tuple[np.ndarray, np.ndarray]:
        """Spikes of the kernel of a band for one ``sample`` (None: the mean of the set).

        ``psf`` is measured only if it is the first one for this member and roll.
        """
        key = (band_name,) + ((None, None) if sample is None else (int(sample.index), sample.angle))
        if key not in self._measured:
            self._measured[key] = spike_ridges(psf.data, psf.pixel_scale, self._n_spikes)
        return self._measured[key]


class FarFieldLight:
    """Halo and spikes of stars and galaxies beyond the kernel stamp.

    Parameters
    ----------
    annuli : mapping of str to (float, float)
        Where the kernel of every band hands over, from :func:`join_annuli`.
    min_peak_sigma : float
        The far field of a star is drawn only where it exceeds this fraction of the median sky noise of a
        pixel. That of the galaxies has no limit.

    Attributes
    ----------
    flux_share : dict of str to float
        Expected share of a star's flux beyond the kernel, per band.
    floor_e : dict of str to float
        Level below which the light of stars in the field is not drawn.
    """

    def __init__(self, params: FarFieldParams, annuli: Mapping[str, tuple[float, float]],
                 min_peak_sigma: float, instrument: Instrument, spikes: KernelSpikes) -> None:
        self._params = params
        self._annuli = annuli
        self._instrument = instrument
        self._spikes = spikes
        self.flux_share = {name: far_field_flux(params.bands[name], params, r_in, r_out)
                           for name, (r_in, r_out) in annuli.items()}
        self.floor_e = {name: min_peak_sigma * level for name, level in _median_noise_levels().items()}

    def draw_stars(self, stars: StarPoints, rng: np.random.Generator) -> SceneStars | None:
        """The stars of a scene with one draw of their far-field amplitudes, None without any."""
        if not stars.row.size:
            return None
        halo_jitter, spike_jitter = draw_jitter(int(stars.row.size), self._params, rng)
        return SceneStars(stars.row, stars.column, stars.flux_e, halo_jitter, spike_jitter)

    def render(self, k: int, groups: Sequence[tuple[SceneStars, float]], psf: PSF,
               psf_sample: PSFSample | None, lr_shape: tuple[int, int]) -> np.ndarray:
        """Light of band ``k`` on the LR grid, for groups of stars with their lowest level in electrons."""
        return self._painter(k, psf, psf_sample).paint(lr_shape, FarFieldStars(
            y=_on_lr_grid(np.concatenate([stars.row for stars, _ in groups]), self._instrument),
            x=_on_lr_grid(np.concatenate([stars.column for stars, _ in groups]), self._instrument),
            flux_e=np.concatenate([np.asarray(stars.flux_e[:, k], np.float64) for stars, _ in groups]),
            halo_jitter=np.concatenate([stars.halo_jitter for stars, _ in groups]),
            spike_jitter=np.concatenate([stars.spike_jitter for stars, _ in groups]),
            floor_e=np.concatenate([np.full(stars.row.size, floor) for stars, floor in groups]),
        ))

    def of_galaxies(self, k: int, scene: np.ndarray, psf: PSF, psf_sample: PSFSample | None) -> np.ndarray:
        """Light of band ``k`` that the galaxies send beyond the kernel, on the LR grid.

        Every pixel of ``scene``, in electrons on the HR grid, spreads its light as a star of mean halo and
        spikes does. A halo is far below the noise for a small galaxy, but the halos of all pixels of a wide
        one add up to the :attr:`flux_share` that the kernel left out.

        Around the field the scene is taken to go on at its median brightness. A wide galaxy that crosses the
        edge then gets light from outside as it does on the sky, and around small galaxies the median is
        about zero.
        """
        light = Image.rebin_array(scene, self._instrument.rebin, trim_remainder=True)
        around = np.median(light)
        rows, columns = (min(side - 1, self._reach_lr) for side in light.shape)
        one = np.ones(1)
        spread = self._painter(k, psf, psf_sample).paint((2 * rows + 1, 2 * columns + 1), FarFieldStars(
            y=rows * one, x=columns * one, flux_e=one, halo_jitter=one, spike_jitter=one, floor_e=0.0 * one))
        share = self.flux_share[self._instrument.bands[k].name]
        return same_convolve(light - around, spread) + np.float32(around * share)

    @property
    def _reach_lr(self) -> int:
        """Largest radius of the far field in LR pixels."""
        return int(np.ceil(self._params.r_max_arcsec / self._instrument.lr_scale_arcsec))

    def _painter(self, k: int, psf: PSF, psf_sample: PSFSample | None) -> FarFieldPainter:
        band: BandConfig = self._instrument.bands[k]
        return FarFieldPainter(
            self._params.bands[band.name], self._params, pixel_scale_arcsec=self._instrument.lr_scale_arcsec,
            spikes=self._spikes.of(band.name, psf, psf_sample), join=self._annuli[band.name])


class OffFieldStars:
    """Stars outside the field, at the counts of the DR1 Wide survey.

    Parameters
    ----------
    min_peak_sigma : float
        Their light is drawn down to this fraction of the median sky noise of a pixel. It also sets how far
        out they are drawn.

    Attributes
    ----------
    reach_arcsec : ndarray
        How far beyond the field edge the brightest star of every magnitude bin reaches in.
    floor_e : dict of str to float
        Level below which their light is not drawn.
    """

    def __init__(self, params: FarFieldParams, min_peak_sigma: float, instrument: Instrument) -> None:
        self._params = params
        self._instrument = instrument
        self._prior = prior = load_off_field_prior()
        sigma = _median_noise_levels()
        self.floor_e = {name: min_peak_sigma * sigma[name] for name in instrument.band_names}
        # The 95th percentile of the colors: a red star reaches farther in NISP.
        ratio = {name: float(np.percentile(prior.colour_ratios[:, j], 95))
                 for j, name in enumerate(prior.colour_bands)}
        ratio[Config.BAND_VIS.name] = 1.0
        vis_e = [float(ab_mag_to_electrons(float(mag), Config.BAND_VIS)) for mag in prior.mag_lo]
        self.reach_arcsec = np.asarray([
            max(ridge_reach_arcsec(params.bands[name], params, flux * ratio[name], self.floor_e[name])
                for name in instrument.band_names)
            for flux in vis_e])

    def draw(self, field_shape: tuple[int, int], rng: np.random.Generator) -> SceneStars | None:
        """One scene's stars outside a field of ``field_shape`` HR pixels, None without any."""
        prior, instrument = self._prior, self._instrument
        ys, xs, mags, colour = draw_off_field_stars(
            rng, prior, self.reach_arcsec, field_shape, instrument.hr_scale_arcsec)
        if ys.size == 0:
            return None
        flux = np.empty((ys.size, len(instrument.bands)))
        vis_e = np.asarray(ab_mag_to_electrons(mags, Config.BAND_VIS), np.float64)
        flux[:, instrument.index(Config.BAND_VIS.name)] = vis_e
        for j, name in enumerate(prior.colour_bands):
            flux[:, instrument.index(name)] = vis_e * prior.colour_ratios[colour, j]
        halo_jitter, spike_jitter = draw_jitter(int(ys.size), self._params, rng)
        return SceneStars(np.round(ys).astype(np.int64), np.round(xs).astype(np.int64), flux,
                          halo_jitter, spike_jitter)


class BrightStarTrails:
    """Blanks the bleed trails (VIS) and persistence trails (NISP) of bright stars.

    Parameters
    ----------
    vis_kernels : PSFSet
        The trails follow the spikes of these kernels.
    """

    def __init__(self, vis_kernels: PSFSet, instrument: Instrument, spikes: KernelSpikes) -> None:
        self._params = load_trail_params()
        self._vis_kernels = vis_kernels
        self._instrument = instrument
        self._spikes = spikes

    def blank(self, lr_stack: np.ndarray, rng: np.random.Generator, *, stars: StarPoints | None,
              off_field: SceneStars | None, psf_sample: PSFSample | None) -> None:
        """Zero the trails of the scene's stars in ``lr_stack`` in place."""
        k_vis = self._instrument.index(Config.BAND_VIS.name)
        ys, xs, flux = [], [], []
        if stars is not None:
            ys.append(stars.row)
            xs.append(stars.column)
            flux.append(stars.flux_e[:, k_vis])
        if off_field is not None:
            ys.append(off_field.row)
            xs.append(off_field.column)
            flux.append(off_field.flux_e[:, k_vis])
        if not ys:
            return
        row, column = np.concatenate(ys), np.concatenate(xs)
        vis_e = np.asarray(np.concatenate(flux), np.float64)
        keep = vis_e > 0.0
        mags = np.asarray(electrons_to_ab_mag(vis_e[keep], Config.BAND_VIS), np.float64).reshape(-1)
        if not np.any(mags < max(self._params.vis_mag_max, self._params.nisp_mag_max)):
            return
        angles, rel = self._spikes_of_scene(psf_sample)
        mask = draw_trail_masks(
            rng, self._params, (lr_stack.shape[0], lr_stack.shape[1]),
            _on_lr_grid(row[keep], self._instrument), _on_lr_grid(column[keep], self._instrument), mags,
            trail_axis(angles, rel, self._params.axis_offset_deg),
            band_names=self._instrument.band_names,
            pixel_scale_arcsec=self._instrument.lr_scale_arcsec,
        )
        lr_stack[mask] = 0.0

    def _spikes_of_scene(self, sample: PSFSample | None) -> tuple[np.ndarray, np.ndarray]:
        """The spikes of the scene's VIS kernel.

        They are those of the kernel before its warp only if no far field was drawn for this member and roll.
        The far field runs first and gives :class:`KernelSpikes` the warped kernel.
        """
        kernels = self._vis_kernels
        if sample is None:
            psf = kernels.mean()
        else:
            psf = kernels.psfs[min(int(sample.index), kernels.n - 1)]
            if sample.angle is not None:
                psf = psf.rotated(float(sample.angle), order=3)
        return self._spikes.of(Config.BAND_VIS.name, psf, sample)
