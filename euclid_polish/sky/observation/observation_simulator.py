"""The observation model of Euclid: a clean four-band scene in, the merged mosaics out.

Every band reaches the network on one 0.10 arcsec grid. The light is modeled there too, because the
empirical PSFs of the mosaics already contain the detector sampling and the mosaic interpolation. The noise
starts on the detector grid of the band (0.10 arcsec for VIS, 0.30 for NISP) and is resampled like the
exposures of a mosaic.

:meth:`ObservationSimulator.process` goes through these stages; docs/forward_model.md has the details and
the order of the random draws:

1. convolve the scene with one draw of the PSF, stamp the stars, sum 2x2 pixels or read their center;
2. add the light of stars and galaxies beyond the PSF stamp, if asked for;
3. add noise, then detector artifacts and the wing of a distant star;
4. blank what no exposure measured: bright star cores and the rest, all bands together.

The clean target keeps all four bands, and its band ``k`` is band ``k`` of the observation.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.config import BandConfig, Config
from euclid_polish.image import Image, Role
from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.records import Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf import PSF
from euclid_polish.psf.model import PSFModel, on_hr_grid
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation.blank_pixels import BAND_NAMES as BLANK_MASK_BAND_NAMES
from euclid_polish.sky.observation.blank_pixels import BlankPixelModel
from euclid_polish.sky.observation.bright_star_light import (
    DEFAULT_SPIKES,
    BrightStarTrails,
    FarFieldLight,
    KernelSpikes,
    OffFieldStars,
    SceneStars,
    join_annuli,
    measured_kernels,
    tapered_at,
)
from euclid_polish.sky.observation.far_field import load_far_field_params
from euclid_polish.sky.observation.field_variations import (
    DistantStarWing,
    add_distant_star_wings,
    draw_distant_star_wings,
)
from euclid_polish.sky.observation.mer_noise_levels import load_mer_noise_levels
from euclid_polish.sky.observation.noise import (
    MosaicNoiseState,
    apply_archive_noise,
    inject_mosaic_artifacts,
)
from euclid_polish.sky.observation.observation_config import (
    NEAREST_PIXEL,
    ObservationSimulatorConfig,
    mosaic_noise,
)
from euclid_polish.sky.observation.optics import (
    PixelReading,
    convolve_stars,
    stamp_kernels,
    summed_bands,
)
from euclid_polish.sky.observation.parts import (
    Artifact,
    NoiseModel,
    apply_artifacts,
    apply_noise,
    check_artifacts,
    check_noise,
    pixel_scatter,
)
from euclid_polish.sky.observation.psf_input import resolve_psf
from euclid_polish.sky.observation.saturation import (
    StarSaturationModel,
    apply_saturation_masking,
)
from euclid_polish.sky.observation.star_points import StarPoints

log = logging.getLogger(__name__)

#: A scene is made on the HR grid, so its pixel scale differs by rounding only.
_SCENE_SCALE_TOLERANCE_ARCSEC = 1e-4


@dataclass(frozen=True)
class _CustomNoise:
    """A noise model of the caller with its own random stream for one scene."""

    model: NoiseModel
    rng: np.random.Generator

    def draw(self, lr_shape: tuple[int, int], instrument: Instrument) -> Any:
        """What all bands of the scene share."""
        return self.model.draw(lr_shape, instrument, self.rng)

    def apply(self, signal_e: np.ndarray, band: BandConfig, state: Any) -> np.ndarray:
        """One band with its noise."""
        return apply_noise(self.model, signal_e, band, state, self.rng)


@dataclass(frozen=True)
class _SceneDraws:
    """What all bands of one scene share."""

    wings: tuple[DistantStarWing, ...]
    noise_state: MosaicNoiseState                    # empty without the built-in noise
    custom_noise_state: Any                          # whatever the noise model of the caller drew
    psf_sample: Any                                  # whatever the PSF model drew, None for its mean kernel
    field_stars: SceneStars | None
    off_field_stars: SceneStars | None


def _depth_quantile(level_e: float | None, rng: np.random.Generator) -> float:
    """Place of a scene among the measured sky positions, from the shallowest (0) to the deepest (1).

    ``level_e`` is its sky noise level in H_E. None draws the place at random.
    """
    if level_e is None:
        return float(rng.random())
    table = load_mer_noise_levels()
    measured = table.levels_e[:, table.bands.index("H_E")]
    return float((np.sum(measured > level_e) + rng.random()) / (len(measured) + 1))


def _log_summed_bands(psf: PSFModel) -> None:
    """Say which bands keep the sum although the settings ask for the centers."""
    summed = summed_bands(psf)
    if summed:
        log.info("lr_pixels='center' leaves %s at 'sum': these kernels do not contain the LR pixel",
                 ", ".join(summed))


class ObservationSimulator:
    """Turn clean four-band scenes into what Euclid's mosaics show.

    The PSF comes in one of three forms: ``psf``, or the mappings ``psf_sets_by_band`` and
    ``psfs_by_band``, which may be mixed.

    Parameters
    ----------
    psfs_by_band : dict of str to PSF, optional
        One fixed kernel per band.
    config : ObservationSimulatorConfig, optional
        What to simulate. The defaults of the class are not the training recipe; see
        :data:`euclid_polish.forward.RECIPES`.
    psf_sets_by_band : dict of str to PSFSet, optional
        Several kernels per band. Every scene draws one, the same member in all bands. A band that is in
        both mappings takes its set.
    psf : PSFModel or anything :func:`~euclid_polish.psf.as_psf_model` takes, optional
        A :class:`~euclid_polish.psf.PSFModel` brings its own roll and warp, and the ``psf_*`` fields of
        :attr:`config` then say what it does. Any other form follows the fields of ``config``.
    gaussian_fallback : bool, optional
        Use a Gaussian of the nominal width, with a logged warning, for a band without a PSF. Without
        this a missing band is an error.
    noise_model : NoiseModel, optional
        Replaces the noise of the mosaics, whatever ``config.add_noise`` says. It draws from its own
        child of the random stream.
    extra_artifacts : sequence of Artifact, optional
        Applied last, in list order, from another child of the random stream.

    Attributes
    ----------
    config : ObservationSimulatorConfig
        The settings in use.
    instrument : Instrument
        The Euclid bands, with the HR grid of ``config.hr_pixel_scale``.

    Raises
    ------
    ValueError
        If a band has no PSF or an unknown name, or 0.10 arcsec is no whole multiple of the HR scale.
    """

    def __init__(
        self,
        psfs_by_band: Mapping[str, PSF] | None = None,
        config: ObservationSimulatorConfig | None = None,
        *,
        psf_sets_by_band: Mapping[str, PSFSet] | None = None,
        psf: Any = None,
        gaussian_fallback: bool = False,
        noise_model: NoiseModel | None = None,
        extra_artifacts: Sequence[Artifact] = (),
    ) -> None:
        settings = config or ObservationSimulatorConfig()
        self.instrument = EUCLID.replace(hr_scale_arcsec=settings.hr_pixel_scale)
        self._psf, self.config = resolve_psf(
            settings, self.instrument, psf=psf, psfs_by_band=psfs_by_band, psf_sets_by_band=psf_sets_by_band,
            gaussian_fallback=gaussian_fallback)
        if self.config.lr_pixels == "center":
            _log_summed_bands(self._psf)
        self._noise_model = None if noise_model is None else check_noise(noise_model)
        self._mosaic = mosaic_noise(self.config)
        self._extra_artifacts = check_artifacts(extra_artifacts)
        self._far_field: FarFieldLight | None = None
        self._off_field: OffFieldStars | None = None
        self._trails: BrightStarTrails | None = None
        self._set_up_bright_stars()
        self._sat_model = StarSaturationModel() if self.config.add_saturation else None
        self._blank_model = (BlankPixelModel(self.config.blank_pixels)
                             if self.config.blank_pixels else None)

    @property
    def psf(self) -> PSFModel:
        """The PSF in use, with the tapers that the configuration asks for."""
        return self._psf

    @property
    def noise_model(self) -> NoiseModel | None:
        """The noise in use, None without noise."""
        if self._noise_model is not None:
            return self._noise_model
        return self._mosaic if self.config.add_noise else None

    def _set_up_bright_stars(self) -> None:
        """Taper the kernels and build the parts of the bright-star model that the configuration asks for."""
        cfg = self.config
        if not (cfg.bright_star_far_field or cfg.nisp_psf_taper or cfg.bright_star_trails):
            return
        psf = measured_kernels(self._psf)
        annuli = join_annuli(cfg, psf, self.instrument)
        if annuli:
            self._psf = psf = tapered_at(psf, annuli)
        params = load_far_field_params() if cfg.bright_star_far_field else None
        spikes = KernelSpikes(DEFAULT_SPIKES if params is None else params.n_spikes)
        if params is not None:
            self._far_field = FarFieldLight(
                params, annuli, float(cfg.bright_star_min_peak_sigma), self.instrument, spikes)
            if cfg.off_field_stars:
                self._off_field = OffFieldStars(
                    params, float(cfg.off_field_min_peak_sigma), self.instrument)
        if cfg.bright_star_trails:
            self._trails = BrightStarTrails(psf.sets[Config.BAND_VIS.name], self.instrument, spikes)

    def warm_up(self) -> None:
        """Compile the numba kernel of the elastic warp for the dtype of these PSFs.

        A parent process calls this once before it forks its workers. They then inherit the compiled
        kernel instead of compiling it on their first field.
        """
        name = self.instrument.band_names[0]
        psf = self._psf.kernel(name, self._psf.sample(np.random.default_rng(0)))
        psf.elastic_warp(1.0, 1.0, seed=0)

    # ------------------------------------------------------------------ #
    @staticmethod
    def sum_rebin(arr_2d: np.ndarray, factor: int) -> np.ndarray:
        """Sum blocks of ``factor`` x ``factor`` pixels; rows and columns that fill no block are dropped."""
        return Image.rebin_array(
            arr_2d, int(factor), trim_remainder=True,
        )

    # ------------------------------------------------------------------ #
    # Stages of one scene
    # ------------------------------------------------------------------ #

    def _draw_scene(
        self,
        hr_shape: tuple[int, int],
        star_points: StarPoints | None,
        rng: np.random.Generator,
        custom_noise: _CustomNoise | None,
    ) -> _SceneDraws:
        """Draw what all bands share. The order of the draws is fixed; see docs/forward_model.md."""
        cfg = self.config
        lr_shape = (hr_shape[0] // self.instrument.rebin, hr_shape[1] // self.instrument.rebin)
        wings: tuple[DistantStarWing, ...] = ()
        if (self.noise_model is not None and cfg.add_artifacts and cfg.add_distant_star_wings
                and not cfg.off_field_stars):
            wings = draw_distant_star_wings(
                lr_shape, rng,
                probability=cfg.distant_star_wing_probability,
                amplitude_sigma_min=cfg.distant_star_wing_amplitude_sigma_min,
                amplitude_sigma_max=cfg.distant_star_wing_amplitude_sigma_max,
                width_min_lr_pix=cfg.distant_star_wing_width_min_lr_pix,
                width_max_lr_pix=cfg.distant_star_wing_width_max_lr_pix,
                fade_length_min_lr_pix=cfg.distant_star_wing_fade_length_min_lr_pix,
                fade_length_max_lr_pix=cfg.distant_star_wing_fade_length_max_lr_pix,
            )
        noise_state = MosaicNoiseState()
        custom_noise_state = None
        if custom_noise is not None:
            custom_noise_state = custom_noise.draw(lr_shape, self.instrument)
        elif cfg.add_noise:
            noise_state = self._mosaic.draw(lr_shape, self.instrument, rng)
        psf_sample = self._psf.sample(rng) if cfg.randomize_psf else None
        field_stars = (self._far_field.draw_stars(star_points, rng)
                       if self._far_field is not None and star_points is not None else None)
        off_field_stars = self._off_field.draw(hr_shape, rng) if self._off_field is not None else None
        return _SceneDraws(wings, noise_state, custom_noise_state, psf_sample, field_stars, off_field_stars)

    def _observe_optics(
        self, k: int, scene: np.ndarray, stars: np.ndarray | None, draws: _SceneDraws,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Band ``k`` after PSF and rebinning, without noise, and the part of it that is star light.

        Saturation looks at these planes, so a cosmic ray cannot black out a star-sized patch.
        """
        band = self.instrument.bands[k]
        psf = on_hr_grid(self._psf.kernel(band.name, draws.psf_sample), self.instrument, band.name)
        far_share = 0.0 if self._far_field is None else self._far_field.flux_share[band.name]
        reading = PixelReading.of(self.config.lr_pixels, psf, self.instrument.rebin)
        hr_e = psf.convolved_with(reading.padded(scene))
        if far_share > 0.0:
            hr_e *= np.float32(1.0 - far_share)
        star_e = None
        in_field = stars is not None and bool(np.any(stars))
        if stars is not None and in_field:
            core = stars * np.float32(1.0 - far_share) if far_share > 0.0 else stars
            star_e = convolve_stars(core, psf, margin=reading.margin)
            hr_e += star_e
        off_field = draws.off_field_stars
        if off_field is not None:
            spill = stamp_kernels((scene.shape[0], scene.shape[1]), off_field.row, off_field.column,
                                  off_field.flux_e[:, k] * (1.0 - far_share), psf, margin=reading.margin)
            hr_e += spill
            star_e = spill if star_e is None else star_e + spill

        signal_e = reading.read(hr_e)
        if self._far_field is not None and np.any(scene):
            signal_e = signal_e + self._far_field.of_galaxies(k, scene, psf, draws.psf_sample)
        if star_e is None:
            return signal_e, None
        star_signal_e = reading.read(star_e)
        if self._far_field is not None:
            groups = []
            if draws.field_stars is not None and in_field:
                groups.append((draws.field_stars, self._far_field.floor_e[band.name]))
            if self._off_field is not None and off_field is not None:
                groups.append((off_field, self._off_field.floor_e[band.name]))
            if groups:
                far_e = self._far_field.render(k, groups, psf, draws.psf_sample, signal_e.shape)
                signal_e = signal_e + far_e
                star_signal_e = star_signal_e + far_e
        return signal_e, star_signal_e

    def _add_band_noise(
        self,
        signal_e: np.ndarray,
        band: BandConfig,
        draws: _SceneDraws,
        rng: np.random.Generator,
        custom_noise: _CustomNoise | None,
    ) -> np.ndarray:
        """One band with its noise, detector artifacts and distant-star wing."""
        cfg = self.config
        if custom_noise is not None:
            lr_e = custom_noise.apply(signal_e, band, draws.custom_noise_state)
            if cfg.add_artifacts:
                lr_e = inject_mosaic_artifacts(
                    lr_e, band, rng, cfg.artifact_config, pixel_sigma_e=pixel_scatter(lr_e - signal_e),
                    defect_rates=cfg.defect_rates)
        elif cfg.add_noise:
            lr_e = apply_archive_noise(
                signal_e, band, rng,
                add_artifacts=cfg.add_artifacts,
                artifact_config=cfg.artifact_config,
                noise_scale_map=draws.noise_state.scale_maps.get(band.name),
                sky_rms_e=draws.noise_state.sky_rms_e.get(band.name),
                noise_texture=self._mosaic.texture,
                source_noise=self._mosaic.source_noise,
                defect_rates=cfg.defect_rates,
            )
        else:
            lr_e = signal_e
        if draws.wings:
            lr_e = add_distant_star_wings(
                lr_e, draws.wings, local_sigma_e=pixel_scatter(lr_e - signal_e))
        return lr_e.astype(np.float32, copy=False)

    def apply_saturation(
        self,
        lr_stack: np.ndarray,
        trigger: np.ndarray,
        rng: np.random.Generator,
        star_trigger: np.ndarray | None = None,
    ) -> None:
        """Black out saturated sources of ``lr_stack`` in place.

        ``trigger`` is the pre-noise optical signal that decides which
        sources saturate; ``star_trigger`` is the star plane's share of
        it, which lets galaxy light saturate at the extended well (see
        :func:`apply_saturation_masking`). Uses this simulator's well depths
        and blackout probabilities, and does nothing when saturation is off.
        """
        if self._sat_model is None:
            return
        apply_saturation_masking(
            lr_stack, self._sat_model, rng,
            band_names=self.instrument.band_names,
            trigger=trigger,
            star_trigger=star_trigger,
            mask_probability=self.config.saturation_mask_prob,
            bright_mask_probability=self.config.saturation_mask_prob_bright,
            bright_well_ratios=self.config.saturation_mask_ramp_well_ratios,
        )

    def apply_blank_pixels(
        self,
        lr_stack: np.ndarray,
        rng: np.random.Generator,
        sky_levels: dict[str, float] | None = None,
        trigger: np.ndarray | None = None,
        star_trigger: np.ndarray | None = None,
    ) -> None:
        """Zero the pixels of ``lr_stack`` that no exposure measured.

        With ``add_saturation`` and the scene's pre-noise ``trigger``
        (and the stars' share of it) the cores of bright stars are among
        them, in all four bands; the other blanks fall on NISP only.

        A release with persistence light (``"dr1_light"``) also adds the
        unmasked afterglow beside and between the masked persistence to the
        NISP bands, scaled by the scene's sky noise level; VIS and the HR
        target never get it.

        Fewer exposures leave more blanks, so the scene's exposure count
        follows its depth: where its H sky noise level (``sky_levels``) sits
        among the measured sky positions, from the shallowest (0) to the
        deepest (1). Without a level the depth is drawn at random. Does
        nothing unless ``config.blank_pixels`` names a release. The draws
        come last from ``rng``, so the rest of the field is the same with
        and without blanks.
        """
        if self._blank_model is None:
            return
        sky_levels = sky_levels or {}
        depth = _depth_quantile(sky_levels.get("H_E"), rng)
        cores = self._sat_model is not None and trigger is not None
        blank, light, _ = self._blank_model.draw_with_light(
            lr_stack.shape[:2], depth, rng,
            trigger=trigger if cores else None,
            star_trigger=star_trigger if cores else None,
        )
        for k, name in enumerate(BLANK_MASK_BAND_NAMES):
            plane = lr_stack[..., self.instrument.index(name)]
            if light is not None and light[..., k].any():
                # Persistence light comes in units of the band's MER RMS level.
                level = sky_levels.get(name)
                plane += light[..., k] * float(
                    self.instrument[name].mer_rms_e if level is None else level)
            plane[blank[..., k]] = 0.0

    # ------------------------------------------------------------------ #
    # Whole scenes
    # ------------------------------------------------------------------ #

    def apply(self, hr: Image, rng: np.random.Generator | None = None, *,
              store: ProvStore | None = None) -> Image:
        """Observe a scene and return only the observation, stamped with the scene as its parent.

        Parameters
        ----------
        hr : Image
            Clean scene, as for :meth:`process`.
        rng : numpy.random.Generator, optional
            Random source. None draws a fresh seed.
        store : optional
            Provenance store that hands out the id.

        Returns
        -------
        Image
            Shape ``(H // rebin, W // rebin, 4)``, electrons, role ``lr``.
        """
        if rng is None:
            rng = np.random.default_rng()
        lr_img, _hr_out = self.process(hr, rng)
        parent = hr.stamp.id if hr.stamp is not None else None
        parents = tuple(p for p in (parent,) if p is not None)
        return lr_img.with_role(Role.LR).with_stamp(
            Stamp(id=mint_id(store), parents=parents, schema_version=3,
                  subset=hr.subset))

    def _check_scene(self, hr_4ch: Image, star_hr_4ch: np.ndarray | None,
                     star_positions: str) -> np.ndarray | None:
        """Raise ValueError if the scene does not fit; return the star plane as float32."""
        if abs(hr_4ch.pixel_scale_arcsec - self.config.hr_pixel_scale) > _SCENE_SCALE_TOLERANCE_ARCSEC:
            raise ValueError(
                f"hr_4ch.pixel_scale_arcsec={hr_4ch.pixel_scale_arcsec} does not "
                f"match forward.hr_pixel_scale={self.config.hr_pixel_scale}"
            )
        if hr_4ch.band_names != self.instrument.band_names:
            raise ValueError(
                f"hr_4ch.band_names={hr_4ch.band_names} must equal {self.instrument.band_names}"
            )
        if star_hr_4ch is None:
            return None
        star_data = np.asarray(star_hr_4ch, np.float32)
        if star_data.shape != hr_4ch.data.shape:
            raise ValueError(
                f"star_hr_4ch shape {star_data.shape} must match HR scene "
                f"shape {hr_4ch.data.shape}"
            )
        if star_positions != self.config.star_positions:
            raise ValueError(
                f"the simulator has star_positions={self.config.star_positions!r}, but the stars were drawn "
                f"with {star_positions!r}; draw them with the same value and say it")
        return star_data

    def _bright_star_points(self, star_data: np.ndarray | None,
                            star_points: StarPoints | None) -> StarPoints | None:
        """The stars whose far field and trails are drawn, None if there are none or neither is on."""
        if star_data is None or (self._far_field is None and self._trails is None):
            return None
        if self.config.star_positions == NEAREST_PIXEL:
            return StarPoints.of_plane(star_data)
        if star_points is None:
            raise ValueError("bright_star_far_field and bright_star_trails need star_points, the list of the "
                             "stars, with star_positions='exact': on the plane a star covers many pixels")
        return star_points

    def process(
        self,
        hr_4ch: Image,
        rng: np.random.Generator | None = None,
        *,
        star_hr_4ch: np.ndarray | None = None,
        star_positions: str = NEAREST_PIXEL,
        star_points: StarPoints | None = None,
    ) -> tuple[Image, Image]:
        """Observe one scene.

        Parameters
        ----------
        hr_4ch : Image
            Clean scene, shape ``(H, W, 4)`` in stack electrons per HR pixel, bands VIS, Y_E, J_E, H_E.
        rng : numpy.random.Generator, optional
            Random source. None draws a fresh seed.
        star_hr_4ch : ndarray, shape (H, W, 4), electrons, optional
            The stars, each in one pixel or, with ``star_positions="exact"``, in a small patch with
            negative weights (:mod:`~euclid_polish.sky.generation.scene_stars`). They go through the same
            PSF as the scene. Giving them apart lets saturation tell star cores from galaxy light, and lets
            the caller choose a target without stars.
        star_positions : {"nearest_pixel", "exact"}
            How ``star_hr_4ch`` was drawn. The simulator cannot move the stars, so another value than its
            setting is a ValueError.
        star_points : StarPoints, optional
            The stars of ``star_hr_4ch`` as a list. The far field and the trails of bright stars need it for
            stars at exact positions. For stars on whole pixels the plane says it all and the list is ignored.

        Returns
        -------
        lr : Image
            The observation, shape ``(H // rebin, W // rebin, 4)`` in electrons with the sky subtracted.
            Pixels without data are 0.
        hr : Image
            The clean target: scene plus stars, trimmed to whole LR pixels.
        """
        star_data = self._check_scene(hr_4ch, star_hr_4ch, star_positions)
        if rng is None:
            rng = np.random.default_rng()
        # Children leave the stream of the built-in stages as it is. They are
        # made in this order so that extra artifacts do not change the noise.
        custom_noise = None if self._noise_model is None else _CustomNoise(self._noise_model, rng.spawn(1)[0])
        artifact_rng = rng.spawn(1)[0] if self._extra_artifacts else None

        rebin = self.instrument.rebin
        height, width = (n // rebin * rebin for n in hr_4ch.data.shape[:2])
        scene = hr_4ch.data[:height, :width, :]
        if star_data is not None:
            star_data = star_data[:height, :width, :]
        points = self._bright_star_points(star_data, star_points)
        draws = self._draw_scene((height, width), points, rng, custom_noise)

        observed, signals, star_signals = [], [], []
        for k, band in enumerate(self.instrument.bands):
            signal_e, star_signal_e = self._observe_optics(
                k, scene[..., k], None if star_data is None else star_data[..., k], draws)
            observed.append(self._add_band_noise(signal_e, band, draws, rng, custom_noise))
            signals.append(signal_e.astype(np.float32, copy=False))
            star_signals.append(np.zeros_like(signals[-1]) if star_signal_e is None
                                else star_signal_e.astype(np.float32, copy=False))
        lr_stack = np.stack(observed, axis=-1)
        trigger = np.stack(signals, axis=-1)
        # Without a star plane nobody can tell star cores from galaxy light.
        star_trigger = (
            np.stack(star_signals, axis=-1)
            if star_data is not None or draws.off_field_stars is not None else None)

        if self._blank_model is None:
            self.apply_saturation(lr_stack, trigger, rng, star_trigger)
        else:
            sky_levels = None if custom_noise is not None else draws.noise_state.sky_rms_e
            self.apply_blank_pixels(lr_stack, rng, sky_levels, trigger, star_trigger)
            if self._trails is not None:
                self._trails.blank(lr_stack, rng, stars=points, off_field=draws.off_field_stars,
                                   psf_sample=draws.psf_sample)
        if artifact_rng is not None:
            lr_stack = apply_artifacts(
                lr_stack, trigger, self._extra_artifacts, self.instrument, artifact_rng)

        return self._observation(hr_4ch, lr_stack), _clean_target(hr_4ch, scene, star_data)

    def _observation(self, hr_4ch: Image, lr_stack: np.ndarray) -> Image:
        wcs = hr_4ch.fits_wcs
        return Image(
            data=lr_stack,
            pixel_scale_arcsec=self.instrument.lr_scale_arcsec,
            band_names=self.instrument.band_names,
            is_clean=False,
            fits_wcs=None if wcs is None else wcs.scaled(1.0 / self.instrument.rebin),
            index=hr_4ch.index,
            subset=hr_4ch.subset,
        )


def _clean_target(hr_4ch: Image, scene: np.ndarray, star_data: np.ndarray | None) -> Image:
    """The target of a scene trimmed to ``scene``: the scene plus its stars."""
    target = scene.astype(np.float32, copy=True)
    if star_data is not None:
        target += star_data
    return Image(
        data=target,
        pixel_scale_arcsec=hr_4ch.pixel_scale_arcsec,
        band_names=hr_4ch.band_names,
        is_clean=True,
        fits_wcs=hr_4ch.fits_wcs,
        index=hr_4ch.index,
        subset=hr_4ch.subset,
        metadata=hr_4ch.metadata,
    )
