"""
Multi-band clean-HR scene generator.

Every field galaxy uses a resolved TNG50 SKIRT morphology. The active Euclid
prior supplies a VIS Sérsic half-light radius, a jointly conditioned VIS 2FWHM
aperture brightness, and an empirical (colors, SFR) draw resampled from real
Q1 catalog rows at that brightness and radius. The observed radius stays
fixed; one shared scale sets the exact VIS aperture target, then three
per-band scalars set the drawn NISP/VIS flux ratios (no redshift is assigned —
the z dependence of colors lives inside the empirical color distributions).
The SFR steers only the TNG donor choice, through a rank-space kernel. The
same brightness draw supplies the MER photometric FWHM that defines the
aperture radius and target PSF used by the normalization.

The output of :meth:`SkySimulator.simulate_field` is a single :class:`Image`
with ``data`` of shape ``(H, W, 4)`` in **raw electrons** on the 0.05″ HR
grid, one channel per band ordered as :attr:`Config.LR_INPUT_BAND_NAMES`
(``VIS, Y_E, J_E, H_E``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish.io.holdout import EVERY
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.records import Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.generation.compositing import composite_stamp
from euclid_polish.sky.generation.cosmos_tng_prior import GalaxyPrior
from euclid_polish.sky.generation.field_geometry import FieldGeometry
from euclid_polish.sky.generation.galaxy_record import galaxy_record, population_fields
from euclid_polish.sky.generation.mer_aperture import maximum_aperture_reach_pixels

# Live training and analysis scripts import the inject functions and _deposit_star from this module.
from euclid_polish.sky.generation.scene_stars import (
    _deposit_star,
    deposit_star_record,
    draw_bright_stars,
    draw_star_record,
    inject_bright_stars,
    inject_random_stars,
    star_band_magnitudes_from_record,
)
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior
from euclid_polish.sky.generation.tng_donors import TNGDonors
from euclid_polish.sky.generation.tng_galaxies import TNGGalaxies
from euclid_polish.sky.generation.tng_lenses import TNGLenses
from euclid_polish.sky.observation.off_field_stars import load_off_field_prior
from euclid_polish.tng import TNGAtlas, TNGRenderer
from euclid_polish.tng.types import TNGView

__all__ = [
    "SkySimulator", "SkySimulatorConfig", "_deposit_star", "draw_bright_stars", "inject_bright_stars",
    "inject_random_stars", "star_band_magnitudes_from_record",
]

log = logging.getLogger(__name__)

_OFF_FIELD_GALAXY_SEED_TAG = 0x4F464647  # ``OFFG``


@dataclass(frozen=True)
class _FieldStreams:
    """One random stream per kind of source.

    The stream of the caller gives three numbers per field. The number of galaxies can therefore never
    shift the stars, the lenses or the observation.
    """

    galaxies: np.random.Generator
    off_field_galaxies: np.random.Generator
    stars: np.random.Generator
    lenses: np.random.Generator

    @classmethod
    def drawn_from(cls, rng: np.random.Generator) -> _FieldStreams:
        galaxies, stars, lenses = rng.integers(0, np.iinfo(np.uint64).max, size=3, dtype=np.uint64)
        return cls(
            galaxies=np.random.default_rng(galaxies),
            off_field_galaxies=np.random.default_rng(
                np.random.SeedSequence([int(galaxies), _OFF_FIELD_GALAXY_SEED_TAG])),
            stars=np.random.default_rng(stars),
            lenses=np.random.default_rng(lenses),
        )


@dataclass(frozen=True)
class _GalaxyJob:
    """One proposed galaxy: the seed of its own stream, and whether it is outside the field."""

    seed: int
    off_field: bool


@dataclass
class _SceneRecords:
    """The records of the sources on one field."""

    galaxies: list[dict] = field(default_factory=list)
    off_field_galaxies: list[dict] = field(default_factory=list)
    stars: list[dict] = field(default_factory=list)
    lenses: list[dict] = field(default_factory=list)


class SkySimulator:
    """Generates ``(H, W, 4)`` clean HR fields in electrons.

    The population draws the galaxies, and TNG donors give them their shapes.

    Parameters
    ----------
    population_prior : GalaxyPrior or None
        The population of galaxies. None is for fields with stars or lenses only.
    config : SkySimulatorConfig, optional
        Size, densities and data of the scene.
    vis_psf_set : PSFSet, optional
        The VIS kernels of the observation. They limit the size of rendered galaxies if the population does
        not draw an aperture of its own.

    Raises
    ------
    ValueError
        If the settings are invalid, or the data that they need is missing.
    RuntimeError
        If galaxies are wanted and the TNG atlas is empty.
    """

    def __init__(
        self,
        population_prior: GalaxyPrior | None,
        config: SkySimulatorConfig | None = None,
        *,
        vis_psf_set: PSFSet | None = None,
    ):
        self.population_prior = population_prior
        self.config = config or SkySimulatorConfig()
        self.vis_psf_set = vis_psf_set
        ok, why = self.config.validate()
        if not ok:
            raise ValueError(f"Invalid generator config: {why}")
        _require_density_within_population(population_prior, self.config)
        self._field = FieldGeometry(
            side=self.config.image_size, pixel_scale=self.config.pixel_scale,
            padding=int(self.config.galaxy_off_field_padding_hr_pix))
        aperture_reach = maximum_aperture_reach_pixels(
            population_prior, vis_psf_set, self.config.pixel_scale, self.config.vis_aperture)
        self._tng_max_output_side = int(2 * max(self.config.image_size, aperture_reach + 2) + 1)
        self.tng_renderer = TNGRenderer(
            pixel_scale_arcsec=self.config.pixel_scale,
            max_output_side=self._tng_max_output_side,
            tng=self.config.tng,
        )
        self.stellar_prior = (
            EmpiricalStellarPrior.from_payload(self.config.star_prior_payload)
            if self.config.star_prior_payload else None
        )
        _require_populations(population_prior, self.stellar_prior, self.config)
        self.tng_atlas = _open_atlas(population_prior, self.config)
        self._donors: TNGDonors | None = None
        self._galaxies: TNGGalaxies | None = None
        self._lenses: TNGLenses | None = None
        if self.tng_atlas is not None:
            self._donors = TNGDonors(self.tng_atlas, self.config.pixel_scale,
                                     strict=self.config.strict_population_artifacts)
            if population_prior is not None:
                self._galaxies = TNGGalaxies(population_prior, self._donors, self.tng_renderer, self._field,
                                             vis_aperture=self.config.vis_aperture)
            if self.tng_atlas:
                colors = None if population_prior is None else population_prior.color_sfr_sampler
                self._lenses = TNGLenses(self._donors, self.tng_renderer, self.config, colors)

    def warm_up(self) -> None:
        """Compile the renderer's numba kernels; a generation parent calls
        this once so the workers it forks inherit them compiled."""
        self.tng_renderer.warm_up()

    def reset_donor_balance(self, part: str = EVERY) -> None:
        """Forget every donor pick, so later draws balance from zero again.

        ``part`` of :mod:`euclid_polish.io.holdout` says which TNG galaxies the scenes may show from now on,
        as galaxies, deflectors and lensed sources.

        Each pick down-weights its donor by ``(1 + uses)^-0.5`` for later
        picks. Generation calls this before every parallel shard and every
        serial split, making each a pure function of its seed instead of
        depending on what the same process generated before it.
        """
        if self._donors is not None:
            self._donors.reset_balance(part)

    def generate(self, rng: np.random.Generator | None = None, *, store: ProvStore | None = None,
                 **kwargs: Any) -> Image:
        """Generate one clean HR field as a stamped :class:`Image` (role ``'hr'``)."""
        if rng is None:
            rng = np.random.default_rng()
        sky, _meta = self.simulate_field(rng, **kwargs)
        return sky.with_role(Role.HR).with_stamp(
            Stamp(id=mint_id(store), schema_version=3))

    def simulate_field(
        self,
        rng: np.random.Generator,
        *,
        n_galaxies: int | None = None,
        n_stars:   int | None = None,
        n_lenses:  int | None = None,
        position: tuple[float, float] | None = None,
        deposit_stars: bool = False,
    ) -> tuple[Image, dict]:
        """Render one clean HR field in 4 bands.

        The scene holds galaxies and lenses. Its stars are drawn and recorded, but not on the pixels: the
        observation adds them, new ones per visit in live training, or the recorded ones for the fixed
        validate and test fields.

        Parameters
        ----------
        rng : numpy Generator
            Gives the seeds of the field.
        n_galaxies, n_stars, n_lenses : int, optional
            Number of sources. By default it is drawn from the densities. With ``n_galaxies`` there are no
            galaxies outside the field.
        position : tuple of float, optional
            ``(x, y)`` in HR pixels for every source in the field, for example the center of a cutout of one
            object. By default each source gets a random position.
        deposit_stars : bool, optional
            Put the stars on the pixels too.

        Returns
        -------
        Image
            The field in raw electrons, with shape ``(image_size, image_size, 4)``.
        dict
            The densities, and one record per source.
        """
        config, area = self.config, self._field.area_arcmin2
        streams = _FieldStreams.drawn_from(rng)
        jobs = self._galaxy_jobs(streams, n_galaxies)
        if n_stars is None:
            n_stars = int(streams.stars.poisson(config.star_density_arcmin2 * area))
        if n_lenses is None:
            n_lenses = int(streams.lenses.poisson(config.lens_density_arcmin2 * area))

        canvas = np.zeros(
            (config.image_size, config.image_size, Config.NUM_LR_CHANNELS), dtype=np.float32)
        records = _SceneRecords()
        self._add_galaxies(canvas, jobs, records, position)
        records.stars.extend(self._draw_stars(streams.stars, n_stars, position))
        if deposit_stars:
            for star in records.stars:
                deposit_star_record(canvas, star)
        for _ in range(n_lenses):
            lens = self._add_lens(canvas, streams.lenses, position)
            if lens is not None:
                records.lenses.append(lens)

        metadata = self._field_metadata(records, n_off_field_proposals=sum(job.off_field for job in jobs))
        sky = Image(
            data=canvas,
            pixel_scale_arcsec=config.pixel_scale,
            band_names=Config.LR_INPUT_BAND_NAMES,
            is_clean=True,
            metadata=metadata,
        )
        return sky, metadata

    # ------------------------------------------------------------------ #
    def _galaxy_jobs(self, streams: _FieldStreams, n_galaxies: int | None) -> list[_GalaxyJob]:
        """The galaxies to draw, those in the field first."""
        if n_galaxies is not None:
            seeds = streams.galaxies.integers(
                0, np.iinfo(np.uint64).max, size=int(n_galaxies), dtype=np.uint64)
            return [_GalaxyJob(int(seed), off_field=False) for seed in seeds]
        jobs = [_GalaxyJob(seed, off_field=False)
                for seed in self._random_galaxy_seeds(streams.galaxies, self._field.area_arcmin2)]
        if self.config.galaxy_density_arcmin2 > 0.0 and self._field.padding > 0:
            jobs += [_GalaxyJob(seed, off_field=True) for seed in self._random_galaxy_seeds(
                streams.off_field_galaxies, self._field.frame_area_arcmin2)]
        return jobs

    def _random_galaxy_seeds(self, rng: np.random.Generator, area_arcmin2: float) -> list[int]:
        """Seeds for a Poisson number of galaxies on an area.

        The galaxies are proposed at the master density and thinned to the wanted one, so the galaxies at a
        lower density are a subset of those at a higher one.
        """
        density, master_density = (
            self.config.galaxy_density_arcmin2, self.config.galaxy_thinning_max_density_arcmin2)
        master_density = float(density if master_density is None else master_density)
        count = int(rng.poisson(master_density * area_arcmin2))
        keep_probability = density / master_density if master_density > 0 else 0.0
        keep = rng.random(count) < keep_probability
        proposals = rng.integers(0, np.iinfo(np.uint64).max, size=count, dtype=np.uint64)
        return [int(seed) for seed in proposals[keep]]

    def _add_galaxies(self, canvas: np.ndarray, jobs: Sequence[_GalaxyJob], records: _SceneRecords,
                      position: tuple[float, float] | None) -> None:
        """Render ``jobs`` in order. While one renders, the files of the next donor are read."""
        self._prefetch_next_donor(jobs, -1)
        for index, job in enumerate(jobs):
            rng = np.random.default_rng(job.seed)
            record = self._add_tng_galaxy(
                canvas,
                rng,
                position=self._field.random_frame_position(rng) if job.off_field else position,
                off_field=job.off_field,
                on_view_chosen=partial(self._prefetch_next_donor, jobs, index),
            )
            if record is not None:
                (records.off_field_galaxies if job.off_field else records.galaxies).append(record)

    def _add_tng_galaxy(
        self, canvas: np.ndarray, rng: np.random.Generator,
        *, position: tuple[float, float] | None = None,
        off_field: bool = False,
        on_view_chosen: Callable[[], None] | None = None,
    ) -> dict | None:
        """Add one galaxy to ``canvas``. None if there is no population or the field gets no light."""
        if self._galaxies is None or self.population_prior is None:
            return None
        if off_field and position is None:
            raise ValueError("an off-field galaxy requires an exterior position")
        galaxy = self._galaxies.generate(
            rng, off_field_position=position if off_field else None, on_view_chosen=on_view_chosen)
        if galaxy is None:
            return None
        if position is None:
            position = self._field.random_position(rng)
        intersects = composite_stamp(canvas, galaxy.rendered.data, *position)
        if off_field and not intersects:
            return None
        return galaxy_record(
            galaxy.draw, galaxy.pick, galaxy.rendered, position=position, off_field=off_field,
            prior=self.population_prior, galaxy_density_arcmin2=self.config.galaxy_density_arcmin2)

    def _peek_tng_view(self, rng: np.random.Generator, *, off_field: bool) -> TNGView | None:
        """The donor view of the galaxy with this fresh stream, if it renders one."""
        if self._galaxies is None:
            return None
        position = self._field.random_frame_position(rng) if off_field else None
        return self._galaxies.peek_view(rng, off_field_position=position)

    def _prefetch_next_donor(self, jobs: Sequence[_GalaxyJob], after: int) -> None:
        """Start to read the donor of the first galaxy after ``jobs[after]`` that will render one.

        This is only a look-ahead: no draw depends on it. Its errors are logged and do not stop the field.
        """
        try:
            for job in jobs[after + 1:]:
                view = self._peek_tng_view(np.random.default_rng(job.seed), off_field=job.off_field)
                if view is not None:
                    self.tng_renderer.prefetch(view)
                    return
                if not job.off_field:
                    return
        except Exception:
            log.exception("looking ahead to the next donor failed; its files are read when it renders")

    def _draw_stars(self, rng: np.random.Generator, n_stars: int,
                    position: tuple[float, float] | None) -> list[dict]:
        """Records of ``n_stars`` stars, and of the bright ones that their law leaves out."""
        stars = [self._draw_star(rng, position) for _ in range(n_stars)]
        if self.config.infield_bright_stars and self.stellar_prior is not None:
            stars += draw_bright_stars(
                rng, self.config.image_size, prior=load_off_field_prior(), stellar_prior=self.stellar_prior,
                mag_min=self.config.infield_bright_mag_min, pixel_scale_arcsec=self.config.pixel_scale)
        return stars

    def _draw_star(self, rng: np.random.Generator, position: tuple[float, float] | None) -> dict:
        """Record of one star: its position and its magnitude in every band."""
        if position is None:
            position = self._field.random_position(rng)
        if self.stellar_prior is None:
            raise ValueError("an active empirical stellar prior is required")
        return draw_star_record(rng, position, self.stellar_prior)

    def _add_lens(self, canvas: np.ndarray, rng: np.random.Generator,
                  position: tuple[float, float] | None) -> dict | None:
        """Add one strong lens to ``canvas``. None if no system could be drawn."""
        system = None if self._lenses is None else self._lenses.generate(rng)
        if system is None:
            return None
        if position is None:
            position = self._field.random_position(rng)
        system.paint(canvas, position)
        return system.record(position)

    def _field_metadata(self, records: _SceneRecords, *, n_off_field_proposals: int) -> dict[str, Any]:
        config, prior = self.config, self.population_prior
        master_density = config.galaxy_thinning_max_density_arcmin2
        return {
            "field_area_arcmin2": float(self._field.area_arcmin2),
            **population_fields(prior, config.galaxy_density_arcmin2),
            "galaxy_thinning_max_density_arcmin2": None if master_density is None else float(master_density),
            "population_prior": "none" if prior is None else prior.population_label,
            "star_density_arcmin2": float(config.star_density_arcmin2),
            "star_population_fingerprint": (
                str(config.star_prior_payload.get("fingerprint", ""))
                if config.star_prior_payload else "none"
            ),
            "lens_density_arcmin2": float(config.lens_density_arcmin2),
            "n_galaxies": len(records.galaxies),
            "n_off_field_galaxy_proposals": n_off_field_proposals,
            "n_off_field_galaxies": len(records.off_field_galaxies),
            "n_stars": len(records.stars),
            "n_lenses": len(records.lenses),
            "galaxies": records.galaxies,
            "off_field_galaxies": records.off_field_galaxies,
            "stars": records.stars,
            "lenses": records.lenses,
        }


def _require_density_within_population(prior: GalaxyPrior | None, config: SkySimulatorConfig) -> None:
    """Raise if the scene wants more galaxies than the magnitude law of the population has."""
    limit = None if prior is None else prior.surface_density_arcmin2
    if limit is None:
        return
    wanted = max(config.galaxy_density_arcmin2, config.galaxy_thinning_max_density_arcmin2 or 0.0)
    if wanted > float(limit) + 1e-9:
        raise ValueError(
            "galaxy density exceeds the activated magnitude-law "
            f"population limit of {float(limit):g} arcmin^-2"
        )


def _require_populations(prior: GalaxyPrior | None, stellar_prior: EmpiricalStellarPrior | None,
                         config: SkySimulatorConfig) -> None:
    """Raise if the scene wants sources that no population describes."""
    if prior is None and config.galaxy_density_arcmin2 > 0.0:
        raise ValueError("population_prior=None requires galaxy_density_arcmin2=0")
    if not config.strict_population_artifacts:
        return
    if config.star_density_arcmin2 > 0.0 and stellar_prior is None:
        raise ValueError("strict population generation requires an active empirical stellar prior")
    if prior is None and config.lens_density_arcmin2 > 0.0:
        raise ValueError("strict population generation requires a galaxy population prior")


def _open_atlas(prior: GalaxyPrior | None, config: SkySimulatorConfig) -> TNGAtlas | None:
    """Open the atlas if the scene can have galaxies or lenses.

    Opening only reads. The parent of a generation run repairs the manifest before its workers start, and
    every worker checks the same snapshot.
    """
    if prior is None and not config.lens_density_arcmin2 > 0.0:
        return None
    try:
        atlas = TNGAtlas.open(
            config.tng_galaxy_dir,
            properties_path=config.tng_properties_csv or None,
            manifest_path=config.tng_radius_manifest_path or None,
            tng=config.tng,
        )
    except ValueError as exc:
        raise ValueError(f"TNG atlas is not submit-ready: {exc}") from exc
    if config.galaxy_density_arcmin2 > 0.0 and not atlas:
        # A warning is not enough: without donors every field would hold stars only.
        raise RuntimeError(
            f"galaxy_density_arcmin2={config.galaxy_density_arcmin2:g} but "
            f"ZERO usable TNG galaxies under "
            f"{config.tng_galaxy_dir!r} (a galaxy needs its .done "
            "marker + complete four-band views — an empty dir usually means the "
            "atlas was purged from netscratch). Re-download it via the "
            "TNG atlas page's download step, or set "
            "galaxy_density_arcmin2=0 for star-only fields.")
    return atlas
