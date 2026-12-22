"""What a run that makes a record set is asked for: its splits, its seed and its two models."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.forward.record_sets.description import describe_scenes
from euclid_polish.forward.record_sets.files import KINDS, RECORD_KINDS, SPLITS, remove_files, remove_parts
from euclid_polish.forward.record_sets.observation import ABSENT_SETTINGS, describe_observation
from euclid_polish.io.holdout import EVERY, SHARED, TEST, TRAINING, check_test_sources, part_of_split
from euclid_polish.psf.cluster_positions import HELD_OUT_CLUSTERS, held_out_clusters
from euclid_polish.psf.fingerprint import PSF_KERNELS, kernel_fingerprints
from euclid_polish.psf.psf_library import any_signed_kernel, load_all_band_psf_sets, psf_kinds
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.generation.gen_provenance import GenerationContext, make_generation_context
from euclid_polish.sky.generation.phz_galaxy_prior import population_prior_from_payload
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.sky.observation.psf_wings import AS_MEASURED, PSF_WINGS, psf_wing_laws

#: Every split draws from its own streams of the run's seed. The tags of the streams are far above the
#: shard numbers, which take the same place in the seed of a parallel run.
_SPLIT_TAGS = {"train": 1, "validate": 2, "test": 3}
SCENE_STREAM = 10_000
OBSERVATION_STREAM = 10_001


def resolve_seed(seed: int | None) -> int:
    """``seed``, or a fresh random one when it is ``None`` or negative."""
    if seed is not None and int(seed) >= 0:
        return int(seed)
    return int.from_bytes(os.urandom(8), "little")


def split_rng(run_seed: int, split: str, stream: int) -> np.random.Generator:
    """The generator of one split and stream of a run that makes the fields in one process."""
    return np.random.default_rng([run_seed, _SPLIT_TAGS[split], stream])


def shard_seed(run_seed: int, split: str, shard: int) -> tuple[int, int, int]:
    """The seed of one shard of a parallel run."""
    return run_seed, _SPLIT_TAGS[split], shard


@dataclass(frozen=True)
class SplitRequest:
    """The splits of a run and what happens to the files it finds.

    Attributes
    ----------
    sizes : mapping of str to int
        Number of fields by split; a split of 0 fields is left out.
    anew : tuple of str
        Splits to delete and make again; the other splits stay as they are. Empty selects all splits.
    force : bool
        Delete and make again all splits.
    clean_train_only : bool
        Make only the scenes of ``train``, without stars: live training draws the stars and observes
        the scenes at every visit.
    """

    sizes: Mapping[str, int]
    anew: tuple[str, ...] = ()
    force: bool = False
    clean_train_only: bool = False

    def selected(self, split: str) -> bool:
        return not self.anew or split in self.anew

    def is_anew(self, split: str) -> bool:
        return self.force or split in self.anew

    def clean_only(self, split: str) -> bool:
        return self.clean_train_only and split == "train"

    def record_kinds(self, split: str) -> tuple[str, ...]:
        return ("clean",) if self.clean_only(split) else RECORD_KINDS

    def size(self, split: str) -> int:
        return int(self.sizes.get(split, 0))

    @property
    def total(self) -> int:
        return sum(self.size(split) for split in SPLITS if self.selected(split))


@dataclass(frozen=True)
class ModelSetup:
    """What the scene simulator and the observation are built from; a worker process gets it and builds both.

    Attributes
    ----------
    scenes : SkySimulatorConfig
    observation : ObservationSimulatorConfig
    population : dict or None
        The galaxy population; ``None`` for scenes without galaxies.
    psf_dir : str
    require_empirical_psf : bool or None
        See :func:`~euclid_polish.psf.psf_library.load_all_band_psf_sets`.
    psf_wings : {"as_measured", "halo_matched"}
        ``halo_matched`` removes the flat pedestal of the measured kernels when they are loaded, 4 to 7% of
        their light (:mod:`euclid_polish.sky.observation.psf_wings`). Records without this value are
        ``as_measured``.
    test_sources : {"shared", "held_out"}
        Whether the test may show the TNG galaxies and the PSF clusters of the other splits. With
        ``"shared"`` it does, so a test score also rewards what the network remembers of them. With
        ``"held_out"`` a tenth of both is kept for the test, see :mod:`euclid_polish.io.holdout`.
    """

    scenes: SkySimulatorConfig
    observation: ObservationSimulatorConfig
    population: dict[str, Any] | None = field(repr=False)
    psf_dir: str
    require_empirical_psf: bool | None = None
    psf_wings: str = AS_MEASURED
    test_sources: str = SHARED

    def __post_init__(self) -> None:
        if self.psf_wings not in PSF_WINGS:
            raise ValueError(f"psf_wings must be one of {', '.join(PSF_WINGS)}, got {self.psf_wings!r}")
        check_test_sources(self.test_sources)

    def described_observation(self) -> dict[str, Any]:
        """The complete observation as the description of a record file says it."""
        return describe_observation(self.observation, psf_wings=self.psf_wings)

    def described_kernels(self) -> dict[str, Any]:
        """Which measured kernels observe the scenes, as the description of a record file says it: their
        fingerprints and, if the test has clusters of its own, where these lie on the sky."""
        described: dict[str, Any] = {PSF_KERNELS: kernel_fingerprints(self.psf_dir)}
        if self.test_sources != SHARED:
            described[HELD_OUT_CLUSTERS] = held_out_clusters(self.psf_dir)
        return described

    def psf_sets(self) -> dict[str, PSFSet]:
        return load_all_band_psf_sets(psf_dir=self.psf_dir, require_empirical=self.require_empirical_psf,
                                      target_pixel_scale=Config.DEFAULT_PIXEL_SCALE,
                                      wing_laws=psf_wing_laws(self.psf_wings))

    def galaxy_prior(self) -> Any:
        return None if self.population is None else population_prior_from_payload(self.population)

    def scene_simulator(self, psf_sets: Mapping[str, PSFSet], prior: Any) -> SkySimulator:
        return SkySimulator(prior, self.scenes, vis_psf_set=psf_sets["VIS"])

    def observation_simulator(self, psf_sets: dict[str, PSFSet]) -> ObservationSimulator:
        return ObservationSimulator(psf_sets_by_band=psf_sets, config=self.observation)

    def observation_simulators(self, psf_sets: dict[str, PSFSet]) -> dict[str, ObservationSimulator]:
        """The simulator of every part that a split of the run can draw from (:meth:`part`)."""
        parts = (EVERY,) if self.test_sources == SHARED else (TRAINING, TEST)
        return {part: self.observation_simulator({band: kernels.of_part(part)
                                                  for band, kernels in psf_sets.items()}) for part in parts}

    def part(self, split: str) -> str:
        """The part of the galaxies and clusters that a split draws from."""
        return part_of_split(self.test_sources, split)


@dataclass(frozen=True)
class RecordRun:
    """One run: where it writes, what it makes, from what, and how it reports.

    ``seed`` and the sizes of the splits replay a run; a parallel run also needs the number of workers.

    Signed kernels keep their negative pixels whatever the settings ask. ``models`` then holds
    ``psf_negative_pixels="keep"``, so that the records say what was done.
    """

    records_dir: str
    splits: SplitRequest
    models: ModelSetup
    seed: int
    log: Callable[[str], None]

    def __post_init__(self) -> None:
        models = self.models
        if models.observation.psf_negative_pixels != "keep" and (
                models.psf_wings != AS_MEASURED or any_signed_kernel(models.psf_dir)):
            observation = replace(models.observation, psf_negative_pixels="keep")
            object.__setattr__(self, "models", replace(models, observation=observation))

    def provenance(self, config: Any, *, makes_scenes: bool = True,
                   observes: bool = True) -> GenerationContext | None:
        """The identity of the run that made its records with ``config``; ``None`` when the store fails.

        The description of every file says which sources the splits share, how the scenes were made if the run
        ``makes_scenes``, and the complete observation with its kernels if it ``observes`` them. Training
        compares them with its own. A split that is only clean leaves out what is about PSFs and observation,
        see :func:`~euclid_polish.forward.record_sets.provenance.finalize`.
        """
        context = make_generation_context(config, seed=self.seed)
        if context is not None:
            context.descriptors["psf_kinds"] = psf_kinds(self.models.psf_dir)
            context.descriptors["test_sources"] = self.models.test_sources
            if makes_scenes:
                context.descriptors["scenes"] = describe_scenes(self.models.scenes, self.models.population)
            if observes:
                context.descriptors["observation"] = self.models.described_observation()
                context.descriptors |= self.models.described_kernels()
        return context

    def log_targets(self) -> None:
        if self.splits.anew:
            self.log("  targeted regeneration: " + ", ".join(self.splits.anew)
                     + " (all other splits remain untouched)")

    def remove_old_files(self) -> None:
        """Delete everything of the splits that are made anew."""
        for split in SPLITS:
            if self.splits.size(split) > 0 and self.splits.is_anew(split):
                remove_parts(self.records_dir, split)
                remove_files(self.records_dir, split, KINDS, log=self.log)

    def log_observation(self) -> None:
        """Say how the dirty images of the run are made."""
        config, described = self.models.observation, self.models.described_observation()
        self.log(f"  PSF warp: p={config.psf_warp_prob:g}, alpha_max={config.psf_warp_alpha_max:g} HR px, "
                 f"sigma={config.psf_warp_sigma:g} HR px")
        bright_stars = [name for name, on in (
            ("far field", config.bright_star_far_field), ("NISP taper", config.nisp_psf_taper),
            ("off-field stars", config.off_field_stars), ("trails", config.bright_star_trails)) if on]
        if bright_stars:
            self.log("  bright stars: " + ", ".join(bright_stars))
        corrections = [f"{name}={described[name]}" for name in OBSERVATION_CORRECTIONS
                       if described[name] != ABSENT_SETTINGS[name]]
        if corrections:
            self.log("  corrections of the observation: " + ", ".join(corrections))
        if self.models.test_sources != SHARED:
            self.log(f"  test sources: {self.models.test_sources} (no other split has the galaxies "
                     "and PSF clusters of the test)")
        if config.blank_pixels:
            self.log(f"  blank pixels: {config.blank_pixels.upper()} rates (pixels no exposure measured, "
                     "bright star cores)")
        else:
            self.log("  blank pixels: off; rectangular saturation blackout, "
                     f"probability {config.saturation_mask_prob:g}")
        self.log(f"  noise model: {config.noise_model}")


__all__ = [
    "OBSERVATION_STREAM", "SCENE_STREAM", "ModelSetup", "RecordRun", "SplitRequest", "resolve_seed",
    "shard_seed", "split_rng",
]
