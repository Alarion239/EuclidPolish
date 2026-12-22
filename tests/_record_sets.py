"""What the tests of the record sets share: small models, shards made here, and a pool without processes."""

from __future__ import annotations

from concurrent.futures import Future

from euclid_polish.config import Config
from euclid_polish.forward.record_sets.parallel import ShardMaker
from euclid_polish.forward.record_sets.shards import Shard
from euclid_polish.io.holdout import EVERY
from euclid_polish.provenance.ids import ProvId
from euclid_polish.psf.psf_library import load_all_band_psfs
from euclid_polish.sky.generation.gen_provenance import ShardStampPlan
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)

STAMPS = ShardStampPlan(run_id=ProvId("7f3a9c21"), clean_id=ProvId("4b1e7a90"),
                        hr_id=ProvId("2b8e44d1"), dirty_id=ProvId("9c1f0a7d"))


def observation_simulator(**settings) -> ObservationSimulator:
    """The observation with Gaussian PSFs."""
    return ObservationSimulator(psfs_by_band=load_all_band_psfs(psf_dir="/nonexistent_dir_for_test"),
                                config=ObservationSimulatorConfig(**{"add_noise": True, **settings}))


def small_models(**scenes) -> tuple[SkySimulator, ObservationSimulator]:
    """Simulators of empty fields of 96 pixels."""
    config = SkySimulatorConfig(**{
        "image_size": 96, "pixel_scale": Config.DEFAULT_PIXEL_SCALE, "galaxy_density_arcmin2": 0.0,
        "lens_density_arcmin2": 0.0, **scenes})
    return SkySimulator(None, config), observation_simulator()


def shard_maker(scenes: SkySimulator, observation: ObservationSimulator, records_dir: str) -> ShardMaker:
    """The models of a worker whose splits share the galaxies and the PSF clusters."""
    return ShardMaker(scenes, {EVERY: observation}, records_dir)


def make_shard(scenes, observation, records_dir: str, split: str, start: int, count: int, number: int,
               seed: tuple[int, ...], **settings) -> None:
    """Write the parts of one shard, as a worker does."""
    shard_maker(scenes, observation, records_dir).make(
        Shard(split, start, count, number, seed, **settings))


class InlinePool:
    """Stands in for ``ProcessPoolExecutor``: runs every task here and records how it was configured.

    Its initializer runs once, as for one worker.
    """

    instances: list[dict] = []

    def __init__(self, max_workers=None, **options):
        type(self).instances.append(options)
        if options.get("initializer") is not None:
            options["initializer"](*options.get("initargs", ()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future
