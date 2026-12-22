"""The training data: scenes, their observation with the Euclid model, and figures of both."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from questionary import confirm, select
from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.forward import observation_config
from euclid_polish.forward.record_sets.description import MissingDescriptionError
from euclid_polish.forward.record_sets.files import SPLITS, sources_path
from euclid_polish.forward.record_sets.observation import recorded_test_sources
from euclid_polish.forward.record_sets.request import resolve_seed
from euclid_polish.forward.record_sets.starfull import observe_with_stars, recorded_stars
from euclid_polish.image import Image
from euclid_polish.image.tfio import deserialize_image, open_writer, read_images, tfrecord_path
from euclid_polish.io.holdout import SHARED
from euclid_polish.psf.psf_library import load_all_band_psf_sets, psf_inventory
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator
from euclid_polish_lab.cli.menu.models import blurred_target
from euclid_polish_lab.cli.menu.prompts import StopAction, ask, ask_vmax, parsed, report_failure
from euclid_polish_lab.cli.menu.psfs import ask_psf_folder
from euclid_polish_lab.cli.utils import print_success
from euclid_polish_lab.population.active_calibration import active_star
from euclid_polish_lab.sky.generation.cosmos_f814w_prior import CosmosTngPrior
from euclid_polish_lab.visualization.methods import (
    draw_clean_dirty_pair,
    draw_clean_image,
    draw_dirty_image,
)

#: Most records that a figure chooses from.
MOST_RECORDS = 9999
#: The forward model drops the pixels of a scene beyond a multiple of this.
_SIDE_MULTIPLE = 6
#: Seed of the choice of images to draw, so that repeated figures show the same ones.
_FIGURE_SEED = 42


# --- scenes ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _SceneRequest:
    """How many scenes of what size; ``sizes`` is by split."""

    sizes: dict[str, int]
    pixel_scale: float
    image_size: int


def generate() -> None:
    """Make starless scenes for every split and record what is in them."""
    catalog = ask("COSMOS2025 catalog FITS (default {}): ", Config.COSMOS2025_CATALOG_PATH)
    if not os.path.isfile(catalog):
        raise StopAction(f"COSMOS2025 catalog not found at {catalog}. "
                         "The pipeline requires the real Shuntov+ 2025 master catalog.")
    request = _ask_scenes()
    _show_scenes(request, catalog)
    if not confirm("\nGenerate clean multi-band sky data?", default=True).ask():
        return
    with report_failure("Generation"):
        galaxies = CosmosTngPrior(Config.COSMOS_POPULATION_PRIOR_PATH)
        stars = active_star()
        if stars is None:
            raise RuntimeError("activate the Euclid stellar calibration before generating fields")
        print(f"\nCOSMOS joint prior: {len(galaxies)} latent galaxies")
        simulator = SkySimulator(galaxies, SkySimulatorConfig(
            image_size=request.image_size, pixel_scale=request.pixel_scale, star_prior_payload=stars))
        os.makedirs(Config.RECORDS_DIR_V2, exist_ok=True)
        for split, n in request.sizes.items():
            if n > 0:
                _generate_split(simulator, split, n)
        print_success("Multi-band clean data generation completed!")


def _ask_scenes() -> _SceneRequest:
    held_out = Config.DEFAULT_NIMAGES // 5
    answers = [
        ask("Number of training images (default {}): ", Config.DEFAULT_NIMAGES),
        ask("Number of validation images (default {}): ", held_out),
        ask("Number of test images — held-out, for evals (default {}): ", held_out),
        ask("HR pixel scale in arcsec (default {}): ", Config.DEFAULT_PIXEL_SCALE),
        ask("HR image side in pixels (prefer a multiple of 6 to avoid edge trim; default {}): ", 252),
    ]
    problem = "Invalid input: values must be numbers"
    *sizes, pixel_scale, image_size = answers
    return _SceneRequest(
        sizes={split: parsed(int, n, problem) for split, n in zip(SPLITS, sizes, strict=True)},
        pixel_scale=parsed(float, pixel_scale, problem), image_size=parsed(int, image_size, problem))


def _show_scenes(request: _SceneRequest, catalog: str) -> None:
    side = request.image_size
    lost = side % _SIDE_MULTIPLE
    if lost:
        print(f"\nNote: image-size {side} is not divisible by {_SIDE_MULTIPLE}. "
              f"The forward model will use HR={side - lost}² (drops {lost} "
              f"pixel{'s' if lost != 1 else ''} on each axis at the trailing edge); "
              f"nearest no-trim sizes are {side - lost} or {side - lost + _SIDE_MULTIPLE}.")
    print("\nConfiguration (multi-band, v2 schema):")
    print(f"  Catalog:           {catalog}")
    print(f"  Training images:   {request.sizes['train']}")
    print(f"  Validation images: {request.sizes['validate']}")
    print(f"  Test images:       {request.sizes['test']}  (held-out, for evals)")
    print(f"  Pixel scale:       {request.pixel_scale} arcsec/pix (HR)")
    print(f"  Image size:        {side} x {side} (4 channels)")
    print(f"  Output (TFRecord): {Config.RECORDS_DIR_V2}/")
    for split in SPLITS:
        print(f"    {f'clean_{split}.tfrecord':<24} + sources_{split}.csv")
    print("    (starless scenes; each field's stars are recorded in its sources CSV for the forward step)")


def _generate_split(simulator: SkySimulator, split: str, n: int) -> None:
    seed = resolve_seed(None)
    rng = np.random.default_rng(seed)
    print(f"\nGenerating {split} set ({n} images)  [master_seed={seed}]...")
    # Scene after scene goes to disk: 6400 scenes of 510² pixels and 4 bands are 26 GB.
    with (open_writer(f"clean_{split}", records_dir=Config.RECORDS_DIR_V2) as writer,
          SourceCatalogWriter(sources_path(Config.RECORDS_DIR_V2, split)) as sources):
        for i in tqdm(range(n), desc=split):
            scene, drawn = simulator.simulate_field(rng)
            scene.index, scene.subset = i, split
            writer.write(scene, index=i)
            sources.add_field(i, drawn)
    print(f"  ✓ {writer.path}")


# --- observation -------------------------------------------------------------------------------------------

def convolve() -> None:
    """Observe the scenes of every split with their recorded stars.

    ``dirty_<split>`` gets the observation and ``hr_<split>`` the scene with its stars. The scenes
    themselves (``clean_<split>``) are only read. The files get no description, so training counts them as
    observed with every PSF cluster; scenes that keep galaxies for the test are therefore refused.
    """
    psf_sets = _ask_psf_sets()
    counts = _count_scenes()
    if not counts:
        raise StopAction(f"No clean v2 TFRecords found in {Config.RECORDS_DIR_V2}")
    for split in counts:
        _refuse_held_out_scenes(tfrecord_path(Config.RECORDS_DIR_V2, f"clean_{split}"))
    print(f"\nSource: {Config.RECORDS_DIR_V2}")
    for split, n in counts.items():
        print(f"  clean_{split}.tfrecord → hr_{split}.tfrecord + dirty_{split}.tfrecord ({n} images)")
    print("  Stars: each field's recorded stars (sources_<split>.csv) are re-injected; "
          "clean_ records are kept as they are")
    # The training recipe differs: it warps the PSF and blanks pixels at the DR1 rates.
    print("  Recipe 'legacy': one measured PSF per scene, the noise and detector artifacts of "
          "Euclid's mosaics, rectangles over saturated sources")
    print("  Output channels: LR=(VIS, Y_E, J_E, H_E) @ 0.10\"/pix; HR=(VIS, Y_E, J_E, H_E) @ 0.05\"/pix")
    if not confirm(f"\nRun forward model on {sum(counts.values())} images?", default=True).ask():
        return
    simulator = ObservationSimulator(psf_sets_by_band=psf_sets, config=observation_config("legacy"))
    for split, n in counts.items():
        _observe_split(simulator, split, n)


def _refuse_held_out_scenes(path: str) -> None:
    try:
        sources = recorded_test_sources(path)
    except MissingDescriptionError as error:
        raise StopAction(str(error)) from error
    if sources != SHARED:
        raise StopAction(f"{path} was made with test_sources={sources}, but this step observes with every "
                         "PSF cluster and cannot be used with it. Run scripts/run_pipeline.py "
                         f"--skip-generate --test-sources {sources} instead")


def _ask_psf_sets() -> dict:
    folder = ask_psf_folder()
    # The user sees which bands have a measured PSF before the question whether all of them must.
    print("\nPSF inventory:")
    for band, path in psf_inventory(psf_dir=folder).items():
        print(f"  {band}: {f'empirical ({path})' if path else 'no file'}")
    answer = ask("Require empirical PSF for every band? "
                 "(y/n, default {}; n uses a Gaussian where there is none): ", "y").lower()
    try:
        return load_all_band_psf_sets(psf_dir=folder, require_empirical=not answer.startswith("n"),
                                      target_pixel_scale=Config.DEFAULT_PIXEL_SCALE)
    except FileNotFoundError as error:
        raise StopAction(str(error)) from error


def _count_scenes() -> dict[str, int]:
    """The number of scenes of every split that has any file of them."""
    counts = {}
    for split in SPLITS:
        path = tfrecord_path(Config.RECORDS_DIR_V2, f"clean_{split}")
        if os.path.exists(path):
            counts[split] = sum(1 for _ in tf.data.TFRecordDataset(path))
        else:
            print(f"  ⚠️  Skipping {split}: {path} not found")
    return counts


def _observe_split(simulator: ObservationSimulator, split: str, n: int) -> None:
    folder = Config.RECORDS_DIR_V2
    seed = resolve_seed(None)
    rng = np.random.default_rng(seed)
    print(f"  forward {split}: master_seed={seed}")
    stars = recorded_stars(folder, split)
    if not stars:
        print(f"  ⚠️  {split}: no recorded stars in {sources_path(folder, split)} — the fields stay starless")
    written = skipped = 0
    scenes = tf.data.TFRecordDataset(tfrecord_path(folder, f"clean_{split}"))
    with (open_writer(f"hr_{split}", records_dir=folder) as hr_writer,
          open_writer(f"dirty_{split}", records_dir=folder) as lr_writer):
        for i, raw in enumerate(tqdm(scenes, total=n, desc=f"Forward {split}", unit="img")):
            try:
                lr, hr = observe_with_stars(simulator, deserialize_image(raw), stars.get(i), rng)
                # The position of the scene pairs the files of a split, also after a skipped one.
                hr_writer.write(hr, index=i)
                lr_writer.write(lr, index=i)
                written += 1
            except Exception as error:  # one bad scene does not end the run
                skipped += 1
                tqdm.write(f"  ✗ Skipping record (error: {error})")
    print(f"  ✓ {split}: {written} ok, {skipped} skipped → "
          f"hr_{split}.tfrecord (HR 4-ch) + dirty_{split}.tfrecord (LR 4-ch)")


# --- figures -----------------------------------------------------------------------------------------------

def visualize() -> None:
    """Draw a fixed choice of scenes, of observations, or of both side by side."""
    what = select("What to visualize:", choices=[
        {"name": "Clean (HR) images", "value": "clean"},
        {"name": "Dirty (LR) images", "value": "dirty"},
        {"name": "HR target + Dirty (LR) pairs", "value": "pair"},
    ]).ask()
    number = parsed(int, ask("Number of images to visualize (default {}): ", 5),
                    "Invalid input: number of images must be an integer")
    vmax = ask_vmax()
    if what is None:
        return
    if what == "pair":
        with report_failure("Visualization"):
            _draw_pairs(number, vmax)
        return
    paths = _record_files(what)
    if not paths:
        raise StopAction(f"No {what} TFRecords found in {Config.RECORDS_DIR_V2}")
    with report_failure("Visualization"):
        if what == "clean":
            _draw_images("clean", paths, number, vmax, Config.VIS_CLEAN_DIR, draw_clean_image)
        else:
            _draw_images("dirty", paths, number, vmax, Config.VIS_DIRTY_DIR, draw_dirty_image)


def _record_files(kind: str) -> list[str]:
    paths = [tfrecord_path(Config.RECORDS_DIR_V2, f"{kind}_{split}") for split in SPLITS]
    return [path for path in paths if os.path.exists(path)]


def _choose(n: int, number: int) -> np.ndarray:
    """Positions of at most ``number`` of ``n`` images."""
    return np.random.default_rng(_FIGURE_SEED).choice(n, min(number, n), replace=False)


def _draw_images(kind: str, paths: list[str], number: int, vmax: float | None, folder: str,
                 draw: Callable[..., object]) -> None:
    os.makedirs(folder, exist_ok=True)
    images = [image for path in paths for image in read_images(path, num_images=MOST_RECORDS)]
    chosen = [images[i] for i in _choose(len(images), number)]
    for image in chosen:
        draw(image.data, os.path.join(folder, f"{kind}_{image.index:04d}.png"), index=image.index, vmax=vmax)
    print_success(f"{len(chosen)} {kind} images → {folder}")


def _draw_pairs(number: int, vmax: float | None) -> None:
    """Draw VIS of targets and their observations."""
    folder = Config.VIS_DIRTY_DIR
    os.makedirs(folder, exist_ok=True)
    pairs = [pair for split in SPLITS for pair in _pairs(split)]
    if not pairs:
        raise StopAction(f"No matched hr/dirty pairs found in {Config.RECORDS_DIR_V2}")
    chosen = [pairs[i] for i in _choose(len(pairs), number)]
    for hr, lr in chosen:
        path = os.path.join(folder, f"pair_{hr.index:04d}.png")
        draw_clean_dirty_pair(hr.data[..., 0], lr.data[..., 0], path, index=hr.index, vmax=vmax)
    print_success(f"{len(chosen)} pair plots → {folder}")


def _pairs(split: str) -> list[tuple[Image, Image]]:
    """``(target, observation)`` of one split, paired by their index, which is unique only in a split."""
    hr_path, lr_path = (tfrecord_path(Config.RECORDS_DIR_V2, f"{kind}_{split}") for kind in ("hr", "dirty"))
    if not (os.path.exists(hr_path) and os.path.exists(lr_path)):
        return []
    observed = {image.index: image for image in read_images(lr_path, num_images=MOST_RECORDS)}
    return [(blurred_target(hr), observed[hr.index]) for hr in read_images(hr_path, num_images=MOST_RECORDS)
            if hr.index in observed]


__all__ = ["MOST_RECORDS", "convolve", "generate", "visualize"]
