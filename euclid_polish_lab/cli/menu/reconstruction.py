"""Super-resolution with the production model: of records, of a file, or of a place on the sky."""

from __future__ import annotations

import os

import numpy as np
import tensorflow as tf
from questionary import select

from euclid_polish.config import Config
from euclid_polish.forward.record_sets.files import SPLITS
from euclid_polish.image import Image
from euclid_polish.image.tfio import read_images, tfrecord_path
from euclid_polish.visualization.reconstruction import plot_reconstruction
from euclid_polish_lab.cli.inference_ops import fetch_and_superresolve, reconstruct_and_render
from euclid_polish_lab.cli.menu.archive import ArchiveSession
from euclid_polish_lab.cli.menu.models import ask_models_folder, blurred_target, load_production
from euclid_polish_lab.cli.menu.prompts import StopAction, ask, ask_vmax, parsed, report_failure
from euclid_polish_lab.cli.menu.records import MOST_RECORDS
from euclid_polish_lab.cli.utils import print_success


def reconstruct() -> None:
    """Super-resolve observed records or a file."""
    source = select("Load LR image from:", choices=[
        {"name": "TFRecords (dirty images from the generated records)", "value": "tfrecord"},
        {"name": "File path (.npy LR cube in electrons)", "value": "file"},
    ]).ask()
    if source == "tfrecord":
        _reconstruct_records()
    elif source == "file":
        _reconstruct_file()
    else:
        raise StopAction("Cancelled")


# --- records -----------------------------------------------------------------------------------------------

def _reconstruct_records() -> None:
    """Super-resolve a random choice of one split."""
    records = Config.RECORDS_DIR_V2
    available = [{"name": f"dirty_{split}.tfrecord", "value": split} for split in SPLITS
                 if os.path.exists(tfrecord_path(records, f"dirty_{split}"))]
    if not available:
        raise StopAction(f"No dirty TFRecords found in {records}")
    split = select("Which dataset:", choices=available).ask()
    if split is None:
        raise StopAction("Cancelled")
    number = parsed(int, ask("Number of random images to reconstruct (default {}): ", 5), "Invalid number")
    path = tfrecord_path(records, f"dirty_{split}")
    images = read_images(path, num_images=MOST_RECORDS)
    if not images:
        raise StopAction(f"No images found in {path}")
    chosen = np.random.default_rng().choice(len(images), size=min(number, len(images)), replace=False)
    observed = [images[i] for i in chosen]
    targets = _targets_of(observed, tfrecord_path(records, f"hr_{split}"))
    models = ask_models_folder()
    with report_failure("Reconstruction"):
        folder = Config.VIS_RECONSTRUCTION_DIR
        saved = reconstruct_and_render(observed, load_production(models), folder, hr_images=targets)
        for figure in saved:
            print(f"  saved {figure}")
        print_success(f"{len(saved)} reconstructions saved to {folder}")


def _targets_of(observed: list[Image], path: str) -> list[Image] | None:
    """The targets of all ``observed`` fields; ``None`` unless the file holds every one."""
    if not os.path.exists(path):
        return None
    targets = {target.index: target for target in read_images(path, num_images=MOST_RECORDS)}
    if any(image.index not in targets for image in observed):
        return None
    return [blurred_target(targets[image.index]) for image in observed]


# --- a file ------------------------------------------------------------------------------------------------

def _reconstruct_file() -> None:
    """Super-resolve a saved cube, beside its truth if there is one."""
    path = input("Path to LR cube (.npy, (H, W, 4) electrons): ").strip()
    if not path or not os.path.exists(path):
        raise StopAction(f"File not found: {path}")
    if not path.endswith(".npy"):
        raise StopAction(f"Unsupported LR file {path}: expected a .npy cube in electrons")
    models = ask_models_folder()
    with report_failure("Reconstruction"):
        model = load_production(models)
        folder = Config.VIS_RECONSTRUCTION_DIR
        os.makedirs(folder, exist_ok=True)
        vmax = ask_vmax()
        truth = _read_truth(input("Path to HR ground truth (optional, press Enter to skip): ").strip())
        print("Running super-resolution...")
        cube = np.load(path).astype(np.float32)
        sr = model.super_resolve(cube)
        figure = os.path.join(folder, f"reconstruct_{os.path.basename(path).replace('.', '_')}.png")
        plot_reconstruction(cube[..., 0] if cube.ndim == 3 else cube, sr, hr_data=truth,
                            output_path=figure, vmax=vmax)
        print_success(f"Reconstruction saved to: {figure}")


def _read_truth(path: str) -> np.ndarray | None:
    """The truth in a ``.npy`` or a 16-bit ``.png`` file; ``None`` when there is nothing to compare with."""
    if not path:
        return None
    if not os.path.exists(path):
        print(f"  ⚠️  HR file not found, skipping: {path}")
        return None
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".png"):
        pixels = tf.image.decode_png(tf.io.read_file(path), dtype=tf.uint16).numpy().astype(np.float32)
        return pixels[..., 0] if pixels.ndim == 3 and pixels.shape[-1] == 1 else pixels
    print(f"  ⚠️  HR file is neither .npy nor .png, skipping: {path}")
    return None


# --- the sky -----------------------------------------------------------------------------------------------

def fetch(session: ArchiveSession) -> None:
    """Fetch a place on the sky from the archive and super-resolve it."""
    answers = [input("RA in degrees (ICRS): ").strip(), input("Dec in degrees (ICRS): ").strip(),
               ask("Cutout side in VIS pixels (default {}): ", 256)]
    models = ask_models_folder()
    problem = "Invalid input: RA/Dec must be floats, size must be an integer"
    ra, dec = (parsed(float, answer, problem) for answer in answers[:2])
    size = parsed(int, answers[2], problem)
    with report_failure("Fetch/super-resolve"):
        fits_path, png_path = fetch_and_superresolve(
            ra=ra, dec=dec, size=size, model=load_production(models),
            out_dir=os.path.join(Config.EUCLID_INFERENCE_DIR, "adhoc"), catalog=session.client())
        print_success(f"FITS: {fits_path}")
        print(f"  PNG:  {png_path}")


__all__ = ["fetch", "reconstruct"]
