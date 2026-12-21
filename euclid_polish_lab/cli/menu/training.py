"""Training a model, scoring the production model, and what is known of the trained ones."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import tensorflow as tf
from questionary import confirm
from tqdm import tqdm

from euclid_polish.config import Config
from euclid_polish.image.tfio import read_images, tfrecord_path
from euclid_polish.training.settings import setting_default
from euclid_polish_lab.cli.inference_ops import evaluate_production_sr
from euclid_polish_lab.cli.menu.models import (
    ask_models_folder,
    blurred_target,
    load_production,
    model_folders,
)
from euclid_polish_lab.cli.menu.prompts import StopAction, ask, parsed, report_failure
from euclid_polish_lab.cli.utils import print_success
from euclid_polish_lab.ensemble import evaluate_member_on_records
from euclid_polish_lab.ensemble_registry import default_ensemble_dir, next_member_names
from euclid_polish_lab.eval.subsets import eval_subset
from euclid_polish_lab.training.log_plot import default_log_path, plot_training_log

#: The script that trains every model, here and on the cluster, so a model is named, seeded and recorded in
#: the same way wherever it is trained.
TRAIN_SCRIPT = Path(__file__).parents[3] / "scripts" / "train_ensemble.py"


# --- training ----------------------------------------------------------------------------------------------

def train() -> None:
    """Train one new model on the observed records. The registry lists it once it has a checkpoint."""
    depth = ask("Number of residual blocks (default {}): ", setting_default("num_res_blocks"))
    models = ask_models_folder()
    answers = [depth, ask("Training steps (default {}): ", setting_default("steps")),
               ask("Batch size (default {}): ", setting_default("batch_size")),
               ask("Evaluate every N steps (default {}): ", setting_default("evaluate_every"))]
    num_res_blocks, steps, batch_size, evaluate_every = (
        parsed(int, answer, "Invalid input: all values must be integers") for answer in answers)

    records = Config.RECORDS_DIR_V2
    missing = [name for name in ("dirty_train", "hr_train")
               if not os.path.exists(tfrecord_path(records, name))]
    if missing:
        raise StopAction(f"Training data not found in {records} ({', '.join(missing)})\n"
                         "  Run multi-band clean sky generation and HR→LR forward first.")
    name = next_member_names(models, 1)[0]
    print("\nConfiguration:")
    print(f"  New model: {name}")
    print(f"  Residual blocks: {num_res_blocks}")
    print(f"  Training steps: {steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Evaluate every: {evaluate_every} steps")
    print(f"  Records: {records}")
    print(f"  Models directory: {models}")
    print(f"  Input channels: {Config.NUM_LR_CHANNELS} ({', '.join(Config.LR_INPUT_BAND_NAMES)})")
    print(f"  Output channels: {Config.NUM_HR_CHANNELS} ({', '.join(Config.HR_TARGET_BAND_NAMES)})")
    if not confirm("\nStart training?", default=True).ask():
        return
    print("\n⚠️  Training will run until interrupted (Ctrl+C) or completion")
    _run_training(name, models, records, [
        "--steps", str(steps), "--batch-size", str(batch_size), "--evaluate-every", str(evaluate_every),
        "--num-res-blocks", str(num_res_blocks)])


def _run_training(name: str, models: str, records: str, options: list[str]) -> None:
    command = [sys.executable, "-u", str(TRAIN_SCRIPT), "--mode", "add", "--count", "1",
               "--member-names", name, "--base-dir", models, "--records-dir", records, *options]
    with report_failure("Training"):
        try:
            print("\nStarting training...")
            status = subprocess.run(command, check=False).returncode
            if status != 0:
                raise StopAction(f"Training failed: train_ensemble.py exited with status {status}")
            _show_score(name, os.path.join(models, name), records)
            print_success(f"Training completed! The registry lists {name}.")
        except KeyboardInterrupt:
            print("\n\n⚠️  Training interrupted by user")


def _show_score(name: str, model_folder: str, records: str) -> None:
    try:
        metrics = evaluate_member_on_records(model_folder, records)
        psnr = float(metrics["psnr_stretched"])
    except Exception as error:  # the model is trained, whether it could be scored or not
        print(f"\n⚠️  Post-training evaluation of {name} failed: {error}")
        return
    print(f"\nFinal metrics ({metrics['subset']} set, {name}, {metrics['n_scored']} fields):\n"
          f"  PSNR (stretched, loss-aligned): {psnr:.3f} dB")


# --- scores and checkpoints --------------------------------------------------------------------------------

def evaluate() -> None:
    """Score the production model on the test set, or on the validation set without one."""
    models = ask_models_folder()
    problem = "Invalid input: the number of fields must be a positive integer"
    number = parsed(int, ask("Number of fields to evaluate (default {}): ", Config.DEFAULT_VALIDATE_IMAGES),
                    problem)
    if number <= 0:
        raise StopAction(problem)
    records = Config.RECORDS_DIR_V2
    split = eval_subset(records)
    lr_path, hr_path = (tfrecord_path(records, f"{kind}_{split}") for kind in ("dirty", "hr"))
    if not (os.path.exists(lr_path) and os.path.exists(hr_path)):
        raise StopAction(f"No {split} data (dirty_{split} + hr_{split}) found in {records}")
    with report_failure("Evaluation"):
        model = load_production(models)
        observed = read_images(lr_path, num_images=number)
        targets = [blurred_target(target) for target in read_images(hr_path, num_images=number)]
        print(f"Evaluating on {split} set...")
        with tqdm(total=len(observed), desc=f"Evaluate {split}", unit="field") as bar:
            def advance(done: int, total: int) -> None:
                bar.update(1)
            metrics = evaluate_production_sr(model, observed, targets, on_progress=advance)
        print_success(f"{split} set metrics ({model.label}, {metrics['n_scored']} fields):\n"
                      f"  PSNR (stretched, loss-aligned): {metrics['psnr_stretched']:.3f} dB\n"
                      f"  PSNR (raw e⁻):                 {metrics['psnr_raw']:.3f} dB")


def inspect() -> None:
    """List the checkpoints of every model in the registry."""
    models = ask_models_folder()
    folders = model_folders(models)
    if not folders:
        raise StopAction(f"No models in {models}")
    print(f"\nModels in {models}:\n")
    for folder in folders:
        state = tf.train.get_checkpoint_state(folder)
        count = len(state.all_model_checkpoint_paths) if state else 0
        latest = tf.train.latest_checkpoint(folder)
        print(f"  {os.path.basename(folder)}: {count} checkpoint(s), "
              + (f"latest {os.path.basename(latest)}" if latest else "no checkpoint"))
    print(f"\n  Total: {len(folders)} model(s)")


def plot_log() -> None:
    """Draw the loss and the PSNR of every evaluation of one training."""
    models = default_ensemble_dir()
    newest = (model_folders(models) or [models])[-1]
    log_path = default_log_path(ask("Model directory (default {}): ", newest))
    if not os.path.exists(log_path):
        raise StopAction(f"No training log at {log_path}\n"
                         "  (Logs are written automatically by the trainer at each evaluation.)")
    answer = ask("Smoothing window in evaluations (default {} = none): ", 0)
    try:
        smooth_window = int(answer)
    except ValueError:
        print("  ⚠️  Invalid window, using 0")
        smooth_window = 0
    os.makedirs(Config.VIS_DIR, exist_ok=True)
    path = os.path.join(Config.VIS_DIR, "training_log.png")
    with report_failure("Plot"):
        n, last_step = plot_training_log(log_path, path, smooth_window=smooth_window)
        print_success(f"Plotted {n} evaluations (last step: {last_step})")
        print(f"  Saved: {path}")


__all__ = ["TRAIN_SCRIPT", "evaluate", "inspect", "plot_log", "train"]
