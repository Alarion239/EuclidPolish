"""Visualize the training-time validation log written by ``Trainer.train``."""

import csv
import json
import os
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from euclid_polish.observability.training_log import TrainingLog, is_baseline
from euclid_polish.training.validation import (
    FULL_LOSS_COLUMNS,
    OTHER_BAND_PSNR_PREFIX,
    PER_BAND_PSNR_COLUMNS,
    REAL_GRID_COLUMN,
)

_NUMERIC_LOG_COLS = {
    "step", "wall_time",
    "loss",
    "psnr_stretched", "psnr_raw",
    # Per-band validation PSNRs (psnr_vis / psnr_y_e / psnr_j_e /
    # psnr_h_e) — monitoring only.
    *PER_BAND_PSNR_COLUMNS,
    "gnorm_avg", "gnorm_max", "clip_norm", "duration_s",
    "combined_loss",
    *FULL_LOSS_COLUMNS, REAL_GRID_COLUMN,
}

# Wavelength-ordered display colors for the per-band panel: VIS (optical)
# renders blue, the NISP bands shade toward red with wavelength.
_BAND_PLOT_COLORS = {
    "psnr_vis": "tab:blue",
    "psnr_y_e": "tab:olive",
    "psnr_j_e": "tab:orange",
    "psnr_h_e": "tab:red",
}


def read_training_log(log_path: str) -> list[dict]:
    """Read the trainer's validation-history log and return records as dicts.

    Auto-detects:
      * CSV (header row + N rows of numeric values), which the trainer writes, and
      * ``training_log.jsonl`` (one JSON object per line), which some stored runs have.
    """
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Training log not found: {log_path}")
    with open(log_path) as fh:
        first_meaningful = ""
        for ln in fh:
            if ln.strip():
                first_meaningful = ln
                break
        fh.seek(0)
        if first_meaningful.startswith("step,"):
            reader = csv.DictReader(fh)
            records = []
            for raw in reader:
                rec = {}
                for k, v in raw.items():
                    if v is None or v == "":
                        continue
                    if k in _NUMERIC_LOG_COLS or k.startswith("psnr_"):
                        try:
                            rec[k] = float(v)
                            if k == "step":
                                rec[k] = int(rec[k])
                        except (TypeError, ValueError):
                            rec[k] = v
                    else:
                        rec[k] = v
                records.append(rec)
        else:
            # JSONL. A line that is not complete is skipped.
            records = []
            for ln in fh:
                ln = ln.strip()
                if not ln or not ln.startswith("{"):
                    continue
                try:
                    records.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
    if not records:
        raise ValueError(f"Training log is empty: {log_path}")
    return records


@dataclass(frozen=True)
class _Band:
    """One band of the per-band panel: its column in the log, its name and its color."""

    column: str
    label: str
    color: str


def _series(records: list[dict], column: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the steps and the values of the records that have a number in ``column``."""
    steps: list[int] = []
    values: list[float] = []
    for record in records:
        value = record.get(column)
        if value is None or value == "":
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
        steps.append(int(record["step"]))
    return np.array(steps), np.array(values)


def _baseline(records: list[dict], column: str) -> float | None:
    """Return the score to beat of the last resumed run, None if no run was resumed."""
    rows = [record for record in records if is_baseline(record)]
    _, values = _series(rows[-1:], column)
    return float(values[0]) if values.size else None


def _logged_bands(records: list[dict]) -> list[_Band]:
    """Return the bands with a PSNR. The log of another instrument has one column per band of its own."""
    logged = dict.fromkeys(key for record in records for key in record)
    columns = [column for column in PER_BAND_PSNR_COLUMNS if column in logged] or [
        key for key in logged if key.startswith(OTHER_BAND_PSNR_PREFIX)]
    bands = []
    for i, column in enumerate(columns):
        if not _series(records, column)[0].size:
            continue
        label = (column.removeprefix("psnr_").upper() if column in PER_BAND_PSNR_COLUMNS
                 else column.removeprefix(OTHER_BAND_PSNR_PREFIX))
        bands.append(_Band(column, label, _BAND_PLOT_COLORS.get(column, f"C{i}")))
    return bands


def _plot_smoothed(ax: Axes, x: np.ndarray, y: np.ndarray, window: int, *, color: str, width: float,
                   label: str) -> None:
    """Draw the moving average over ``window`` validations, if there are that many."""
    if window > 1 and y.size >= window:
        average = np.convolve(y, np.ones(window) / window, mode="valid")
        ax.plot(x[window - 1:], average, color=color, lw=width, label=label)


def _plot_full_loss(ax: Axes, records: list[dict]) -> None:
    """Draw the full loss of every validation, its parts and the lowest one so far, at which a checkpoint is
    saved."""
    for i, column in enumerate((*FULL_LOSS_COLUMNS, REAL_GRID_COLUMN)):
        steps, loss = _series(records, column)
        if not steps.size:
            continue
        if i == 0:
            ax.plot(steps, np.minimum.accumulate(loss), color="black", lw=1.2, ls="--",
                    drawstyle="steps-post", label="best so far (save threshold)")
            ax.plot(steps, loss, color="tab:red", lw=1.6, label="Full loss")
        else:
            ax.plot(steps, loss, color=f"C{i - 1}", lw=1.2, label=column.removeprefix("full_loss_"))
    ax.set_yscale("log")
    ax.set_ylabel("Full loss  ·  lower better (log)")
    ax.legend(loc="best", framealpha=0.9, fontsize=9)
    ax.set_title("Full loss of the validation at the final weights (drives checkpoint selection)", fontsize=9,
                 loc="left")


def _plot_psnr(ax: Axes, records: list[dict], window: int, *, selects: bool) -> None:
    """Draw the PSNR of every validation and the best one so far. If the PSNR ``selects``, a checkpoint is
    saved there."""
    steps = np.array([record["step"] for record in records])
    psnr = np.array([record["psnr_stretched"] for record in records])
    ax.plot(steps, psnr, color="tab:red", lw=1.6, alpha=0.9, label="Validation PSNR")
    ax.plot(steps, np.maximum.accumulate(psnr), color="black", lw=1.2, ls="--", drawstyle="steps-post",
            label="best so far (save threshold)" if selects else "best so far")
    _plot_smoothed(ax, steps, psnr, window, color="tab:red", width=2.6, label="Validation PSNR (MA)")
    ax.set_ylabel("PSNR (dB)  ·  higher better")
    baseline = _baseline(records, "psnr_stretched")
    if baseline is not None:
        ax.axhline(baseline, color="tab:red", lw=1.0, ls=":", alpha=0.7, label="Baseline (prev ckpt)")
    ax.legend(loc="best", framealpha=0.9, fontsize=9)
    ax.set_title(f"Validation PSNR ({'drives checkpoint selection' if selects else 'monitoring only'})",
                 fontsize=9, loc="left")


def _plot_bands(ax: Axes, records: list[dict], bands: list[_Band], window: int, *, selects: bool) -> None:
    """Draw the PSNR of every band, to see whether VIS and the noisier NISP bands improve by themselves."""
    for band in bands:
        steps, psnr = _series(records, band.column)
        ax.plot(steps, psnr, color=band.color, lw=1.4, alpha=0.9, label=f"{band.label} PSNR")
        _plot_smoothed(ax, steps, psnr, window, color=band.color, width=2.4, label=f"{band.label} PSNR (MA)")
        baseline = _baseline(records, band.column)
        if baseline is not None:
            ax.axhline(baseline, color=band.color, lw=1.0, ls=":", alpha=0.6)
    ax.set_ylabel("PSNR (dB)  ·  per band")
    ax.legend(loc="best", framealpha=0.9, fontsize=8, ncol=2)
    metric = "joint PSNR" if selects else "full loss"
    ax.set_title(f"Per-band validation PSNR (monitoring only — save-best uses the {metric})", fontsize=9,
                 loc="left")


def _plot_losses(ax: Axes, records: list[dict], window: int) -> None:
    """Draw the training loss, and the mean absolute error of the validation with the lowest one so far."""
    steps, loss = _series(records, "loss")
    if steps.size:
        ax.plot(steps, loss, color="tab:red", lw=1.6, alpha=0.9, label="Training loss")
        _plot_smoothed(ax, steps, loss, window, color="tab:red", width=2.6, label="Training loss (MA)")
    steps, loss = _series(records, "combined_loss")
    if steps.size:
        ax.plot(steps, loss, color="tab:orange", lw=1.5, label="Validation mean absolute error")
        ax.plot(steps, np.minimum.accumulate(loss), color="darkorange", lw=1.2, ls="--",
                drawstyle="steps-post", label="error best so far")
        _plot_smoothed(ax, steps, loss, window, color="tab:orange", width=2.6,
                       label="Validation mean absolute error (MA)")
        baseline = _baseline(records, "combined_loss")
        if baseline is not None:
            ax.axhline(baseline, color="chocolate", lw=1.3, ls=":", alpha=0.85,
                       label="error baseline (bar to beat)")
    ax.set_yscale("log")
    ax.set_ylabel("Loss  ·  lower better (log)")
    ax.legend(loc="best", framealpha=0.9, fontsize=9)
    ax.set_title("Training loss / validation mean absolute error", fontsize=9, loc="left")


def _make_panels(height_ratios: list[int]) -> tuple[Figure, list[Axes]]:
    """Return a figure with one panel per ratio, above each other with the same steps."""
    n = len(height_ratios)
    if n == 1:
        figure, ax = plt.subplots(figsize=(11, 6))
        return figure, [ax]
    figure, axes = plt.subplots(n, 1, figsize=(11, 3 * n), sharex=True,
                                gridspec_kw={"height_ratios": height_ratios, "hspace": 0.12})
    return figure, list(axes)


def plot_training_records(
    records: list[dict],
    output_path: str,
    smooth_window: int = 0,
    title_suffix: str = "",
) -> tuple[int, int]:
    """Plot the validations of a run: the full loss, the PSNR, the PSNR of every band and the losses, if they
    are logged.

    Parameters
    ----------
    records : list of dict
        Rows of the log, as :func:`read_training_log` returns them.
    output_path : str
        Image file to write. Its folder is made if needed.
    smooth_window : int
        Also draw the moving average over this many validations. 0 or 1: no average.
    title_suffix : str

    Returns
    -------
    (int, int)
        Number of records and the last step.
    """
    if not records:
        raise ValueError("plot_training_records: records is empty")
    by_psnr = not _series(records, FULL_LOSS_COLUMNS[0])[0].size
    panels: list[tuple[int, Callable[[Axes], None]]] = [
        (3, lambda ax: _plot_psnr(ax, records, smooth_window, selects=by_psnr))]
    if not by_psnr:
        panels.insert(0, (3, lambda ax: _plot_full_loss(ax, records)))
    bands = _logged_bands(records)
    # The PSNR of a single band is the joint one, which has a panel already.
    if len(bands) >= 2:
        panels.append((2, lambda ax: _plot_bands(ax, records, bands, smooth_window, selects=by_psnr)))
    if any(_series(records, column)[0].size for column in ("loss", "combined_loss")):
        panels.append((2, lambda ax: _plot_losses(ax, records, smooth_window)))

    figure, axes = _make_panels([ratio for ratio, _ in panels])
    for ax, (_, draw) in zip(axes, panels, strict=True):
        draw(ax)
    axes[-1].set_xlabel("Step")
    last_step = int(records[-1]["step"])
    figure.suptitle(f"Validation metrics — {len(records)} evals, last step {last_step}{title_suffix}",
                    fontsize=11)
    figure.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return len(records), last_step


def plot_training_log(
    log_path: str,
    output_path: str,
    smooth_window: int = 0,
) -> tuple[int, int]:
    """Read a training log and plot it with :func:`plot_training_records`."""
    records = read_training_log(log_path)
    return plot_training_records(
        records, output_path, smooth_window=smooth_window,
        title_suffix=f"\n({log_path})",
    )


def default_log_path(checkpoint_dir: str) -> str:
    """Convention for where the trainer writes its log."""
    return os.path.join(checkpoint_dir, TrainingLog.FILENAME)


def dedupe_latest_per_step(records: list[dict]) -> list[dict]:
    """Keep the LAST-logged record per step, sorted by step.

    Rollbacks rewind the step counter and re-log earlier steps; taking the last
    write per step keeps the value from the *final* pass through it and discards
    the rolled-back ones, so the curve is monotonic in step (no backward jumps).
    """
    by_step: dict[int, dict] = {}
    for rec in records:
        s = rec.get("step")
        if s is None:
            continue
        by_step[int(s)] = rec          # append order is chronological → last wins
    return [by_step[s] for s in sorted(by_step)]
