"""Golden cases of ``plot_training_records``: the lines, labels and scales of every panel.

:data:`REFERENCE` is from before runs had a full loss and stays as it is; :data:`RELABELED` names the labels that
changed since. ``python -m tests.golden.make_log_plot_golden`` writes :data:`FULL_LOSS_REFERENCE`, which holds the
cases of runs with a full loss; do it only when a change is intended.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

from euclid_polish.training.validation import FULL_LOSS_COLUMNS
from euclid_polish_lab.training import log_plot

REFERENCE = Path(__file__).with_name("log_plot.json")
FULL_LOSS_REFERENCE = Path(__file__).with_name("log_plot_full_loss.json")
#: Text of a figure in :data:`REFERENCE` -> today's. The column ``combined_loss`` is the mean absolute error, and the
#: old words would now be taken for the full loss.
RELABELED = {
    "Training / validation loss": "Training loss / validation mean absolute error",
    "Validation loss": "Validation mean absolute error", "Validation loss (MA)": "Validation mean absolute error (MA)",
    "loss best so far": "error best so far", "loss baseline (bar to beat)": "error baseline (bar to beat)"}

_EUCLID = ("psnr_vis", "psnr_y_e", "psnr_j_e", "psnr_h_e")


def _records(n: int, columns: tuple[str, ...], *, baseline_at: int | None = None) -> list[dict[str, Any]]:
    """Rows of a run whose scores rise and fall again; every third row lacks the last column."""
    rows = []
    for i in range(n):
        wave = 1.0 + 0.1 * ((i * 7) % 5) - 0.02 * i
        row: dict[str, Any] = {"step": 100 * (i + 1), "psnr_stretched": 30.0 + wave}
        for k, column in enumerate(columns):
            row[column] = wave / (k + 1) if "loss" in column else 25.0 + k + wave
        if i % 3 == 2 and columns:
            row[columns[-1]] = None if i % 2 else ""
        rows.append(row)
    if baseline_at is not None:
        rows[baseline_at]["is_baseline"] = "1"
    return rows


CASES: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "psnr_alone": (_records(4, ()), {}),
    "one_band": (_records(4, ("psnr_vis", "loss")), {}),
    "all_panels": (_records(7, (*_EUCLID, "loss", "combined_loss"), baseline_at=3),
                   {"smooth_window": 3, "title_suffix": "\n(a run)"}),
    "other_bands": (_records(5, ("psnr_band_g", "psnr_band_r", "combined_loss"), baseline_at=0), {}),
    "full_loss": (_records(5, (*_EUCLID, "combined_loss", *FULL_LOSS_COLUMNS)), {}),
    "unreadable_cells": ([{**row, "loss": "n/a", "combined_loss": 0.5, "is_baseline": "1.0"}
                          for row in _records(2, ())], {"smooth_window": 5}),
}


def _line(line: Any) -> dict[str, Any]:
    x, y = (np.round(np.asarray(data, float), 6).tolist() for data in (line.get_xdata(), line.get_ydata()))
    return {"x": x, "y": y, "color": line.get_color(), "width": line.get_linewidth(), "style": line.get_linestyle(),
            "alpha": line.get_alpha(), "steps": line.get_drawstyle(), "label": line.get_label()}


def _axes(ax: Any) -> dict[str, Any]:
    legend = ax.get_legend()
    return {"title": ax.get_title(loc="left"), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
            "yscale": ax.get_yscale(), "legend": [text.get_text() for text in legend.get_texts()],
            "legend_size": legend.get_texts()[0].get_fontsize(), "legend_columns": legend._ncols,
            "lines": [_line(line) for line in ax.get_lines()]}


def run_case(name: str) -> dict[str, Any]:
    """Plot one case and describe the figure."""
    records, options = CASES[name]
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(plt, "close") as close:
        returned = log_plot.plot_training_records(records, str(Path(folder) / "new" / "log.png"), **options)
        files = sorted(path.name for path in (Path(folder) / "new").iterdir())
    figure = close.call_args.args[0]
    title = figure._suptitle.get_text()
    ratios = figure.axes[0].get_gridspec().get_height_ratios()
    seen = {"returned": returned, "files": files, "title": title, "size": figure.get_size_inches().tolist(),
            "ratios": ratios, "panels": [_axes(ax) for ax in figure.axes]}
    plt.close(figure)
    return json.loads(json.dumps(seen))


def relabeled(value: Any) -> Any:
    """A figure of :data:`REFERENCE` with today's labels."""
    if isinstance(value, dict):
        return {key: relabeled(item) for key, item in value.items()}
    if isinstance(value, list):
        return [relabeled(item) for item in value]
    return RELABELED.get(value, value) if isinstance(value, str) else value


def main() -> None:
    """Write the reference of the cases with a full loss."""
    old = json.loads(REFERENCE.read_text(encoding="utf-8"))
    text = ",\n".join(f"{json.dumps(name)}: {json.dumps(run_case(name), ensure_ascii=False)}"
                      for name in CASES if name not in old)
    FULL_LOSS_REFERENCE.write_text("{" + text + "}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
