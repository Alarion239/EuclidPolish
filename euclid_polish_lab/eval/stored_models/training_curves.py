"""The validation history of the models from their training logs."""

from __future__ import annotations

import os
from collections.abc import Iterable

from euclid_polish.io import tolerant
from euclid_polish.observability.training_log import TrainingLog, is_baseline
from euclid_polish.training.full_loss import FullLossParts
from euclid_polish.training.inference import infer_checkpoint_num_res_blocks
from euclid_polish.training.kinds import POLISH, loss_for
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations, model_details
from euclid_polish_lab.training import log_plot

#: Band → training-log column of its validation PSNR.
BAND_LOG_COLUMNS = {"VIS": "psnr_vis", "Y_E": "psnr_y_e",
                    "J_E": "psnr_j_e", "H_E": "psnr_h_e"}


def series_from_records(records: Iterable[dict]) -> dict | None:
    """One model's rollback-deduped validation history from training-log
    rows (or ``metric`` events, which carry the same columns): joint and
    per-band PSNR, the mean absolute error of the validation (``loss_series``),
    the training loss, the full loss that decides the best checkpoint and its
    parts (empty for a run that selects by PSNR), the gradient norm
    (mean and max) and the wall time per 1000 steps, each ``[[step, value],
    …]``. ``None`` when there is neither a PSNR nor a loss to draw."""
    recs = log_plot.dedupe_latest_per_step([r for r in records if not is_baseline(r)])

    def col(key: str) -> list[list[float]]:
        # 5 significant digits: plenty for a chart, ~40 % less JSON.
        out = []
        for r in recs:
            v = tolerant.finite(r.get(key))
            if v is not None and r.get("step") is not None:
                out.append([int(r["step"]), float(f"{v:.5g}")])
        return out

    step_time = []
    previous = None
    for r in recs:
        step, dur = r.get("step"), tolerant.finite(r.get("duration_s"))
        if step is not None and dur is not None and dur > 0:
            span = int(step) - (previous if previous is not None else 0)
            if span > 0:
                step_time.append([int(step), float(f"{dur * 1000.0 / span:.4g}")])
        if step is not None:
            previous = int(step)
    series = {
        "psnr": col("psnr_stretched"),
        "band_psnr": {band: col(key) for band, key in BAND_LOG_COLUMNS.items()},
        "loss_series": col("combined_loss"),
        "full_loss": col("full_loss"),
        "full_loss_parts": {part: col(f"full_loss_{part}") for part in FullLossParts._fields},
        "train_loss": col("loss"),
        "gnorm": col("gnorm_avg"),
        "gnorm_max": col("gnorm_max"),
        "step_time": step_time,
    }
    if not (series["psnr"] or series["loss_series"]):
        return None
    return series


def training_series(member_dir: str) -> dict | None:
    """One model's rollback-deduped validation history from its training log
    (:func:`series_from_records`), ``None`` without a log."""
    path = os.path.join(member_dir, TrainingLog.FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        recs = log_plot.read_training_log(path)
    except (FileNotFoundError, ValueError):
        return None
    return series_from_records(recs)


def local_training_curves() -> list[dict]:
    """The training series of every registered network with a checkpoint on this
    machine (an archived network's folder can linger on disk; it never shows).

    Each entry: ``{name, label, starless, psnr, band_psnr{VIS,Y_E,J_E,H_E},
    loss_series, full_loss, full_loss_parts{accuracy,nonneg,isotropy,
    equivariance,real_grid}, train_loss, gnorm, gnorm_max, step_time}`` — every series
    ``[[step, value], …]``; ``step_time`` is seconds per 1000 steps — plus the facets the chart colors by:
    ``loss_norm`` (the reconstruction loss ``l1``/``l2``/…), ``blocks``,
    ``asinh_knee``, ``asinh_knees``, ``output_knee``, ``learned_output_knee``,
    ``knee_loss`` and ``target_steps``."""
    out = []
    for folder in locations.registered_folders():
        series = training_series(folder)
        if series is None:
            continue
        name = os.path.basename(folder)
        origin, _problem = model_details.listed_origin(folder)
        out.append({
            "name": name,
            "label": ensemble_registry.member_label(name),
            **series,
            "loss_norm": origin.get("loss_norm") or loss_for(POLISH, None),
            "blocks": infer_checkpoint_num_res_blocks(folder),
            "asinh_knee": origin.get("asinh_knee"),
            "asinh_knees": origin.get("asinh_knees"),
            "output_knee": origin.get("output_knee"),
            "learned_output_knee": bool(origin.get("learned_output_knee")),
            "knee_loss": origin.get("knee_loss"),
            "target_steps": tolerant.as_int(origin.get("target_steps")),
            "starless": bool(origin.get("starless", False)),
        })
    return out
