"""The evaluation of synthetic stamps, where the truth is known.

Stamps are cut around one lens (``syn-lens``) or one galaxy (``syn-gal``) of a held-out synthetic field and
compared to the cutouts of real objects. The run reads the records of the ``test`` split (``validate`` in
datasets without one) and the catalog of its sources, ``sources_<split>.csv``.
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.eval.catalog_runner import EVAL_HR_SIZE, EVAL_LR_SIZE, enforce_object_sizes
from euclid_polish.eval.grids import METRICS_VERSION, lr_on_sr_grid
from euclid_polish.eval.production_model import ProductionModel, load_production_model
from euclid_polish.eval.progress import tqdm_progress
from euclid_polish.eval.subsets import EVAL_SUBSET, EVAL_SUBSET_FALLBACK, eval_subset
from euclid_polish.eval.synthetic_stamps import PlannedStamp, StampCubes, cut_stamp, plan_stamps, write_stamp
from euclid_polish.image import Image
from euclid_polish.image.tfio import read_images, tfrecord_path
from euclid_polish.io.fasrc_cache import records_local_dir
from euclid_polish.sky.generation.source_catalog import read_sources
from euclid_polish.training.target_blur import blur_target_array

Log = Callable[[str], None]


@dataclass(frozen=True)
class SyntheticFields:
    """The fields that have an LR image, a truth and a source catalog, by record index."""

    lr: Mapping[int, Image]
    hr: Mapping[int, Image]
    sources: Mapping[int, Sequence[dict[str, Any]]]

    @property
    def size(self) -> int:
        """int : Side of a field in HR pixels."""
        return int(next(iter(self.hr.values())).data.shape[0])


def default_records_dir() -> str | None:
    """The local folder with the records of the evaluation split, or None."""
    for folder in (Config.RECORDS_DIR_V2, records_local_dir()):
        if folder and any(os.path.isfile(tfrecord_path(folder, f"dirty_{split}"))
                          for split in (EVAL_SUBSET, EVAL_SUBSET_FALLBACK)):
            return folder
    return None


def _psnr(a: np.ndarray, b: np.ndarray) -> float | None:
    """PSNR in dB over the common region, with the peak of the configuration; None without one.

    The manifests of all evaluations hold this PSNR, with its 1e-9 in the RMSE that keeps equal images finite.
    :func:`euclid_polish.image.metrics.psnr` gives ``inf`` for them.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    if h == 0 or w == 0:
        return None
    rmse = float(np.sqrt(np.mean((a[:h, :w] - b[:h, :w]) ** 2)) + 1e-9)
    return float(20.0 * np.log10(float(Config.PSNR_PEAK_E) / rmse))


def _read_by_index(records_dir: str, name: str, num_fields: int) -> dict[int, Image]:
    images = read_images(tfrecord_path(records_dir, name), num_images=num_fields)
    return {image.index: image for image in images if image.index is not None}


def _read_fields(records_dir: str, split: str, num_fields: int, log: Log) -> SyntheticFields | None:
    """Read the first fields of a split; None, with a log line that says why, if none is complete."""
    sources = read_sources(os.path.join(records_dir, f"sources_{split}.csv"))
    if not sources:
        log(f"source catalog not found (sources_{split}.csv) — regenerate the "
            f"{split} set with metadata; skipping syn-lens/syn-gal.")
        return None
    lr = _read_by_index(records_dir, f"dirty_{split}", num_fields)
    hr = _read_by_index(records_dir, f"hr_{split}", num_fields)
    if not hr:
        log(f"no HR {split} records read.")
        return None
    complete = sorted(set(lr) & set(hr) & set(sources))
    if not complete:
        log(f"no {split} fields with matching LR/HR + source catalog.")
        return None
    return SyntheticFields(lr={i: lr[i] for i in complete}, hr={i: hr[i] for i in complete},
                           sources={i: sources[i] for i in complete})


def _reconstruct(model: ProductionModel, fields: SyntheticFields, index: int) -> StampCubes:
    """The cubes of a whole field with its SR."""
    hr = fields.hr[index]
    lr = np.asarray(fields.lr[index].data, dtype=np.float32)
    return StampCubes(lr=lr, sr=model.super_resolve(lr), truth=np.asarray(hr.data, dtype=np.float32),
                      target=blur_target_array(hr.data, Config.TARGET_PSF_FWHM_ARCSEC,
                                               pixel_scale_arcsec=hr.pixel_scale_arcsec))


def _scores(cubes: StampCubes) -> dict[str, Any]:
    """The manifest columns that measure the VIS plane of a stamp."""
    lr, target = cubes.lr[..., 0], cubes.target[..., 0]
    sr = cubes.sr[..., 0] if cubes.sr.ndim == 3 else cubes.sr
    lr_total, sr_total = float(np.sum(lr)), float(np.sum(sr))
    return {"lr_total_e": lr_total, "sr_total_e": sr_total,
            "flux_ratio_sr_over_lr": (sr_total / lr_total) if lr_total else "",
            "psnr_lr_hr": _psnr(lr_on_sr_grid(lr, Config.DEFAULT_REBIN_FACTOR), target),
            "psnr_sr_hr": _psnr(sr, target)}


def _manifest_row(stamp: PlannedStamp) -> dict[str, Any]:
    return {"id": stamp.id, "ra": "", "dec": "", "grade": stamp.grade,
            "ok": False, "error": "", "out_subdir": stamp.id,
            "lr_total_e": "", "sr_total_e": "", "flux_ratio_sr_over_lr": "",
            "psnr_lr_hr": "", "psnr_sr_hr": "", "metrics_version": METRICS_VERSION}


def _evaluate_stamp(out_dir: str, stamp: PlannedStamp, field: StampCubes, model: ProductionModel, *,
                    stamp_size: int, asinh_scale: float, log: Log) -> dict[str, Any]:
    """Cut, write and score one stamp. A stamp below the size of the evaluation is removed again."""
    obj_dir = os.path.join(out_dir, stamp.id)
    cubes = cut_stamp(stamp.center, stamp_size, field)
    write_stamp(obj_dir, stamp, cubes, model.identity, asinh_scale=asinh_scale)
    if enforce_object_sizes(obj_dir, log=log):
        return {"ok": True, **_scores(cubes)}
    shutil.rmtree(obj_dir, ignore_errors=True)
    error = f"stamp below {EVAL_LR_SIZE}×{EVAL_LR_SIZE} LR / {EVAL_HR_SIZE}×{EVAL_HR_SIZE} SR/HR"
    log(f"  ! {stamp.id} dropped: {error}")
    return {"error": error}


def _plan(records_dir: str | None, n: int, stamp_size: int, seed: int,
          log: Log) -> tuple[SyntheticFields | None, list[PlannedStamp]]:
    """Read the fields and choose the stamps; an empty plan has been explained in the log."""
    folder = records_dir or default_records_dir()
    if folder is None:
        raise FileNotFoundError(
            f"eval records not found (dirty_{EVAL_SUBSET}.tfrecord, else "
            f"dirty_{EVAL_SUBSET_FALLBACK}.tfrecord). Sync them in Synthetic › "
            "Records (Sync from FASRC…), or set Config.RECORDS_DIR_V2.")
    fields = _read_fields(folder, eval_subset(folder), max(n * 12, 60), log)
    if fields is None:
        return None, []
    plan = plan_stamps(fields.sources, n, field=fields.size, m=stamp_size, seed=seed, log=log)
    if not plan:
        log("no fittable sources found in the window.")
    return fields, plan


def run_synthetic_eval(
    out_dir: str, n: int, *,
    model: ProductionModel | None = None,
    records_dir: str | None = None,
    ensemble_dir: str | None = None,
    num_res_blocks: int | None = None,
    asinh_scale: float | None = None,
    stamp_m: int = EVAL_HR_SIZE,
    seed: int = 0,
    on_progress: Callable[[int, int, str], None] | None = None,
    log: Log | None = None,
) -> dict[str, Any]:
    """Write up to ``n`` stamps around lenses and ``n`` around galaxies into ``out_dir``.

    Each stamp has a folder with its LR, SR and truth, and the truth at the resolution of the training
    target. Without a source catalog the run logs it and returns no rows.

    Parameters
    ----------
    out_dir : str
    n : int
        Number of stamps per group.
    model : ProductionModel, optional
        Default: the production model of the registry in ``ensemble_dir``.
    records_dir : str, optional
        Default: :func:`default_records_dir`.
    ensemble_dir, num_res_blocks : optional
        Passed to :func:`~euclid_polish.eval.production_model.load_production_model`.
    asinh_scale : float, optional
        Knee for the pictures of the stamps, in electrons.
    stamp_m : int
        Side of a stamp in HR pixels. An odd size is rounded up.
    seed : int
        Seed of the order of the fields.
    on_progress : callable, optional
        Called with the number of finished stamps, their total and a label. Default: a bar.
    log : callable, optional
        Receives the log lines. Default: print.

    Returns
    -------
    dict
        ``rows`` of the manifest, ``n_ok``, ``n_skip`` and the number of good stamps per group, ``groups``.
    """
    emit: Log = log or print
    progress = on_progress or tqdm_progress("synthetic")
    stamp_size = int(stamp_m) + int(stamp_m) % 2
    fields, plan = _plan(records_dir, n, stamp_size, seed, emit)
    if fields is None or not plan:
        return {"rows": [], "n_ok": 0, "n_skip": 0, "groups": {}}
    network = model or load_production_model(ensemble_dir, num_res_blocks, log=emit)
    scale = float(asinh_scale or Config.STRETCH_SCALE_E)

    rows: list[dict[str, Any]] = []
    cubes: StampCubes | None = None
    in_memory: int | None = None
    for done, stamp in enumerate(plan):
        progress(done, len(plan), f"{stamp.grade} idx {stamp.field}")
        row = _manifest_row(stamp)
        try:
            if cubes is None or stamp.field != in_memory:
                cubes, in_memory = _reconstruct(network, fields, stamp.field), stamp.field
                emit(f"  field {stamp.field}: inference")
            row.update(_evaluate_stamp(out_dir, stamp, cubes, network, stamp_size=stamp_size,
                                       asinh_scale=scale, log=emit))
        except Exception as e:  # noqa: BLE001 - one bad field must not stop the run
            row["error"] = f"{type(e).__name__}: {e}"
            emit(f"  ! {stamp.id} skipped: {row['error']}")
        rows.append(row)
    groups = Counter(row["grade"] for row in rows if row["ok"])
    n_ok = groups.total()
    return {"rows": rows, "n_ok": n_ok, "n_skip": len(rows) - n_ok, "groups": dict(groups)}
