"""One evaluation of real lenses, real galaxies and synthetic stamps with a shared manifest.

The ``grade`` column of ``manifest.csv`` is the group of an object: the lens grades ``A``, ``B`` and ``C``,
``gal`` for real galaxies, ``syn-lens`` and ``syn-gal`` for synthetic stamps. Only synthetic stamps have a
truth. The groups have equal sizes: for ``n`` lenses per grade the run takes ``3 n`` real galaxies and
``3 n`` stamps of each synthetic group.
"""
from __future__ import annotations

import csv
import os
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from euclid_polish.ensemble_registry import default_ensemble_dir
from euclid_polish.eval import catalog_runner, galaxy_catalog, lens_catalog, synthetic_runner
from euclid_polish.eval.catalog_runner import EVAL_HR_SIZE, EVAL_LR_SIZE
from euclid_polish.eval.eval_catalog import read_eval_catalog
from euclid_polish.eval.model_identity import current_eval_identity
from euclid_polish.eval.production_model import ProductionModel, load_production_model
from euclid_polish.eval.progress import tqdm_progress

#: Columns of the manifest. Only synthetic stamps fill the PSNR columns.
GROUPED_COLS = [
    "id", "ra", "dec", "grade", "ok", "error", "out_subdir",
    "lr_total_e", "sr_total_e", "flux_ratio_sr_over_lr",
    "psnr_lr_hr", "psnr_sr_hr",
]
LENS_GRADES = ("A", "B", "C")
#: Size of the other groups in units of the lenses per grade.
CLASS_MULT = len(LENS_GRADES)
#: VIS pixels added to the size of a download. The cutout service can return one pixel less than requested,
#: and a cutout below :data:`~euclid_polish.eval.catalog_runner.EVAL_LR_SIZE` is dropped.
DOWNLOAD_PAD = 2

Log = Callable[[str], None]
Progress = Callable[[int, int, str], None]


@dataclass(frozen=True)
class _Target:
    """A real object of the run and its group."""

    grade: str
    row: dict[str, Any]


@dataclass(frozen=True)
class _Folders:
    """Where a run writes its objects and where it may find finished ones.

    Attributes
    ----------
    out : str
    earlier_run : str or None
        Folder of another run.
    download_size : int
        Side of the cutouts of this run, VIS pixels.
    """

    out: str
    earlier_run: str | None
    download_size: int

    def of(self, obj_id: str) -> str:
        """The folder of an object in this run."""
        return catalog_runner.object_output_dir(self.out, obj_id)

    def has_current(self, obj_id: str, identity: Any) -> bool:
        """Whether this run or the earlier one holds the SR that the model ``identity`` would make."""
        return identity is not None and any(
            catalog_runner.can_reuse_eval_object(
                catalog_runner.object_output_dir(folder, obj_id), identity, self.download_size)
            for folder in (self.out, self.earlier_run) if folder)


def retire_stale_synthetic(out_dir: str, manifest_path: str, new_rows: list[dict[str, Any]],
                           log: Log) -> set[str]:
    """Delete the synthetic stamps of an earlier run that this run replaces.

    The id of a stamp depends on the choice of sources, so a new run can leave the stamps of the last one
    in the manifest. The old stamps of a group go only if the new run made at least one stamp of that group.

    Returns
    -------
    set of str
        Ids of the deleted stamps. Their rows are still in the manifest.
    """
    new = [row for row in new_rows if row.get("ok")]
    if not new or not os.path.isfile(manifest_path):
        return set()
    new_ids = {str(row.get("id", "")) for row in new}
    new_grades = {str(row.get("grade", "")) for row in new}
    with open(manifest_path, newline="") as handle:
        existing = list(csv.DictReader(handle))
    stale: set[str] = set()
    for row in existing:
        obj_id = str(row.get("id", ""))
        if obj_id and obj_id not in new_ids and row.get("grade") in new_grades:
            stale.add(obj_id)
            shutil.rmtree(os.path.join(out_dir, row.get("out_subdir") or obj_id), ignore_errors=True)
    if stale:
        log(f"retired {len(stale)} superseded synthetic stamp(s) from a previous run")
    return stale


def _galaxy_plan(log: Log, max_n: int | None = None) -> list[dict[str, Any]]:
    """The real galaxies of the local catalog, at most ``max_n``.

    The run never queries the archive. Without a catalog the list is empty and the log says how to make one.
    """
    catalog = galaxy_catalog.default_out_csv()
    if not os.path.isfile(catalog):
        log(f"real galaxies: no cached catalog at {catalog} — run the "
            "Query-galaxies step (Euclid archive login) first")
        return []
    rows = read_eval_catalog(catalog, max_n=max_n)
    if rows:
        log(f"real galaxies: {len(rows)} cached from {catalog}"
            + (f" (capped at {max_n})" if max_n is not None else ""))
    else:
        log(f"real galaxies: cached catalog empty ({catalog})")
    return rows


def _lens_plan(catalog_path: str | None, grades: Sequence[str], n: int, log: Log) -> list[_Target]:
    """The first ``n`` lenses of each grade. The default catalog is downloaded if it is missing."""
    if not grades:
        return []
    catalog = catalog_path or catalog_runner.default_catalog_path()
    if not os.path.isfile(catalog):
        if catalog_path:
            raise FileNotFoundError(f"catalog not found: {catalog}")
        log(f"catalog {catalog} not found — fetching from Zenodo…")
        lens_catalog.fetch(catalog)
    targets: list[_Target] = []
    for grade in grades:
        rows = read_eval_catalog(catalog, grade=grade, max_n=n)
        log(f"grade {grade}: {len(rows)} lens(es)")
        targets.extend(_Target(grade, row) for row in rows)
    return targets


def _evaluate_target(target: _Target, folders: _Folders, identity: Any, model: ProductionModel | None, *,
                     asinh_scale: float | None, log: Log) -> dict[str, Any]:
    """The manifest row of one real object, downloaded only if no current SR is on disk."""
    obj, grade = target.row, target.grade
    obj_dir = folders.of(obj["id"])
    if folders.earlier_run:
        catalog_runner.seed_object_from_cache(folders.earlier_run, folders.out, obj["id"], identity,
                                              folders.download_size)
    from_cache = identity is not None and catalog_runner.can_reuse_eval_object(
        obj_dir, identity, folders.download_size)
    error = ""
    if from_cache:
        log(f"  • {obj['id']}: already present locally — skipping download")
    elif model is None:
        raise RuntimeError(f"{obj['id']} has no current SR and no model is loaded")
    else:
        made = catalog_runner.eval_catalog_object(
            model, obj, folders.out, cutout_size=folders.download_size, asinh_scale=asinh_scale,
            grade=grade, log=log)
        if not made.get("ok"):
            error = made.get("error") or "not evaluated"
    if not error:
        if catalog_runner.enforce_object_sizes(obj_dir, log=log):
            # The metrics describe the cropped stamp, which is the one that the console shows.
            return {**catalog_runner.reuse_catalog_object(obj, folders.out, grade=grade,
                                                          from_cache=from_cache, log=log),
                    "psnr_lr_hr": "", "psnr_sr_hr": ""}
        shutil.rmtree(obj_dir, ignore_errors=True)
        error = f"stamp below {EVAL_LR_SIZE}×{EVAL_LR_SIZE} LR / {EVAL_HR_SIZE}×{EVAL_HR_SIZE} SR"
    return {**catalog_runner.base_manifest_row(obj, grade=grade), "error": error,
            "psnr_lr_hr": "", "psnr_sr_hr": ""}


def _evaluate_synthetic(out_dir: str, manifest_path: str, n: int, *, model: ProductionModel | None,
                        ensemble_dir: str, num_res_blocks: int | None, asinh_scale: float | None,
                        stamp_m: int, seed: int, on_progress: Progress,
                        log: Log) -> tuple[list[dict[str, Any]], set[str]]:
    """The rows of the synthetic stamps and the ids of the stamps that they replace.

    A failure is logged and gives no rows, so that the real objects keep their results.
    """
    log("synthetic subgroups (syn-lens / syn-gal)…")
    try:
        rows = synthetic_runner.run_synthetic_eval(
            out_dir, n, model=model, ensemble_dir=ensemble_dir, num_res_blocks=num_res_blocks,
            asinh_scale=asinh_scale, stamp_m=stamp_m, seed=seed, on_progress=on_progress, log=log)["rows"]
        return rows, retire_stale_synthetic(out_dir, manifest_path, rows, log)
    except Exception as e:  # noqa: BLE001 - the real objects keep their results
        log(f"synthetic subgroups skipped: {type(e).__name__}: {e}")
        return [], set()


def run_grouped_analysis(
    out_dir: str, n: int, *,
    cutout_size: int = EVAL_LR_SIZE,
    catalog_path: str | None = None,
    ensemble_dir: str | None = None,
    num_res_blocks: int | None = None,
    asinh_scale: float | None = None,
    stamp_m: int = EVAL_HR_SIZE,
    seed: int = 0,
    grades: Sequence[str] = LENS_GRADES,
    include_synthetic: bool = True,
    include_galaxies: bool = True,
    lens_source_dir: str | None = None,
    on_progress: Progress | None = None,
    log: Log | None = None,
    model: ProductionModel | None = None,
) -> dict[str, Any]:
    """Evaluate all groups into ``out_dir`` and write one manifest.

    Every object ends at the same size, ``EVAL_LR_SIZE`` LR pixels and ``EVAL_HR_SIZE`` SR pixels: larger
    stamps are cropped around their center and smaller ones are dropped. An object whose SR is on disk is
    not downloaded again if the same model made it from a cutout of the same size.

    Parameters
    ----------
    out_dir : str
    n : int
        Lenses per grade.
    cutout_size : int
        Side of a download in VIS pixels, at least a little more than ``EVAL_LR_SIZE``.
    catalog_path : str, optional
        Lens catalog. The default one is downloaded if it is missing.
    ensemble_dir, num_res_blocks : optional
        Passed to :func:`~euclid_polish.eval.production_model.load_production_model`.
    asinh_scale : float, optional
        Knee for the pictures, in electrons.
    stamp_m : int
        Side of a synthetic stamp in HR pixels.
    seed : int
        Seed of the choice of the synthetic fields.
    grades : sequence of str
    include_synthetic, include_galaxies : bool
    lens_source_dir : str, optional
        Folder of another run. Its objects that this run would make again are copied instead.
    on_progress, log : callable, optional
        Default: a bar and print.
    model : ProductionModel, optional
        Default: the production model of the registry, loaded only if an object needs it.
    """
    emit: Log = log or print
    progress = on_progress or tqdm_progress("grouped")
    ensemble_dir = ensemble_dir or default_ensemble_dir()
    targets = _lens_plan(catalog_path, grades, n, emit)
    if include_galaxies:
        targets += [_Target("gal", row) for row in _galaxy_plan(emit, max_n=CLASS_MULT * n)]
    total = len(targets) + (2 * CLASS_MULT * n if include_synthetic else 0)
    if total == 0:
        emit("nothing to evaluate")
        return {"out_dir": out_dir, "n": 0, "manifest": None}

    folders = _Folders(out_dir, lens_source_dir, download_size=max(cutout_size, EVAL_LR_SIZE + DOWNLOAD_PAD))
    identity = model.identity if model is not None else current_eval_identity(ensemble_dir)
    if all(folders.has_current(target.row["id"], identity) for target in targets):
        if targets:
            emit("A/B/C lens outputs already present — reusing cached FITS")
    elif model is None:
        model = load_production_model(ensemble_dir, num_res_blocks, log=emit)
    os.makedirs(out_dir, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    for target in targets:
        label = f"{target.grade}: {target.row['id']}"
        progress(len(all_rows), total, label)
        all_rows.append(_evaluate_target(
            target, folders, identity, model, asinh_scale=asinh_scale, log=emit))
        progress(len(all_rows), total, label)

    manifest_path = os.path.join(out_dir, "manifest.csv")
    replaced: set[str] = set()
    if include_synthetic:
        n_real = len(targets)
        stamps, replaced = _evaluate_synthetic(
            out_dir, manifest_path, CLASS_MULT * n, model=model, ensemble_dir=ensemble_dir,
            num_res_blocks=num_res_blocks, asinh_scale=asinh_scale, stamp_m=stamp_m, seed=seed,
            on_progress=lambda done, n_stamps, label: progress(n_real + done, n_real + n_stamps, label),
            log=emit)
        all_rows += stamps
    catalog_runner.write_manifest_upsert(manifest_path, all_rows, GROUPED_COLS, drop_ids=replaced)

    progress(total, total, "done")
    groups = Counter(row["grade"] for row in all_rows if row.get("ok"))
    emit(f"\n✓ grouped analysis: {groups.total()}/{len(all_rows)} ok → {manifest_path}")
    return {"out_dir": out_dir, "n": len(all_rows), "n_ok": groups.total(),
            "manifest": manifest_path, "groups": dict(groups)}
