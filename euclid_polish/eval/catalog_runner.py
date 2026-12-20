"""Run the SR model over a catalog of real targets — locally, in-process.

This is the catalog-evaluation loop behind the ``scripts/eval_catalog.py`` CLI;
the WebUI's grouped run (:mod:`euclid_polish.eval.grouped_runner`,
``/api/evaluation/run-grouped``) reuses its per-object pieces. It
fetches a 4-band Euclid cutout at every catalog (RA, Dec), runs the model,
writes per-object FITS (``SR.fits`` + ``original_stack.fits``) and a
``manifest.csv``. PNG rendering is left to the gallery (local, on demand).

Progress and logs are reported through plain callbacks so the same loop can
drive a WebUI job's progress bar / log panel or the CLI's stdout:

    run_catalog_eval(..., on_progress=cap.tick, log=cap.write)
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import traceback
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.ensemble_registry import default_ensemble_dir
from euclid_polish.eval import lens_catalog
from euclid_polish.eval.cutout_reconstruction import reconstruct_cutout_at
from euclid_polish.eval.eval_catalog import read_eval_catalog
from euclid_polish.eval.model_identity import (
    MODEL_FILE,
    current_eval_identity,
    difference,
    read_model_identity,
    remove_model_outputs,
    write_model_identity,
)
from euclid_polish.eval.production_model import ProductionModel, load_production_model
from euclid_polish.eval.progress import tqdm_progress

# Per-object metric keys (from reconstruct_cutout_at) + the manifest columns.
_METRIC_KEYS = ("lr_total_e", "sr_total_e", "flux_ratio_sr_over_lr")
MANIFEST_COLS = (
    ["id", "ra", "dec", "grade", "ok", "error", "out_subdir"]
    + list(_METRIC_KEYS)
    # metrics_version is blank for objects without a truth image.
    + ["psnr_lr_hr", "psnr_sr_hr", "metrics_version"]
)
_MANIFEST_COLS = MANIFEST_COLS
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")

#: Canonical evaluation stamp sizes (px). The LR cutout lives on the VIS grid;
#: SR and HR live on the 2× grid. Every eval object is center-cropped to these
#: (or dropped when smaller — see :func:`enforce_object_sizes`) so the gallery
#: and quantitative summaries see one coherent 53/106 geometry.
EVAL_LR_SIZE = 53
EVAL_HR_SIZE = 2 * EVAL_LR_SIZE   # 106


def _safe_id(obj_id: str) -> str:
    s = _SAFE_ID.sub("_", obj_id).strip("_")
    return s or "obj"


def object_output_dir(out_dir: str, obj_id: str) -> str:
    return os.path.join(out_dir, _safe_id(obj_id))


def base_manifest_row(obj, grade: str | None = None) -> dict[str, Any]:
    return {
        "id": obj["id"], "ra": obj["ra"], "dec": obj["dec"],
        "grade": grade if grade is not None else (obj.get("grade") or ""),
        "ok": False, "error": "", "out_subdir": _safe_id(obj["id"]),
        **dict.fromkeys(_METRIC_KEYS, ""),
    }


def can_reuse_eval_object(obj_dir: str, identity: Mapping[str, Any] | None = None,
                          cutout_size: int | None = None) -> bool:
    """Whether the folder of an object holds its LR and SR images.

    With ``identity``, the SR must also come from that model: an SR of another model, of an earlier
    checkpoint or of unknown origin has to be made again. With ``cutout_size`` [VIS px], the model must
    have seen a cutout of that side, as the ``CSIZE`` card of the SR tells: the borders of a cutout
    change the SR near them.
    """
    sr_path = os.path.join(obj_dir, "SR.fits")
    for path in (os.path.join(obj_dir, "original_stack.fits"), sr_path):
        if not (os.path.isfile(path) and os.path.getsize(path) > 0):
            return False
    if cutout_size is not None and fits.getheader(sr_path).get("CSIZE") != cutout_size:
        return False
    if identity is None:
        return True
    recorded = read_model_identity(obj_dir)
    return recorded is not None and difference(recorded, identity) is None


def _vis_plane(arr):
    data = np.asarray(arr)
    if data.ndim == 3:
        if data.shape[0] == Config.NUM_LR_CHANNELS:
            return data[0]
        if data.shape[-1] == Config.NUM_LR_CHANNELS:
            return data[..., 0]
        return data[0]
    return data


def reuse_catalog_object(obj, out_dir: str, *, grade: str | None = None,
                         from_cache: bool = True,
                         log: Callable[[str], None] | None = None
                         ) -> dict[str, Any]:
    """Build a manifest row from on-disk LR/SR FITS (the flux metrics).

    ``from_cache`` only affects the log wording: ``True`` (the default) means the
    FITS were already present from a prior run (a genuine cache hit — no download
    happened), ``False`` means they were just downloaded this run and we are only
    reading them back to compute the post-crop metrics. The wording matters
    because this is called in both branches and a "reusing" line after a fresh
    download otherwise reads as wasteful re-downloading.
    """
    emit = log or (lambda m: None)
    rec = base_manifest_row(obj, grade=grade)
    obj_dir = object_output_dir(out_dir, obj["id"])
    try:
        with fits.open(os.path.join(obj_dir, "original_stack.fits")) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            lr_vis = _vis_plane(primary.data)
        with fits.open(os.path.join(obj_dir, "SR.fits")) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            sr_vis = _vis_plane(primary.data)
        lr_sum = float(np.sum(lr_vis))
        sr_sum = float(np.sum(sr_vis))
        rec.update({
            "ok": True,
            "lr_total_e": lr_sum,
            "sr_total_e": sr_sum,
            "flux_ratio_sr_over_lr": (sr_sum / lr_sum) if lr_sum else "",
        })
        emit(f"  ↻ {obj['id']}: reusing existing LR/SR FITS (no download)"
             if from_cache else
             f"  ✓ {obj['id']}: metrics from freshly-downloaded FITS")
    except Exception as e:  # noqa: BLE001 — keep batch semantics
        rec["error"] = f"{type(e).__name__}: {e}"
        emit(f"  ! {obj['id']} cache unusable: {rec['error']}")
    return rec


def default_catalog_path() -> str:
    return os.path.join(Config.EVAL_CATALOG_DIR, "lens_catalog", "lenses.csv")


def crop_offsets(shape: Sequence[int], size: int) -> tuple[int, int]:
    """``(sy, sx)``: the first kept row / column of :func:`center_crop`."""
    h, w = int(shape[-2]), int(shape[-1])
    if h <= size and w <= size:
        return 0, 0
    return max(0, (h - size) // 2), max(0, (w - size) // 2)


def center_crop(arr, size: int, offsets: tuple[int, int] | None = None):
    """Center-crop the trailing two (spatial) axes of ``arr`` to ``size``×``size``.

    Works for 2-D planes and channel-first cubes ``(C, H, W)`` alike. Centering
    on the array's central pixel means an even source cropped to an even ``size``
    stays even, while ``size`` is otherwise honored exactly; the crop is a no-op
    when both spatial dims are already ≤ ``size``. ``offsets`` overrides the
    centre (``(sy, sx)`` of the first kept row / column).
    """
    a = np.asarray(arr)
    h, w = a.shape[-2], a.shape[-1]
    if h <= size and w <= size:
        return a
    sy, sx = offsets if offsets is not None else crop_offsets(a.shape, size)
    return a[..., sy:sy + size, sx:sx + size]


def _shift_crpix(header: fits.Header, sy: int, sx: int) -> fits.Header:
    """The WCS of a crop starting at row ``sy`` / column ``sx`` (FITS axis 1 =
    column): the reference pixel moves by the offset, the sky stays put."""
    out = header.copy()
    if sx and "CRPIX1" in out:
        out["CRPIX1"] = float(out["CRPIX1"]) - sx  # pyright: ignore[reportArgumentType] - loose card types
    if sy and "CRPIX2" in out:
        out["CRPIX2"] = float(out["CRPIX2"]) - sy  # pyright: ignore[reportArgumentType] - loose card types
    return out


#: The object FITS held at the canonical geometry: (file, side, required).
#: Everything but the LR stack lives on the 2× (SR) grid.
OBJECT_PLANES = (("original_stack.fits", EVAL_LR_SIZE, True),
                 ("SR.fits", EVAL_HR_SIZE, True),
                 ("HR.fits", EVAL_HR_SIZE, False),
                 ("BHR.fits", EVAL_HR_SIZE, False))


def enforce_object_sizes(obj_dir: str, *,
                         log: Callable[[str], None] | None = None) -> bool:
    """Crop an object's FITS to the canonical eval sizes; signal drop if smaller.

    ``original_stack.fits`` (LR / VIS grid) is held at ``EVAL_LR_SIZE``² and
    ``SR.fits`` / ``HR.fits`` / ``BHR.fits`` (2× grid) at ``EVAL_HR_SIZE``². Larger
    stamps are center-cropped down; a stamp smaller than its target in either
    spatial axis means the object can't be represented at the canonical geometry,
    so this returns ``False`` (the caller drops it) **without modifying any file**. ``HR.fits`` is optional
    (real A/B/C cutouts have no HR); the LR and SR planes are required. Returns
    ``True`` once every present plane met (or exceeded, and was cropped to) its
    target.

    The crops keep the sky under every pixel: each file's ``CRPIX1/2`` moves by
    its crop offset, and a 2×-grid plane that is exactly twice the LR stack is
    cut at twice the LR offset (not its own centre), so the SR stamp stays the
    LR stamp magnified ×2 — the LR WCS ×2 the viewer derives for it holds.
    """
    emit = log or (lambda m: None)
    tag = os.path.basename(obj_dir.rstrip(os.sep))

    # 1) Validate every plane's size before touching anything on disk.
    loaded = []
    for name, size, required in OBJECT_PLANES:
        path = os.path.join(obj_dir, name)
        if not os.path.isfile(path):
            if required:
                emit(f"  ✗ {tag}: missing {name} — dropping")
                return False
            continue
        with fits.open(path) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            data = np.asarray(primary.data)
            header = primary.header.copy()
        h, w = data.shape[-2], data.shape[-1]
        if h < size or w < size:
            emit(f"  ✗ {tag}: {name} {w}×{h} < {size}×{size} — dropping")
            return False
        loaded.append((path, name, size, data, header))

    # 2) Crop to the exact target (rewrite only when the shape actually changes).
    lr_shape = loaded[0][3].shape[-2:]
    lr_off = crop_offsets(lr_shape, EVAL_LR_SIZE)
    for path, name, size, data, header in loaded:
        if name == "original_stack.fits":
            offsets = lr_off
        elif (tuple(data.shape[-2:]) == (2 * lr_shape[0], 2 * lr_shape[1])
              and size == 2 * EVAL_LR_SIZE):
            offsets = (2 * lr_off[0], 2 * lr_off[1])      # nested in the LR crop
        else:
            offsets = crop_offsets(data.shape, size)
        cropped = center_crop(data, size, offsets)
        if cropped.shape != data.shape:
            fits.PrimaryHDU(np.ascontiguousarray(cropped),
                            header=_shift_crpix(header, *offsets)).writeto(
                path, overwrite=True, output_verify="silentfix")
            emit(f"  ✂ {tag}: {name} → {size}×{size}")
    return True


def seed_object_from_cache(source_dir: str, out_dir: str, obj_id: str,
                           identity: Mapping[str, Any] | None = None, cutout_size: int | None = None) -> bool:
    """Copy the LR and SR images of an object, with the record of their model, into ``out_dir``.

    A new run uses the objects of an earlier one in this way instead of making them again. Returns
    False without a copy if ``out_dir`` holds a reusable object or ``source_dir`` does not, as
    :func:`can_reuse_eval_object` tells from ``identity`` and ``cutout_size``.
    """
    src_dir = object_output_dir(source_dir, obj_id)
    dst_dir = object_output_dir(out_dir, obj_id)
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return False
    if (can_reuse_eval_object(dst_dir, identity, cutout_size)
            or not can_reuse_eval_object(src_dir, identity, cutout_size)):
        return False
    os.makedirs(dst_dir, exist_ok=True)
    remove_model_outputs(dst_dir)
    for name in ("original_stack.fits", "SR.fits", MODEL_FILE):
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
    return True


def write_manifest_upsert(
    manifest_path: str,
    rows: list[dict[str, Any]],
    fieldnames=MANIFEST_COLS,
    drop_ids: set[str] | None = None,
) -> None:
    """Write ``rows`` into a shared manifest, preserving unrelated objects.

    ``drop_ids`` removes those existing rows instead of preserving them —
    used to retire objects superseded by a regeneration (a plain upsert keys
    by id, so rows whose ids never recur would otherwise live forever).
    """
    existing: list[dict[str, Any]] = []
    if os.path.isfile(manifest_path):
        with open(manifest_path, newline="") as f:
            existing = list(csv.DictReader(f))
    if drop_ids:
        existing = [r for r in existing if str(r.get("id", "")) not in drop_ids]

    order: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in existing + rows:
        obj_id = str(row.get("id", ""))
        if not obj_id:
            continue
        if obj_id not in by_id:
            order.append(obj_id)
        merged = dict(by_id.get(obj_id, {}))
        merged.update(row)
        by_id[obj_id] = merged

    cols = list(fieldnames)
    for row in by_id.values():
        for key in row:
            if key not in cols:
                cols.append(key)

    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for obj_id in order:
            row = by_id[obj_id]
            writer.writerow({key: row.get(key, "") for key in cols})


def eval_catalog_object(model: ProductionModel, obj, out_dir: str, *, cutout_size: int,
                        asinh_scale: float | None, grade: str | None = None, render: bool = False,
                        log: Callable[[str], None] | None = None
                        ) -> dict[str, Any]:
    """Reconstruct one catalog object → write its FITS, return a manifest row.

    ``obj`` is an ``{id, ra, dec, grade}`` dict (from read_eval_catalog).
    ``grade`` overrides ``obj['grade']`` when given (used to tag the group).
    A failure is captured in the row's ``error`` (never raised) so one bad
    object can't kill a run.
    """
    emit = log or (lambda m: None)
    obj_id = obj["id"]
    obj_dir = object_output_dir(out_dir, obj_id)
    rec = base_manifest_row(obj, grade=grade)
    if can_reuse_eval_object(obj_dir, model.identity, cutout_size):
        enforce_object_sizes(obj_dir, log=emit)
        return reuse_catalog_object(obj, out_dir, grade=grade, log=emit)
    try:
        res = reconstruct_cutout_at(
            model, obj["ra"], obj["dec"], cutout_size, obj_dir,
            asinh_scale=asinh_scale, render=render)
        write_model_identity(obj_dir, model.identity)
        for k in _METRIC_KEYS:
            rec[k] = res["metrics"].get(k)
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 — one bad object must not kill the run
        rec["error"] = f"{type(e).__name__}: {e}"
        emit(f"  ! {obj_id} skipped: {rec['error']}")
        traceback.print_exc()
    return rec


def run_catalog_eval(
    *,
    out_dir: str,
    catalog_path: str | None = None,
    ensemble_dir: str | None = None,
    num_res_blocks: int | None = None,
    cutout_size: int = 256,
    grade: str | None = None,
    max_n: int | None = None,
    asinh_scale: float | None = None,
    render: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
    log: Callable[[str], None] | None = None,
    model: ProductionModel | None = None,
) -> dict[str, Any]:
    """Evaluate the model over a catalog into ``out_dir``; return a summary.

    ``catalog_path=None`` uses the default lens catalog and auto-fetches it from
    Zenodo if it's missing; an explicit path that's missing raises. ``on_progress``
    is called ``(done, total, label)`` per object, ``log`` with human lines.
    """
    def _emit(msg: str) -> None:
        (log or print)(msg)

    if on_progress is None:                     # local/CLI run → visible bar
        on_progress = tqdm_progress("catalog")

    def _tick(done: int, total: int, label: str = "") -> None:
        if on_progress is not None:
            on_progress(done, total, label)

    ensemble_dir = ensemble_dir or default_ensemble_dir()
    catalog = catalog_path or default_catalog_path()

    if not os.path.isfile(catalog):
        if catalog_path:
            raise FileNotFoundError(f"catalog not found: {catalog}")
        _emit(f"catalog {catalog} not found — fetching from Zenodo…")
        lens_catalog.fetch(catalog)

    rows = read_eval_catalog(catalog, grade=grade, max_n=(max_n or None))
    n = len(rows)
    _emit(f"catalog {catalog}: {n} object(s)"
          + (f" (grade {grade})" if grade else ""))
    if n == 0:
        _emit("nothing to evaluate")
        return {"out_dir": out_dir, "n": 0, "n_ok": 0, "n_skip": 0,
                "manifest": None}

    os.makedirs(out_dir, exist_ok=True)
    identity = model.identity if model is not None else current_eval_identity(ensemble_dir)

    def _reusable(obj_id: str) -> bool:
        return (identity is not None
                and can_reuse_eval_object(object_output_dir(out_dir, obj_id), identity, cutout_size))

    needs_model = any(not _reusable(row["id"]) for row in rows)
    if needs_model and model is None:
        model = load_production_model(ensemble_dir, num_res_blocks, log=_emit)
    elif not needs_model:
        _emit("all catalog outputs already present — reusing cached FITS")

    manifest_path = os.path.join(out_dir, "manifest.csv")
    n_ok = n_skip = 0
    out_rows: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        _tick(i, n, f"{row['id']} ({i + 1}/{n})")
        _emit(f"[{i + 1}/{n}] {row['id']}  ra={row['ra']:.5f} "
              f"dec={row['dec']:.5f}")
        if model is None:                       # every object is current
            enforce_object_sizes(object_output_dir(out_dir, row["id"]), log=_emit)
            rec = reuse_catalog_object(row, out_dir, log=_emit)
        else:
            rec = eval_catalog_object(
                model, row, out_dir, cutout_size=cutout_size,
                asinh_scale=asinh_scale, render=render, log=_emit)
        n_ok, n_skip = (n_ok + 1, n_skip) if rec["ok"] else (n_ok, n_skip + 1)
        out_rows.append(rec)
        write_manifest_upsert(manifest_path, out_rows, _MANIFEST_COLS)

    _tick(n, n, "done")
    _emit(f"\n✓ done: {n_ok} ok, {n_skip} skipped → {manifest_path}")
    return {"out_dir": out_dir, "n": n, "n_ok": n_ok, "n_skip": n_skip,
            "manifest": manifest_path}
