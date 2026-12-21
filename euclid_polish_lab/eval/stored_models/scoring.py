"""Scoring universal models on the test fields: PSNR at every knee and power spectra in one pass."""

from __future__ import annotations

import contextlib
import os
import time
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NamedTuple, Protocol

import numpy as np

from euclid_polish.image import Image
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.instrument import EUCLID
from euclid_polish.settings import ContextThreadPool
from euclid_polish.training.inference import checkpoint_step, infer_checkpoint_learned_output_knee
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.knee_psnr import KNEE_GRID_E, integrated_psnr, knee_psnr, stretched_truth
from euclid_polish_lab.eval.model_spectra import SpectraAccumulator, field_sums
from euclid_polish_lab.eval.stored_models import (
    locations,
    model_details,
    model_specs,
    networks,
    score_store,
    training_time,
)
from euclid_polish_lab.io import atomic as atomic_files
from euclid_polish_lab.io import fasrc_cache

BAND_NAMES = EUCLID.band_names
#: Threads that score fields while the network runs the next one.
WORKERS = 6


class ProgressBar(Protocol):
    """What a score tells its caller while it runs."""

    def tick(self, done: int, total: int, label: str = "", /) -> None: ...


def universal_folders(base: str | None = None) -> dict[str, str]:
    """``{name: folder}`` of the registered universal models with a checkpoint here, by number."""
    folders = {os.path.basename(folder): folder
               for folder in ensemble_registry.universal_member_dirs(base or locations.ensemble_dir())
               if not ensemble_registry.listed_as_starless(folder)}
    return dict(sorted(folders.items(), key=lambda item: model_specs.model_number(item[0]) or -1))


def field_pairs(records_dir: str, wanted: Sequence[int]) -> Iterator[tuple[int, np.ndarray, Image]]:
    """``(index, LR array, HR record)`` of every wanted test field present in
    both ``dirty_test`` and ``hr_test`` (records are in index order), and a
    warning at the end that names the fields without a pair."""
    indices = sorted(set(wanted))
    if not indices:
        return
    last = indices[-1] + 1
    targets = iter(ImageSet.read(tfrecord_path(records_dir, "hr_test"), num_images=last))
    lrs = iter(ImageSet.read(tfrecord_path(records_dir, "dirty_test"), num_images=last))
    target, lr = next(targets, None), next(lrs, None)
    missing = []
    for index in indices:
        while target is not None and (target.index or 0) < index:
            target = next(targets, None)
        while lr is not None and (lr.index or 0) < index:
            lr = next(lrs, None)
        if target is not None and lr is not None and target.index == index and lr.index == index:
            yield index, np.asarray(lr.data, np.float32), target
        else:
            missing.append(index)
    if missing:
        named = ", ".join(map(str, missing[:10])) + (", …" if len(missing) > 10 else "")
        warnings.warn(f"{records_dir}: dirty_test and hr_test hold only {len(indices) - len(missing)} of the "
                      f"{len(indices)} test fields asked for (missing: {named}). The numbers are those "
                      "of the fields that are there; sync the test records again for all of them.",
                      stacklevel=2)


def field_truth(target_record: Image, fwhm: float) -> np.ndarray:
    """The truth of one field: the HR record blurred to the target PSF."""
    return np.asarray(blur_target_array(
        np.asarray(target_record.data, np.float32), fwhm,
        pixel_scale_arcsec=target_record.pixel_scale_arcsec), np.float32)


def field_curve(sr: np.ndarray, target_record: Image, fwhm: float) -> np.ndarray:
    """PSNR at every knee and band of one field, the stretched truth reused."""
    truth = field_truth(target_record, fwhm)
    return knee_psnr(sr, truth, truth_asinh=stretched_truth(truth))


def _field_measures(sr: np.ndarray, target_record: Image, fwhm: float) -> tuple[np.ndarray, dict]:
    """One field's PSNR curve (:func:`field_curve`) and spectra partial sums
    (:func:`~euclid_polish_lab.eval.model_spectra.field_sums`), one truth for both."""
    truth = field_truth(target_record, fwhm)
    return knee_psnr(sr, truth, truth_asinh=stretched_truth(truth)), field_sums(sr, truth)


class FieldMeasurements:
    """The PSNR curves and spectra of a model's outputs, measured on threads
    while the network runs the next field and collected in field order.
    ``pool`` is a :class:`~euclid_polish.settings.ContextThreadPool`, so that
    the measures run in the context of the caller."""

    def __init__(self, pool: ContextThreadPool, fwhm: float) -> None:
        self._pool = pool
        self._fwhm = fwhm
        self._pending: deque[tuple[int, Future]] = deque()
        self._curves: list[np.ndarray] = []
        self.fields: list[int] = []
        self.spectra = SpectraAccumulator()

    def add(self, index: int, sr: np.ndarray, target: Image) -> None:
        self._pending.append((index, self._pool.submit(_field_measures, sr, target, self._fwhm)))
        self._collect(keep=2 * WORKERS)

    def _collect(self, keep: int) -> None:
        while len(self._pending) > keep:
            index, future = self._pending.popleft()
            curve, sums = future.result()
            self._curves.append(curve)
            self.spectra.merge(sums)
            self.fields.append(index)

    def curves(self) -> np.ndarray:
        """The curves ``(F, K, C)`` of every field added, once all are measured."""
        self._collect(keep=0)
        if not self._curves:
            raise RuntimeError("none of the test fields is in both dirty_test and hr_test")
        return np.stack(self._curves)


class ModelScore(NamedTuple):
    """What scoring one network gives: its ``entry`` in the index, the ``curves`` ``(F, K, C)`` of the scored
    ``fields``, and the ``spectra`` record, measured on the same outputs and truths."""

    entry: dict[str, Any]
    curves: np.ndarray
    fields: list[int]
    spectra: dict[str, Any]


def score_model(cap: ProgressBar, label: str, identity: dict, records_dir: str, *,
                done: int, total: int) -> ModelScore:
    """Score the network of a checkpoint label (a milestone's too) on the test fields of ``identity``."""
    started = time.monotonic()
    folder = networks.network_folder(label)
    name = os.path.basename(folder)
    logged = training_time.train_time(folder)     # the training this checkpoint had
    logged_steps = logged["steps"] if logged["steps"] is not None else model_details.last_step(folder)
    network = networks.StoredNetwork(label, folder)
    fwhm = float(identity["target_psf_fwhm_arcsec"])
    n_wanted = len(identity["indices"])
    with ContextThreadPool(max_workers=WORKERS) as pool:
        measured = FieldMeasurements(pool, fwhm)
        for n, (index, lr, target) in enumerate(field_pairs(records_dir, identity["indices"])):
            measured.add(index, network.super_resolve(lr), target)
            cap.tick(done + n + 1, total, f"{name}: field {n + 1}/{n_wanted}")
        stack = measured.curves()
    integrated = integrated_psnr(stack.mean(axis=0))
    learned = infer_checkpoint_learned_output_knee(folder)
    entry = {"fingerprint": network.fingerprint,
             "integrated": np.round(integrated, 4).tolist(),
             "mean": round(float(np.mean(integrated)), 4),
             "n_fields": len(measured.fields),
             "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
             "seconds": round(time.monotonic() - started, 1),
             "learned_knees": ([round(float(q), 4) for q in learned]
                               if learned is not None else None),
             "served_step": checkpoint_step(folder),
             "scored_hours": logged["hours"], "scored_steps": logged_steps}
    record = {**measured.spectra.result(list(BAND_NAMES)), "name": name, "fingerprint": network.fingerprint,
              "identity": identity, "served_step": entry["served_step"],
              "computed_at": entry["scored_at"]}
    return ModelScore(entry, stack, measured.fields, record)


def save_curves(store: str | os.PathLike[str], name: str, fields: Sequence[int],
                curves: np.ndarray) -> None:
    path = os.path.join(store, f"{name}.npz")
    with atomic_files.temporary_sibling(path) as temporary:
        with open(temporary, "wb") as handle:
            np.savez(handle, fields=np.asarray(fields, np.int64),
                     knees=np.asarray(KNEE_GRID_E, np.float64),
                     curves=np.asarray(curves, np.float64))
        os.replace(temporary, path)


def _is_current(stored: dict | None, identity: dict, stored_identity: dict | None, folder: str) -> bool:
    """Whether a stored score or spectra record was made by the checkpoint now
    in ``folder``, on the fields, target and records of ``identity``."""
    return (bool(stored) and stored.get("fingerprint") == member_fingerprint(folder)
            and score_store.identity_matches(stored_identity, identity))


def _models_to_score(targets: dict[str, str], index: dict, identity: dict, *, force: bool,
                     spectra: bool) -> list[str]:
    """The models without a current score (or, with ``spectra``, without a
    current spectra record); all of them with ``force``."""
    def up_to_date(name: str, folder: str) -> bool:
        if not _is_current(index["models"].get(name), identity, index.get("identity"), folder):
            return False
        if not spectra:
            return True
        record = score_store.read_spectra(name)
        return _is_current(record, identity, (record or {}).get("identity"), folder)

    return [name for name, folder in targets.items() if force or not up_to_date(name, folder)]


def _chosen_targets(members: Iterable[str] | None) -> dict[str, str]:
    """``{name: folder}`` of the named universal models; of all of them for ``None``."""
    targets = universal_folders()
    if members is None:
        return targets
    wanted = list(dict.fromkeys(ensemble_registry.member_name(m) for m in members))
    unknown = [name for name in wanted if name not in targets]
    if unknown:
        raise RuntimeError("not a local universal model with a checkpoint: " + ", ".join(unknown))
    return {name: targets[name] for name in wanted}


def _write_json(path: str, value: dict) -> None:
    atomic_files.write_json(path, value, indent=2)


def _index_for(identity: dict, index: dict) -> dict:
    """``index`` when its scores hold for ``identity``, else a fresh one: other
    fields, records or target void every stored score."""
    if index.get("identity") == identity:
        return index
    store = score_store.scores_dir()
    for name in index["models"]:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(store, f"{name}.npz"))
    fresh = score_store.empty_index(identity)
    _write_json(os.path.join(store, score_store.INDEX_NAME), fresh)
    return fresh


@dataclass(frozen=True)
class ScoreReport:
    """What :func:`score_universal_models` did."""

    scored: list[str]
    reused: list[str]
    failed: dict[str, str]
    identity: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """``{scored, reused, failed: {name: error}, identity, spectra: [names
        whose spectra record was written]}``."""
        return {"scored": self.scored, "reused": self.reused, "failed": self.failed,
                "identity": self.identity, "spectra": list(self.scored)}


def score_universal_models(cap: ProgressBar, *, members: Iterable[str] | None = None, force: bool = False,
                           spectra: bool = False, log: Callable[[str], None]) -> ScoreReport:
    """Score universal models (``members``, or every one with a checkpoint here)
    on the test fields with the knee-integrated PSNR, into the score store;
    every model scored also gets its spectra record.

    A model whose entry is current (same checkpoint fingerprint, same
    identity) is reused unless ``force`` — or, with ``spectra``, unless its
    spectra record is missing or stale. Without local test records the call
    still succeeds when nothing needs scoring (scores are left as they are)
    and fails when something does."""
    targets = _chosen_targets(members)
    index = score_store.read_scores()
    identity = score_store.score_identity()
    if identity["records_fp"] is None:
        todo = _models_to_score(targets, index, identity, force=force, spectra=spectra)
        if todo:
            raise RuntimeError("the test records (dirty_test + hr_test) are not local — sync them on "
                               f"Synthetic › Records. ({len(todo)} model(s) need a score: {', '.join(todo)})")
        log("  • every universal model's score is current (test records not local)")
        return ScoreReport([], list(targets), {}, index.get("identity"))
    store = score_store.scores_dir()
    os.makedirs(store, exist_ok=True)
    index = _index_for(identity, index)
    todo = _models_to_score(targets, index, identity, force=force, spectra=spectra)
    records_dir = fasrc_cache.records_local_dir()
    reused = [name for name in targets if name not in todo]
    per_model = len(identity["indices"])
    total = max(1, len(todo) * per_model)
    scored: list[str] = []
    failed: dict[str, str] = {}
    for k, name in enumerate(todo):
        log(f"  • scoring {name} on {per_model} test fields")
        try:
            score = score_model(cap, ensemble_registry.member_label(name), identity, records_dir,
                                done=k * per_model, total=total)
        except Exception as exc:  # noqa: BLE001 — one model never voids the others
            failed[name] = f"{type(exc).__name__}: {exc}"
            log(f"  ! {name} not scored: {failed[name]}")
            continue
        entry, record = score.entry, score.spectra
        save_curves(store, name, score.fields, score.curves)
        index["models"][name] = entry
        _write_json(os.path.join(store, score_store.INDEX_NAME), index)
        _write_json(score_store.spectra_path(name), record)
        scored.append(name)
        log(f"  ✓ {name}: ∫PSNR {entry['mean']:.3f} dB "
            f"({' / '.join(f'{v:.2f}' for v in entry['integrated'])}) on "
            f"{entry['n_fields']} of {per_model} fields, {entry['seconds']:.0f} s"
            + ("" if record["available"] else f" (no spectra: {record['reason']})"))
    if failed and not scored and not reused:
        raise RuntimeError("no universal model could be scored: "
                           + "; ".join(f"{n}: {e}" for n, e in failed.items()))
    return ScoreReport(scored, reused, failed, identity)
