"""How long a model trained and how far, from its training log."""

from __future__ import annotations

import csv
import io
import os
import threading
import zipfile
from collections.abc import Iterable
from datetime import UTC, datetime

from euclid_polish.io import tolerant
from euclid_polish.training.trainer import TRAINING_LOG_FILENAME

_TRAIN_TIME_LOCK = threading.Lock()
_TRAIN_TIME_CACHE: dict[tuple[str, int, int], dict] = {}
_TRAIN_TIME_CACHE_MAX = 512


def _wall_iso(value: float | None) -> str | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value), UTC).isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return None


def _train_time_from_rows(rows: Iterable[dict]) -> dict:
    """:func:`train_time` of parsed ``training_log.csv`` rows."""
    seconds = 0.0
    n_rows = rollback = 0
    top: int | None = None
    walls: list[float] = []
    for row in rows:
        if tolerant.truthy(row.get("is_baseline")):
            continue                     # a resume marker: no training in it
        step = tolerant.as_int(row.get("step"))
        if step is None:
            continue
        n_rows += 1
        if top is not None and step <= top:
            rollback += 1                # re-trains a window after a rollback
        top = step if top is None else max(top, step)
        duration = tolerant.finite(row.get("duration_s"))
        if duration is not None and duration >= 0:
            seconds += duration
        wall = tolerant.finite(row.get("wall_time"))
        if wall is not None:
            walls.append(wall)
    return {"hours": round(seconds / 3600.0, 4) if n_rows else None,
            "steps": top, "rows": n_rows, "rollback_rows": rollback,
            "first_wall": _wall_iso(min(walls)) if walls else None,
            "last_wall": _wall_iso(max(walls)) if walls else None}


def _empty_train_time() -> dict:
    return {"hours": None, "steps": None, "rows": 0, "rollback_rows": 0,
            "first_wall": None, "last_wall": None}


def _read_log_text(path: str) -> str | None:
    """The ``training_log.csv`` text of a model's folder or of an archived
    model's tracking zip (stored at the zip's root); ``None`` without one."""
    if path.endswith(".zip") and os.path.isfile(path):
        try:
            with zipfile.ZipFile(path) as zf:
                return zf.read(TRAINING_LOG_FILENAME).decode("utf-8", errors="replace")
        except (OSError, KeyError, zipfile.BadZipFile):
            return None
    try:
        with open(os.path.join(path, TRAINING_LOG_FILENAME), encoding="utf-8",
                  errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def train_time(path: str) -> dict:
    """A model's training time from its ``training_log.csv`` — in the model's
    folder ``path``, or inside an archived model's tracking zip when ``path``
    is that ``.zip``: ``{hours, steps, rows, rollback_rows, first_wall,
    last_wall}``.

    ``hours`` = Σ ``duration_s`` (the trainer's wall time per logged window:
    training + validation, not checkpoint saves or job start-up) over every
    non-baseline row, rolled-back windows included — never deduplicated —
    ``None`` without a log or rows. ``steps`` = the furthest logged step,
    ``rows`` = non-baseline rows, ``rollback_rows`` = rows re-training a step
    already logged, ``first_wall``/``last_wall`` = ISO UTC of the
    ``wall_time`` span. Cached per file state (size + mtime)."""
    log = path if path.endswith(".zip") else os.path.join(path, TRAINING_LOG_FILENAME)
    try:
        st = os.stat(log)
    except OSError:
        return _empty_train_time()
    key = (os.path.abspath(log), st.st_size, st.st_mtime_ns)
    with _TRAIN_TIME_LOCK:
        hit = _TRAIN_TIME_CACHE.get(key)
    if hit is not None:
        return dict(hit)
    text = _read_log_text(path)
    if text is None:
        return _empty_train_time()
    try:
        result = _train_time_from_rows(csv.DictReader(io.StringIO(text)))
    except csv.Error:
        return _empty_train_time()
    with _TRAIN_TIME_LOCK:
        if len(_TRAIN_TIME_CACHE) >= _TRAIN_TIME_CACHE_MAX:
            _TRAIN_TIME_CACHE.clear()
        _TRAIN_TIME_CACHE[key] = result
    return dict(result)
