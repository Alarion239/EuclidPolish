"""What a model's folder says about it: recipe, seed, last step, size and training time."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.observability.training_log import TrainingLog
from euclid_polish.provenance.checkpoint import read_checkpoint_provenance
from euclid_polish.provenance.defaults import default_store
from euclid_polish.training import origin as origin_file
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations, training_time


def _stamp(path: str) -> tuple[int, int] | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


@lru_cache(maxsize=256)
def _origin_cached(member_dir: str, _stamp_of_file: tuple[int, int] | None) -> dict[str, Any]:
    return origin_file.read_origin(member_dir)


def read_origin(member_dir: str) -> dict[str, Any]:
    """The ``origin.json`` a training run wrote when it created the model: the
    operation, fork source, seed, commit and recipe (the shared cached dict —
    never mutate it). ``{}`` without the file; a damaged one raises
    :class:`~euclid_polish.io.damaged.DamagedFileError`."""
    return _origin_cached(member_dir, _stamp(os.path.join(member_dir, origin_file.ORIGIN_FILENAME)))


def listed_origin(member_dir: str) -> tuple[dict[str, Any], str | None]:
    """:func:`read_origin` for a list of models, in which one unreadable file must not hide the other models:
    ``{}`` and the reason for such a file, else the origin and ``None``."""
    try:
        return read_origin(member_dir), None
    except (DamagedFileError, OSError) as error:
        return {}, str(error)


def damaged_origins(member_dirs: Iterable[str]) -> list[str]:
    """Why the ``origin.json`` of some of the models cannot be read, for the notes of a list."""
    problems = (listed_origin(member_dir)[1] for member_dir in member_dirs)
    return [problem for problem in problems if problem is not None]


def seed(member_dir: str) -> int | None:
    """The seed a model was trained with (from its checkpoint → training-run
    provenance), or ``None`` if unavailable."""
    try:
        stamp = read_checkpoint_provenance(member_dir)
        if stamp is None or stamp.produced_by is None:
            return None
        run = default_store().get_or_none(stamp.produced_by)
        return getattr(run, "seed", None) if run is not None else None
    except Exception:                                   # noqa: BLE001 — best-effort
        return None


def last_step(member_dir: str) -> int | None:
    """Last logged step from the tail of ``training_log.csv`` (cheap; ``None``
    when unreadable). Good enough for display — the trainer reads the
    authoritative step from the checkpoint itself."""
    path = os.path.join(member_dir, TrainingLog.FILENAME)
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 4096))
            lines = handle.read().decode(errors="replace").strip().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        head = line.split(",", 1)[0]
        if head.isdigit():
            return int(head)
    return None


def dir_size_mb(directory: str) -> float:
    total = 0
    for folder, _dirs, names in os.walk(directory):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(folder, name))
    return total / 1e6


def _universal_details(member_dir: str, recipe: Mapping[str, Any], cls: str) -> dict[str, Any]:
    log = training_time.train_time(member_dir)
    output_knee = tolerant.finite(recipe.get("output_knee"))
    knee = ("learned" if recipe.get("learned_output_knee")
            else "fixed" if output_knee is not None else None)
    return {
        "universal": True, "class": cls,
        "num_res_blocks": tolerant.as_int(recipe.get("num_res_blocks")),
        "steps": log["steps"],
        "target_steps": tolerant.as_int(recipe.get("target_steps")),
        "batch_size": tolerant.as_int(recipe.get("batch_size")),
        "crops_per_field": tolerant.as_int(recipe.get("crops_per_field")),
        "knee": knee,
        "output_knee": None if knee == "learned" else output_knee,
        "jit_compile": bool(recipe.get("jit_compile", False)),
        "mixed_precision": bool(recipe.get("mixed_precision", False)),
        "train_hours": log["hours"],
    }


def member_details(label: str, cls: str) -> dict[str, Any]:
    """The ``details`` of a universal model (``cls`` =
    ``ensemble_registry.UNIVERSAL_CLASS``) or of an active member
    (``MEMBER_CLASS``): ``{universal, class, num_res_blocks, steps,
    target_steps, batch_size, crops_per_field, knee: learned|fixed,
    output_knee, jit_compile, mixed_precision, train_hours}`` from its
    ``origin.json`` and ``training_log.csv``; what a damaged ``origin.json``
    would tell is ``None``. A member that is not a multi-knee network gets
    ``{}``. Cheap reads — never TensorFlow."""
    member_dir = os.path.join(locations.ensemble_dir(), ensemble_registry.member_name(label))
    origin, _problem = listed_origin(member_dir)
    if cls != ensemble_registry.UNIVERSAL_CLASS and not ensemble_registry.is_universal_origin(origin):
        return {}
    return _universal_details(member_dir, origin, cls)
