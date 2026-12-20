"""Tolerant reading and writing of the numbers in ledger cells, forms and SLURM options."""

from __future__ import annotations

import math
import re
from typing import Any

#: Memory is rounded up to a multiple of this (and never below it), GB.
MEMORY_STEP_GB = 4
#: Time is rounded up to a multiple of this (and never below it), seconds.
TIME_STEP_S = 15 * 60
#: Time is never recommended above this (the partition limit), seconds.
TIME_CAP_S = 3 * 86400


_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})


def parse_float(value: Any) -> float | None:
    """A finite float from a CSV cell / JSON value, else ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def parse_int(value: Any) -> int | None:
    """An integer (``"4"``, ``4``, ``"4.0"``), else ``None``."""
    out = parse_float(value)
    if out is None or out != int(out):
        return None
    return int(out)


def is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value if value is not None else "").strip().lower() in _TRUE_WORDS


_MEMORY_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGT]?)(?:I?B)?$", re.IGNORECASE)
_MEMORY_FACTOR_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 ** 2}


def parse_memory_mb(value: Any, *, bare_unit: str = "M") -> float | None:
    """SLURM memory text → MB: ``"32G"``, ``"17GB"``, ``"4000M"``, ``"1T"``.

    A plain number means ``bare_unit`` — MB by default (SLURM's ``--mem``
    semantics, what an old ledger row meant); pass ``"G"`` for a console form
    value (the step form appends ``G`` to a bare number before submitting).
    Blank / garbage → ``None``.
    """
    match = _MEMORY_RE.match(str(value if value is not None else "").strip())
    if not match:
        return None
    number, unit = match.groups()
    mb = float(number) * _MEMORY_FACTOR_MB[(unit or bare_unit).upper()]
    return mb if mb > 0 else None


_TIME_RE = re.compile(r"^(?:(\d+)-)?(\d+(?::\d+){0,2})$")


def parse_time_s(value: Any) -> float | None:
    """SLURM time limit → seconds.

    ``MM``, ``MM:SS``, ``H:MM:SS``, ``D-HH``, ``D-HH:MM``, ``D-HH:MM:SS``.
    Blank, ``UNLIMITED`` or garbage → ``None``.
    """
    match = _TIME_RE.match(str(value if value is not None else "").strip())
    if not match:
        return None
    days, rest = match.groups()
    parts = [int(p) for p in rest.split(":")]
    if days is not None:
        hours, minutes, seconds = (parts + [0, 0])[:3]
        total = int(days) * 86400 + hours * 3600 + minutes * 60 + seconds
    elif len(parts) == 1:
        total = parts[0] * 60
    elif len(parts) == 2:
        total = parts[0] * 60 + parts[1]
    else:
        total = parts[0] * 3600 + parts[1] * 60 + parts[2]
    return float(total) if total > 0 else None


def round_memory_gb(mb: float) -> int:
    """Round ``mb`` UP to a multiple of :data:`MEMORY_STEP_GB` GB (≥ one step)."""
    steps = math.ceil(mb / 1024.0 / MEMORY_STEP_GB - 1e-9)
    return max(1, steps) * MEMORY_STEP_GB


def format_memory(gb: int) -> str:
    """``36`` → ``"36G"`` (the form's memory text)."""
    return f"{int(gb)}G"


def round_time_s(seconds: float) -> int:
    """Round UP to :data:`TIME_STEP_S`, at least one step, at most :data:`TIME_CAP_S`."""
    steps = math.ceil(seconds / TIME_STEP_S - 1e-9)
    return min(TIME_CAP_S, max(1, steps) * TIME_STEP_S)


def format_time(seconds: float) -> str:
    """Seconds → SLURM ``H:MM:SS`` (``D-HH:MM:SS`` from 24 h)."""
    total = int(round(seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours}:{minutes:02d}:{secs:02d}"


def human_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.0f} s"


def gigabytes(mb: float) -> str:
    gb = mb / 1024.0
    return f"{gb:.1f} GB" if gb < 100 else f"{gb:.0f} GB"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
