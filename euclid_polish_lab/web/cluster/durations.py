"""SLURM's way of writing a duration."""

from __future__ import annotations

from typing import Any


def parse_duration_s(text: Any) -> float | None:
    """Seconds of ``SS``, ``MM:SS``, ``HH:MM:SS`` or ``D-HH:MM:SS``, with or without a fraction.

    ``None`` for anything else, such as ``Unknown`` or the empty time of a waiting job.
    """
    days, dash, clock = str(text or "").strip().rpartition("-")
    try:
        parts = [float(part) for part in clock.split(":")]
        whole_days = float(days) if dash else 0.0
    except ValueError:
        return None
    if len(parts) > 3:
        return None
    hours, minutes, seconds = [0.0] * (3 - len(parts)) + parts
    return whole_days * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds
