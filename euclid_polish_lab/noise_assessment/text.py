"""How the report and its figures write numbers."""

from __future__ import annotations


def number(value, digits=3):
    return f"{value:.{digits}g}" if isinstance(value, (int, float)) else "unavailable"


def interval_text(value):
    return "unavailable" if value is None else f"[{number(value[0])}, {number(value[1])}]"
