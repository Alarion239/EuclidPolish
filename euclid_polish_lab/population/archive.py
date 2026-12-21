"""Queries to the ESA Euclid archive, and the values in its answers."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.photometry import ab_mag_to_uJy
from euclid_polish_lab.catalog import archives
from euclid_polish_lab.io.archive_values import number_of
from euclid_polish_lab.io.atomic import write_text

#: Signs in again; returns whether that worked.
Relogin = Callable[[], bool]
#: Told after each step: steps done, steps in all, what runs now.
Progress = Callable[[int, int, str], None]


def launch(query: str, relogin: Relogin | None) -> Any:
    """Start an archive job; after a refusal, sign in again and try once more. ``None`` when refused."""
    job = archives.euclid().launch_job_async(query)
    if job is not None or relogin is None:
        return job
    try:
        signed_in = relogin()
    except Exception:  # noqa: BLE001 - a failed sign-in is reported as the refused query
        signed_in = False
    return archives.euclid().launch_job_async(query) if signed_in else None


def query_table(query: str, name: str, relogin: Relogin | None = None) -> Any:
    """The table that answers ``query``; ``name`` says in an error which query failed."""
    job = launch(query, relogin)
    if job is None:
        raise RuntimeError(f"The Euclid archive rejected the Q1 {name} query")
    table = job.get_results()
    if table is None:
        raise RuntimeError(f"The Q1 {name} query returned no table")
    return table


def query_row(query: str, name: str, relogin: Relogin | None = None) -> Any:
    """The only row that answers an aggregate ``query``."""
    table = query_table(query, name, relogin)
    if len(table) != 1:
        raise RuntimeError(f"The Q1 {name} query returned no aggregate row")
    return table[0]


def field(row: Any, name: str) -> Any:
    """A column of an archive row, whose names come back in either case; ``None`` when absent."""
    for candidate in (name, name.lower(), name.upper()):
        try:
            return row[candidate]
        except (KeyError, IndexError, TypeError):
            continue
    return None


def number(row: Any, name: str) -> float | None:
    """A column as a float; ``None`` when it is absent, masked or not finite."""
    return number_of(field(row, name))


def identifier(row: Any, name: str) -> str:
    """A column as text; empty when it is absent or masked."""
    value = field(row, name)
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value).strip()


def magnitude_range(column: str, bright: float, faint: float) -> str:
    """Condition that the MER flux ``column`` lies between two AB magnitudes, the bright one included."""
    return (f"mer.{column} > {float(ab_mag_to_uJy(float(faint))):.16g}\n"
            f"      AND mer.{column} <= {float(ab_mag_to_uJy(float(bright))):.16g}")


def write_artifact(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a calibration artifact as sorted, indented JSON, atomically."""
    write_text(path, json.dumps(payload, indent=2, sort_keys=True))
