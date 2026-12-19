"""The population calibration in use: where it is stored and how it is read.

Fitting and activating a calibration is the console's work; generating a scene
only needs the active one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from euclid_polish.sky.observation.calibration_release import population_dir

#: The stellar artifact this code can sample. Another version or fit would be
#: sampled with the wrong law, so it counts as "no active calibration".
STAR_ARTIFACT_VERSION = 7
STAR_FIT_VERSION = "q1-phz-straight-counts-euclid-colors-v6"


def calibration_dir() -> Path:
    """Folder of the calibrations of the selected release (Q1, or the DR1 run's own)."""
    return population_dir() / "calibrations"


def active_star_path() -> Path:
    """File of the active stellar population."""
    return calibration_dir() / "star_population_active.json"


def read_calibration(path: Path) -> dict[str, Any] | None:
    """The JSON object in ``path``, or ``None`` when it is absent or unreadable."""
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def is_current_star_calibration(payload: dict[str, Any] | None) -> bool:
    """Whether ``payload`` is a stellar population this code can sample."""
    return bool(
        payload
        and payload.get("version") == STAR_ARTIFACT_VERSION
        and (payload.get("fingerprint_inputs") or {}).get("fit_version") == STAR_FIT_VERSION
    )


def active_star() -> dict[str, Any] | None:
    """The active stellar population, or ``None`` when none is active or it is outdated."""
    payload = read_calibration(active_star_path())
    return payload if is_current_star_calibration(payload) else None


__all__ = [
    "STAR_ARTIFACT_VERSION",
    "STAR_FIT_VERSION",
    "active_star",
    "active_star_path",
    "calibration_dir",
    "is_current_star_calibration",
    "read_calibration",
]
