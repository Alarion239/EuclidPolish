"""Files of the fitted and of the active galaxy and stellar populations."""

from __future__ import annotations

from pathlib import Path

from euclid_polish_lab.population.active_calibration import calibration_dir


def star_candidate_path() -> Path:
    return calibration_dir() / "star_population_candidate.json"


def active_joint_galaxy_path() -> Path:
    return calibration_dir() / "joint_galaxy_population_active.json"


def joint_galaxy_candidate_path() -> Path:
    return calibration_dir() / "euclid_galaxy_population_candidate.json"
