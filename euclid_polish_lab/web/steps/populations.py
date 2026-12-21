"""The fitted populations of galaxies and stars, frozen into a job when it is submitted.

They are too large for the command of a job, because Linux allows about 128 KiB for one argument. So they go
into files next to the script, and the command names the files.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from euclid_polish_lab.web.helpers import population_calibration

#: The parameter a population travels in (with ``_json``, ``_file``, … after it) and the name of its file.
_FILE_NAMES = {"_joint_galaxy_population": "galaxy-population", "_star_prior": "star-population"}


def freeze_galaxies(params: dict[str, Any], purpose: str) -> dict[str, Any]:
    """Puts the active population of galaxies into ``params`` and returns it."""
    state = population_calibration.joint_galaxy_state()
    galaxies = state.get("active") or {}
    if not state.get("is_active") or not galaxies:
        raise ValueError(f"activate the Euclid VIS 2FWHM × Sérsic-R_e galaxy fit before {purpose}")
    params["_joint_galaxy_population_json"] = json.dumps(galaxies, separators=(",", ":"), sort_keys=True)
    return galaxies


def stage(params: dict[str, Any], *, job_name: str, relative_log_dir: str) -> dict[str, str]:
    """Replaces the frozen populations in ``params`` by the names of their files.

    Returns the text of each file under its path.
    """
    files: dict[str, str] = {}
    for name, file_name in _FILE_NAMES.items():
        text = str(params.pop(f"{name}_json", "") or "").strip()
        if not text:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        path = f"{relative_log_dir}/{job_name}.{file_name}.{digest[:12]}.json"
        params[f"{name}_file"] = path
        params[f"{name}_sha256"] = digest
        fingerprint = json.loads(text).get("fingerprint")
        if fingerprint:
            params[f"{name}_fingerprint"] = str(fingerprint)
        files[path] = text + "\n"
    return files


def options(params: dict[str, Any], name: str, option: str) -> list[str]:
    """``<option>-file`` with the file of a population; ``<option>-json`` with its text before that."""
    for form in ("file", "json"):
        value = str(params.get(f"{name}_{form}") or "").strip()
        if value:
            return [f"{option}-{form}", value]
    return []
