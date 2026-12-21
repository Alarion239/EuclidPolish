"""The settings that the console keeps in ``~/.euclid_polish``, one JSON object per file."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from euclid_polish.io.damaged import DamagedFileError
from euclid_polish_lab.io import atomic


def read_settings(path: str) -> dict[str, Any]:
    """The settings in a file, none when there is no file.

    Raises
    ------
    DamagedFileError
        If the file cannot be read. The defaults do not stand in for it: the next save would write them over
        the settings of the user.
    """
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            values = json.load(handle)
        if not isinstance(values, dict):
            raise ValueError("it does not hold a JSON object")
    except (OSError, ValueError) as error:
        raise DamagedFileError(f"the settings in {path} cannot be read: {error}. Correct the file, or delete "
                               "it to start again from the defaults.") from error
    return values


def write_settings(path: str, values: Mapping[str, Any]) -> None:
    """Replace the settings in a file, which only the user may read."""
    atomic.write_json(path, values, indent=2, sort_keys=True)
    os.chmod(path, 0o600)
