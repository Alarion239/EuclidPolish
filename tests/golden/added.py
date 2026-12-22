"""The settings that are younger than the references, taken out of what a run does today.

Each is taken out only at the value that corrects nothing, so a run that turns one on no longer matches.
"""

from __future__ import annotations

import re
from typing import Any

from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.training.settings import FACTS

#: ``star_positions`` is a correction too, but the references hold it.
_OFF = {spelling: FACTS[name].absent for name in OBSERVATION_CORRECTIONS if name != "star_positions"
        for spelling in (name, "--" + name.replace("_", "-"))}
_OFF["scored_knees"] = FACTS["scored_knees"].absent
#: A space, and in a job script the end of its line.
_GAP = r" (?:\\\n *)?"
_FLAGS = re.compile(f"{_GAP}(?:" + "|".join(f"{flag}{_GAP}{value}" for flag, value in _OFF.items()
                                          if flag.startswith("--")) + r")(?![-\w])")


def without_added(value: Any) -> Any:
    """Return a copy of nested dicts, lists and commands without the added settings that are off."""
    if isinstance(value, dict):
        return {key: without_added(item) for key, item in value.items()
                if key not in _OFF or item != _OFF[key]}
    if isinstance(value, list):
        left: list[Any] = []
        for item in value:
            if left and isinstance(left[-1], str) and left[-1].startswith("--") and _OFF.get(left[-1], ...) == item:
                left.pop()
            else:
                left.append(without_added(item))
        return left
    return _FLAGS.sub("", value) if isinstance(value, str) else value
