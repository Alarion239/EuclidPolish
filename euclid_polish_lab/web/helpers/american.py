"""American spelling for the text the console serves from cached artifacts.

Built plots and fitted priors store their labels and notes. The stored files
stay as they are; the pages respell the text they show.
"""

from __future__ import annotations

import re
from typing import Any

_WORDS = {
    "catalogue": "catalog", "catalogues": "catalogs", "catalogued": "cataloged",
    "colour": "color", "colours": "colors", "neighbourhood": "neighborhood",
    "neighbour": "neighbor", "centre": "center", "centres": "centers", "centred": "centered",
    "labelled": "labeled", "grey": "gray",
}
_PATTERN = re.compile(rf"\b({'|'.join(_WORDS)})\b", re.IGNORECASE)

#: The keys under which a payload holds prose; every other string is left alone.
_DISPLAY_KEYS = frozenset({
    "aperture_fwhm", "color_selection", "color_star_weight", "colors", "coverage_notes", "deconvolution",
    "definition", "description", "detail", "dirty_observed_label", "estimator", "label", "note", "notes",
    "observed_label", "posterior_predictive_label", "role", "selection", "title", "warnings", "x_label",
    "y_label",
})


def _respell(match: re.Match[str]) -> str:
    word = match.group(0)
    new = _WORDS[word.lower()]
    return new[0].upper() + new[1:] if word[0].isupper() else new


def american(value: Any, prose: bool = False) -> Any:
    """A copy of a payload with the text under its display keys in American spelling.

    Parameters
    ----------
    value : Any
        A JSON payload.
    prose : bool
        Whether a string here is text a page shows (it sits under a display key).
    """
    if isinstance(value, dict):
        return {key: american(item, key in _DISPLAY_KEYS) for key, item in value.items()}
    if isinstance(value, list):
        return [american(item, prose) for item in value]
    if prose and isinstance(value, str):
        return _PATTERN.sub(_respell, value)
    return value
