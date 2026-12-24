"""The training settings as text: flags, form fields and ``--member-spec`` entries.

``scripts/train_ensemble.py`` reads its arguments here, and the console reads the form that becomes these
arguments, so a value that the program would refuse is refused before a job waits for it.

This module imports without TensorFlow.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Collection, Mapping
from dataclasses import fields
from typing import Any

from euclid_polish.training.kinds import check_retired, loss_for, without_retired
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import (
    FACTS,
    OFF,
    NetworkSettings,
    Recorded,
    check_setting,
    setting_type,
)

#: The settings that a ``--member-spec`` entry may hold; the others are set for the whole run.
MEMBER_SPEC_KEYS = tuple(name for name, facts in FACTS.items() if facts.per_member)

# Settings that are true or false, but that a --member-spec entry may write as 1 or 0.
_BOOLS_THAT_MAY_BE_NUMBERS = ("forward_onthefly", "icnr")
_WHOLE_NUMBER_LISTS = ("real_equivariance_mask", "milestones")
_ZERO_IS_UNSET = ("asinh_knee", "psf_subset", "crops_per_field", "real_equivariance_batch")
# The value of a setting that is empty on the command line or null in the JSON: its default, but no blank
# pixels.
_UNSET = {**TrainingRecipe().settings(), "blank_pixels": "off"}


_NETWORK = tuple(item.name for item in fields(NetworkSettings))
#: Settings that cannot stay on without another one, but are not recorded with it.
_NEEDS = {"real_grid": "real_equivariance"}


def _number(name: str, value: Any) -> Any:
    """Text as a number, and a whole float as an int where the setting is a whole number."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be a number, got {value!r}") from exc
    whole = setting_type(name) is int or name in _WHOLE_NUMBER_LISTS
    if whole and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _list(name: str, value: Any) -> Any:
    """Comma-separated text, or a list, as a list of numbers; of lists of numbers for the isotropy scales."""
    items = [part for part in value.split(",") if part.strip()] if isinstance(value, str) else value
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{name} must be a list, got {value!r}")
    if name != "isotropy_scales":
        return [_number(name, item) for item in items]
    scales = [item.split(":") if isinstance(item, str) else item for item in items]
    if not all(isinstance(scale, (list, tuple)) for scale in scales):
        raise ValueError(f"{name} must be window:shortest:longest[:weight], got {value!r}")
    return [[_number(name, part) for part in scale] for scale in scales]


def read_setting(name: str, value: Any) -> Any:
    """Return the value of a setting from a flag, a form or the JSON, in the recipe's type.

    Raises
    ------
    ValueError
        If the value is not valid for the setting.
    """
    if name not in FACTS:
        return check_setting(name, value)       # refuses the name
    kind = setting_type(name)
    if value is None or (isinstance(value, (str, list, tuple)) and not value):
        value = _UNSET[name]
    elif kind is tuple:
        value = _list(name, value)
    elif kind is str:
        value = value.strip() if isinstance(value, str) else value
    elif kind is bool:
        value = bool(value) if name in _BOOLS_THAT_MAY_BE_NUMBERS and value in (0, 1) else value
    else:
        value = _number(name, value)
        if not isinstance(value, bool) and value == 0 and name in _ZERO_IS_UNSET:
            value = _UNSET[name]
    return check_setting(name, value)


def write_setting(value: Any) -> str:
    """Return the value of a setting as the text that :func:`read_setting` reads; ``None`` is empty."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (tuple, list)):
        return ",".join(":".join(map(write_setting, item)) if isinstance(item, (tuple, list))
                        else write_setting(item) for item in value)
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def check_retired_text(name: str, text: Any, *, knees: Collection[float] | None = None) -> None:
    """Raise a RetiredError if the text of a setting that is gone is not its last value in a network with
    these knees (:func:`~euclid_polish.training.kinds.check_retired`)."""
    with contextlib.suppress(ValueError):       # raised by a word
        text = json.loads(str(text))
    check_retired(name, text, knees=knees)


def check_knee_loss(flags: Mapping[str, Any], entry: Mapping[str, Any],
                    knees: Collection[float] | None) -> None:
    """Raise a RetiredError if a member has a ``knee_loss`` that a network with these knees no longer has."""
    asked = {**flags, **entry}
    if "knee_loss" in asked:
        without_retired({"knee_loss": asked["knee_loss"]}, knees=knees)


def member_entries(text: str) -> list[dict[str, Any]]:
    """Return the entries of a ``--member-spec``, one per member, without the settings that are gone.

    ``knee_loss`` stays in its entry for :func:`member_settings`, because the knees of the member decide which
    one is possible.

    Raises
    ------
    ValueError
        If the text is not a JSON list of objects, or for a key that an entry may not hold.
    """
    if not text.strip():
        return []
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--member-spec is not valid JSON: {exc}") from exc
    if not isinstance(spec, list) or not all(isinstance(entry, dict) for entry in spec):
        raise ValueError("--member-spec must be a JSON LIST of objects (one per member)")
    entries = []
    for i, given in enumerate(spec):
        entry = without_retired(given, knees=None)
        # A misspelled key would train the member with the defaults, for days.
        bad = set(entry) - set(MEMBER_SPEC_KEYS)
        if bad:
            raise ValueError(f"--member-spec[{i}]: unknown key(s) {sorted(bad)} "
                             f"(allowed: {sorted(MEMBER_SPEC_KEYS)})")
        if "knee_loss" in given:
            entry["knee_loss"] = given["knee_loss"]
        entries.append(entry)
    return entries


def member_settings(flags: Mapping[str, Any], entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings of one member by name: the flags of the run under its own ``--member-spec`` entry.

    The seed and the depth are not among them; they depend on the mode. The flags must describe a possible
    network even for a member that keeps its own.

    Parameters
    ----------
    flags : mapping
        A value for every setting that a member can have, as text or in its type, and perhaps ``knee_loss``.
    entry : mapping
        One of :func:`member_entries`.

    Raises
    ------
    ValueError
        If a value is not valid, if the network settings do not fit together, or for a ``knee_loss`` that
        this network no longer has.
    """
    own = [name for name in MEMBER_SPEC_KEYS if name not in {"seed", "num_res_blocks"}]
    settings = {name: read_setting(name, entry.get(name, flags[name])) for name in own}
    resolution = "target_psf_fwhm_arcsec"
    settings[resolution] = read_setting(resolution, flags[resolution])
    network = NetworkSettings(**{item.name: settings[item.name] for item in fields(NetworkSettings)
                                 if item.name in settings})
    check_knee_loss(flags, entry, network.asinh_knees)
    settings["output_knee"] = network.output_knee
    settings["loss"] = settings["loss"] or loss_for(network.kind, None)
    return settings


def keeps_recorded(setting: str, recorded: Mapping[str, Any], override: Mapping[str, Any]) -> bool:
    """Whether a continued member keeps a setting. One that was off gives way to the flags of the run, unless
    its absence from ``origin.json`` already says that it was off."""
    if setting not in recorded or setting in override:
        return False
    needs = _NEEDS.get(setting)
    if needs is not None and needs in override and read_setting(needs, override[needs]) in OFF:
        return False
    facts = FACTS[setting]
    if facts.absent is not None and facts.absent in OFF:
        return True
    if facts.recorded is Recorded.ALWAYS:
        return recorded[setting] is not False
    switch = facts.switch
    # A continued member keeps its network, so an entry for a network setting switches nothing.
    return recorded.get(switch) not in OFF and (switch not in override or switch in _NETWORK
                                                or read_setting(switch, override[switch]) not in OFF)
