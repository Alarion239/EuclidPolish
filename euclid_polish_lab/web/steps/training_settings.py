"""The settings of the training step: the fields of its form, their checks and their flags.

The fields follow from the facts of the settings (:data:`~euclid_polish.training.settings.FACTS`), so a new
setting of the recipe is on the form without a line here.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from euclid_polish.training.kinds import EUCLID_POLISH, POLISH, RETIRED, loss_for
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import (
    FACTS,
    GROUP_OF,
    Recorded,
    ScheduleSettings,
    setting_default,
    setting_help,
    setting_type,
)
from euclid_polish_lab.training.setting_text import (
    check_retired_text,
    member_entries,
    member_settings,
    read_setting,
    write_setting,
)
from euclid_polish_lab.web.job_config import FASRC_STEP_PARAMS
from euclid_polish_lab.web.steps.task_params import TaskParam, TaskParamError, TaskParamType, is_blank

#: The settings that ``scripts/train_ensemble.py`` has a flag for. The seeds follow from ``base_seed``.
FLAG_SETTINGS = tuple(name for name, facts in FACTS.items()
                      if name != "seed" and (facts.per_member or GROUP_OF[name] != "execution"))
#: Those that System > Config owns. The form does not show them.
CONFIG_SETTINGS = frozenset(FASRC_STEP_PARAMS["ensemble_train"])
#: Settings that every run has and that only the live forward model reads.
LIVE_SETTINGS = frozenset(name for name in FLAG_SETTINGS
                          if GROUP_OF[name] in ("observation", "scene") and name != "forward_onthefly"
                          and FACTS[name].recorded is Recorded.ALWAYS and not FACTS[name].kept)

_FORM_TYPES: dict[type, TaskParamType] = {bool: "bool", int: "int", float: "float"}


@dataclass(frozen=True)
class SettingParam(TaskParam):
    """The form field of a training setting. The recipe checks its value and words the refusal."""

    def read(self, raw: Any) -> Any:
        """The value in the type of the recipe."""
        try:
            return read_setting(self.name, super().parse(raw) if self.type == "bool" else raw)
        except ValueError as error:
            raise TaskParamError(str(error)) from error

    def parse(self, raw: Any) -> Any:
        """The value in the type of the field: a word or a list is text."""
        value = self.read(raw)
        return write_setting(value) if self.type == "str" else value

    def to_dict(self) -> dict[str, Any]:
        """The wire shape, with what the Train page needs to know about the setting."""
        facts, default = FACTS[self.name], setting_default(self.name)
        return super().to_dict() | {
            "group": GROUP_OF[self.name],
            "unset": write_setting(facts.stands_for if default is None else default),
            "kept": facts.kept,
            "run_wide": facts.recorded is Recorded.RUN_WIDE,
            "list": setting_type(self.name) is tuple}


def _setting_param(name: str) -> SettingParam:
    """The field of one setting. The steps and the switches start as in the recipe, the others blank."""
    kind, choices = setting_type(name), FACTS[name].choices
    return SettingParam(name, "choice" if choices else _FORM_TYPES.get(kind, "str"),
                        setting_default(name) if kind is bool or name == "steps" else None,
                        setting_help(name), choices=choices)


_PARAMS = {name: _setting_param(name) for name in FLAG_SETTINGS}


def _given(params: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that a form gives, in the types of the recipe."""
    return {name: param.read(params[name]) for name, param in _PARAMS.items()
            if not is_blank(params.get(name))}


def member_spec(params: Mapping[str, Any]) -> str:
    """The text of the ``member_spec`` of a form."""
    return str(params.get("member_spec") or "").strip()


def uses_live_forward(params: Mapping[str, Any]) -> bool:
    """Whether any model of the job trains on the live forward model."""
    return bool(_given(params).get("forward_onthefly")
                or any(entry.get("forward_onthefly") for entry in member_entries(member_spec(params))))


def check_settings(params: Mapping[str, Any], *, models: int, new_network: bool) -> str:
    """Check all settings of a job as the training program will, and return the loss of the run.

    Parameters
    ----------
    params : mapping
        The filled form.
    models : int
        Models of the job. One without an entry in ``member_spec`` has the settings of the run.
    new_network : bool
        Whether the form also decides the network. That of a continued or forked model is on the cluster, so
        there only the program can check the settings against it.

    Raises
    ------
    ValueError
        In the words of the recipe, for a value that is not valid, for settings that do not fit together and
        for a setting that is gone.
    """
    for name in RETIRED:
        if not is_blank(params.get(name)):
            check_retired_text(name, params[name])
    flags = {name: setting_default(name) for name in FACTS} | _given(params)
    schedule = ScheduleSettings(**{name: flags[name] for name in FACTS if GROUP_OF[name] == "schedule"})
    if not is_blank(params.get("knee_loss")):
        flags["knee_loss"] = params["knee_loss"]        # the knees of each model decide about it
    flags["loss"] = member_settings(flags, {})["loss"]
    entries = member_entries(member_spec(params))
    for entry in entries if len(entries) >= models else [*entries, {}]:
        settings = member_settings(flags, entry)
        read_setting("seed", entry.get("seed"))
        if new_network:
            settings["num_res_blocks"] = read_setting(
                "num_res_blocks", entry.get("num_res_blocks", flags["num_res_blocks"]))
            recipe = TrainingRecipe(schedule=schedule).replace(**settings)
            recipe.check_electrons_in(recipe.observation.forward_onthefly)
    return flags["loss"]


def _written(name: str, given: Mapping[str, Any], *, continued: bool) -> bool:
    """Whether the command line names the setting ``name`` of a form that gives ``given``."""
    default = setting_default(name)
    # The run of a continued model decides a blank field; a switch starts at its default on the form, so only
    # a changed one is the form's choice.
    left_to_the_run = name not in given or (isinstance(default, bool) and given[name] == default)
    if continued and FACTS[name].recorded is Recorded.RUN_WIDE and left_to_the_run:
        return False
    if name in given:
        return given[name] is not None and (given[name] is not False or FACTS[name].flag_takes_number)
    # A default of no value follows from the other settings, and a switch without a value cannot say "off".
    return default not in (None, ()) and (default is not False or FACTS[name].flag_takes_number)


def setting_flags(params: Mapping[str, Any], names: Iterable[str], *, continued: bool = False) -> list[str]:
    """The command line of these settings: each one, with its default where the form leaves it blank.

    The job script then shows every setting of the run. Left out are a setting whose default is no value
    (``None`` or no steps), which the program derives from the others; a switch without a value that is off;
    and, when ``continued``, a setting of the whole run that the form leaves blank, which the continued model
    takes from its own ``origin.json``.
    """
    given, argv = _given(params), []
    for name in names:
        if not _written(name, given, continued=continued):
            continue
        value = given.get(name, setting_default(name))
        argv.append("--" + name.replace("_", "-"))
        if name in given and GROUP_OF[name] == "schedule" and setting_type(name) is float:
            argv.append(str(params[name]).strip())      # a rate stays as System > Config shows it
        elif not isinstance(value, bool) or FACTS[name].flag_takes_number:
            argv.append(write_setting(value))
    return argv


def member_spec_flags(params: Mapping[str, Any]) -> list[str]:
    """The ``--member-spec`` of the form."""
    text = member_spec(params)
    if not text:
        return []
    member_entries(text)
    return ["--member-spec", json.dumps(json.loads(text))]


#: The form fields, in the order of the recipe.
SETTING_PARAMS = tuple(param for name, param in _PARAMS.items() if name not in CONFIG_SETTINGS)

#: What makes a ``member_spec`` entry EuclidPOLISH. It has one loss, so that is no choice.
_FIXED: dict[str, dict[str, Any]] = {
    POLISH: {}, EUCLID_POLISH: {"learn_output_knee": True, "loss": loss_for(EUCLID_POLISH, None)}}
#: The settings that only one of the two networks has.
_ONLY = {POLISH: {"asinh_knee", "loss"},
         EUCLID_POLISH: {"asinh_knees", "output_knee", "learn_output_knee", "loss_floor",
                         "scored_knees",
                         *(name for name in FLAG_SETTINGS if GROUP_OF[name] == "penalties")}}


#: The setting of the recipe that no recipe can know: where the file with the real cutouts lies. The form
#: leaves it blank, and a job without it is refused, unless its weight is 0.
ASKED_FOR = "real_equivariance_tiles"


def recipe_of(kind: str) -> TrainingRecipe:
    """The recipe that the Train page starts a model of this kind with.

    Every choice, such as ICNR, is that of the recipe. Both train on the live forward model, which needs only
    the clean scenes and which the recipe of EuclidPOLISH names itself. That recipe has the real-sky term;
    :data:`ASKED_FOR` holds no path but words that stand for it.
    """
    if kind == EUCLID_POLISH:
        return TrainingRecipe.euclid_polish(real_equivariance_tiles="(asked for)")
    return TrainingRecipe.polish().replace(forward_onthefly=True)


def recipe_forms() -> dict[str, dict[str, Any]]:
    """What the Train page offers for POLISH and for EuclidPOLISH.

    Returns
    -------
    dict
        Kind to ``settings``, the names of the fields that each model of a job has, ``fixed``, what its
        ``member_spec`` entry holds besides, and ``values``, the recipe as the text of all fields. That of
        :data:`ASKED_FOR` is blank.
    """
    forms = {}
    for kind, other in ((POLISH, EUCLID_POLISH), (EUCLID_POLISH, POLISH)):
        values = recipe_of(kind).settings()
        forms[kind] = {
            "settings": [name for name in FLAG_SETTINGS if GROUP_OF[name] in ("network", "loss", "penalties")
                         and name not in _ONLY[other] and name not in _FIXED[kind]],
            "fixed": _FIXED[kind],
            "values": {param.name: "" if param.name == ASKED_FOR else write_setting(values[param.name])
                       for param in SETTING_PARAMS}}
    return forms
