"""The training jobs of the job log: which models they made, with which recipe, and the next command."""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish.training.inference import checkpoint_step
from euclid_polish.training.kinds import RETIRED, RETIRED_LOSSES, RetiredError
from euclid_polish.training.origin import checkpoint_exists
from euclid_polish.training.recipe import recorded_settings, run_wide_settings
from euclid_polish.training.settings import FACTS, GROUP_OF, Recorded, setting_default, setting_type
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations, model_details
from euclid_polish_lab.observability.job_log import SETTINGS_UNKNOWN, settings_unknown
from euclid_polish_lab.training.setting_text import (
    check_retired_text,
    keeps_recorded,
    read_setting,
    write_setting,
)
from euclid_polish_lab.web import fasrc_jobs, job_config
from euclid_polish_lab.web.helpers import run_summary
from euclid_polish_lab.web.steps.registry import REGISTRY as STEP_REGISTRY
from euclid_polish_lab.web.steps.resources import (
    GPU_TEST_MAX_CPUS_PER_GPU,
    GPU_TEST_MAX_TIME_S,
    GPU_TEST_PARTITION,
)
from euclid_polish_lab.web.steps.task_params import is_blank
from euclid_polish_lab.web.steps.training_settings import CONFIG_SETTINGS, FLAG_SETTINGS, recipe_of


def job_params(row: Mapping[str, Any]) -> dict[str, Any]:
    """The params a job was submitted with, from its row in a job log; empty when the row has none."""
    try:
        params = json.loads(row.get("params_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return params if isinstance(params, dict) else {}


def trained_names(params: Mapping[str, Any]) -> list[str]:
    """The models that a training job creates or continues."""
    return tolerant.comma_list(params.get("member_names")) or tolerant.comma_list(params.get("members"))


def training_jobs(*, summaries: bool = True) -> list[dict]:
    """Every ``ensemble_train`` submission in the local job log (newest
    first), with the members it created or continued, its recipe and, unless
    ``summaries`` is False, its ``summary`` line
    (:class:`~euclid_polish_lab.web.helpers.run_summary.Summaries`)."""
    # The GPUs of a model are fixed by the step: a clone of an older run that asked for more gets today's
    # (``clone_gpus``).
    fixed_gpus = STEP_REGISTRY.get("ensemble_train").fixed_gpus
    out = []
    for r in fasrc_jobs.JOBLOG.history_for_step("ensemble_train"):
        params = job_params(r)
        unknown = settings_unknown(params)
        mode = None if unknown else str(params.get("mode") or "add")
        out.append({
            "jobid": str(r.get("jobid") or ""),
            "state": str(r.get("state") or "").upper() or None,
            "submitted_at": r.get("submitted_at") or None,
            "started_at": r.get("started_at") or None,
            "ended_at": r.get("ended_at") or None,
            "elapsed_seconds": tolerant.finite(r.get("elapsed_seconds")),
            "req_time_limit": r.get("req_time_limit") or None,
            "req_memory": r.get("req_memory") or None,
            "req_cpus": tolerant.as_int(r.get("req_cpus")),
            "req_gpus": tolerant.as_int(r.get("req_gpus")),
            "clone_gpus": fixed_gpus or tolerant.as_int(r.get("req_gpus")),
            "partition": r.get("partition") or None,
            "gpu_util_mean": tolerant.finite(r.get("gpu_util_mean")),
            "mode": mode,
            "member_names": trained_names(params),
            "steps": tolerant.as_int(params.get("steps")),
            "continue_basis": params.get("continue_basis"),
            "target_steps": tolerant.as_int(params.get("target_steps")),
            "extra_steps": tolerant.as_int(params.get("extra_steps")),
            "params": {k: v for k, v in params.items() if not str(k).startswith("_")},
            "retired": _retired_settings(params),
        })
    if summaries:
        summarize = Summaries(out)
        for job in out:
            params = job["params"] if job["mode"] else SETTINGS_UNKNOWN
            job["summary"] = summarize({"step_id": "ensemble_train", "params": params})
    return out


def _knee_list(value) -> list[float] | None:
    """``asinh_knees`` as the run-wide comma string or a member-spec list →
    floats; ``None`` when unset or unreadable."""
    if value is None or value == "" or value == []:
        return None
    items = value.split(",") if isinstance(value, str) else value
    try:
        knees = [float(q) for q in items if str(q).strip() != ""]
    except (TypeError, ValueError):
        return None
    return knees or None


#: The settings that the job log tells about a model, with how to read one of each type.
_JOB_SETTINGS = ("asinh_knees", "output_knee", "learn_output_knee", "num_res_blocks", "steps", "batch_size",
                 "crops_per_field", "xla", "bf16")
_READERS: dict[type, Callable[[Any], Any]] = {
    tuple: _knee_list, float: tolerant.finite, int: tolerant.as_int, bool: tolerant.truthy}
#: Those that a fork takes from its source, never from its own params or ``member_spec``: its network comes
#: from the checkpoint.
_FORK_INHERITED = tuple(name for name in _JOB_SETTINGS if GROUP_OF[name] == "network")


def _spec_entries(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The ``member_spec`` of a job, one entry per model; empty if the log holds none that can be read."""
    spec = params.get("member_spec")
    if isinstance(spec, str):
        try:
            spec = json.loads(spec) if spec.strip() else None
        except ValueError:
            return []
    return [entry if isinstance(entry, dict) else {} for entry in spec] if isinstance(spec, list) else []


def _retired_settings(params: Mapping[str, Any]) -> list[str]:
    """What a job trained with that no model can have any more, as ``name=value``."""
    found = []
    for entry in _spec_entries(params) or [{}]:
        values = {**params, **entry}
        knees = _knee_list(values.get("asinh_knees")) or []
        if len(knees) > 1 and not tolerant.truthy(values.get("learn_output_knee")):
            found.append("learn_output_knee=0")
        if values.get("loss") in RETIRED_LOSSES:
            found.append(f"loss={values['loss']}")
        for name in RETIRED:
            if values.get(name) not in (None, ""):
                try:
                    check_retired_text(name, values[name], knees=knees)
                except RetiredError:
                    found.append(f"{name}={values[name]}")
    return list(dict.fromkeys(found))


def _fork_source(job: dict) -> str | None:
    """The member a ``fork`` job forked (``params.fork_from``, normalised);
    ``None`` for another mode or an unreadable source."""
    if job.get("mode") != "fork":
        return None
    raw = str((job.get("params") or {}).get("fork_from") or "").strip().rstrip("/")
    for candidate in dict.fromkeys((raw, os.path.basename(raw))):
        try:
            return ensemble_registry.member_name(candidate)
        except ValueError:
            continue
    return None


def task_values(params: Mapping[str, Any], index: int) -> dict[str, Any]:
    """What array task ``index`` of a job trains with: the run-wide ``params`` overridden by the
    model's ``member_spec`` entry, the way ``scripts/train_ensemble.py`` applies them."""
    entries = _spec_entries(params)
    return {**params, **(entries[index] if index < len(entries) else {})}


def task_settings(values: Mapping[str, Any]) -> dict[str, Any]:
    """The :data:`_JOB_SETTINGS` of :func:`task_values`, each in its type; None for one that is not set."""
    return {name: _READERS[setting_type(name)](None if values.get(name) == "" else values.get(name))
            for name in _JOB_SETTINGS}


def _own_job_recipe(job: dict, index: int) -> dict:
    """What array task ``index`` of a job trains, before a fork's source is resolved."""
    return task_settings(task_values(job.get("params") or {}, index)) | {"fork_from": _fork_source(job)}


def _own_ledger_recipes(jobs: list[dict]) -> dict[str, dict]:
    """member name → :func:`_own_job_recipe` of the newest add/fork job that
    created it (``jobs`` newest first)."""
    out: dict[str, dict] = {}
    for job in jobs:
        if job.get("mode") not in ("add", "fork"):
            continue
        for i, raw in enumerate(job.get("member_names") or []):
            try:
                name = ensemble_registry.member_name(raw)
            except ValueError:
                continue
            out.setdefault(name, _own_job_recipe(job, i))
    return out


def _origin_inherited(origin: dict) -> dict:
    """The fork-inherited recipe keys of an ``origin.json`` (its
    ``learned_output_knee`` dict is the ledger's ``learn_output_knee``)."""
    return {"asinh_knees": _knee_list(origin.get("asinh_knees")),
            "output_knee": tolerant.finite(origin.get("output_knee")),
            "learn_output_knee": bool(origin.get("learned_output_knee")
                                      or tolerant.truthy(origin.get("learn_output_knee"))),
            "num_res_blocks": tolerant.as_int(origin.get("num_res_blocks"))}


def _source_inherited(src: str, own: dict[str, dict], base: str,
                      seen: frozenset[str]) -> dict | None:
    """What a fork of ``src`` inherits: the local ``<base>/<src>/origin.json``
    when present and readable, else ``src``'s ledger recipe (itself resolved through a
    chain of forks); ``None`` for an unknown source or a cycle."""
    origin, _problem = model_details.listed_origin(os.path.join(base, src))
    if origin:
        return _origin_inherited(origin)
    if src in seen or src not in own:
        return None
    recipe = _resolve_fork(own[src], own, base, seen | {src})
    return {key: recipe.get(key) for key in _FORK_INHERITED}


def _resolve_fork(recipe: dict, own: dict[str, dict], base: str,
                  seen: frozenset[str]) -> dict:
    """``recipe`` with a fork's inherited keys taken from its source (a
    source of unknown depth leaves the job's own ``num_res_blocks``)."""
    src = recipe.get("fork_from")
    if not src:
        return recipe
    inherited = _source_inherited(src, own, base, seen)
    if inherited is None:
        return recipe
    out = dict(recipe)
    for key in _FORK_INHERITED:
        if key == "num_res_blocks" and inherited.get(key) is None:
            continue
        out[key] = inherited.get(key)
    return out


def ledger_member_recipes(jobs: list[dict] | None = None, *,
                          base: str | None = None) -> dict[str, dict]:
    """member name → the recipe of the newest ``ensemble_train`` add/fork job that
    created it, from the local job log (continue jobs only resume a member;
    they never change its recipe).

    Ledger spellings: ``learn_output_knee`` (the learned head; ``output_knee`` is then its starting
    value), ``xla``, ``bf16``. Keys: ``asinh_knees, output_knee, learn_output_knee, num_res_blocks, steps,
    batch_size, crops_per_field, xla, bf16, fork_from``.

    A FORK inherits its source's knees and depth (:data:`_FORK_INHERITED`): from the source's local
    ``origin.json`` (``base``, default the folder of the models) when present, else from the source's
    recipe in the job log, followed through chains of forks."""
    own = _own_ledger_recipes(training_jobs(summaries=False) if jobs is None else jobs)
    base = locations.ensemble_dir() if base is None else base
    return {name: _resolve_fork(recipe, own, base, frozenset({name}))
            for name, recipe in own.items()}


def ledger_universal_names(jobs: list[dict] | None = None, *,
                           base: str | None = None) -> set[str]:
    """Members the local job log says were created as UNIVERSAL models
    (:func:`~euclid_polish_lab.ensemble_registry.is_universal_origin` of their
    recipe — a fork of a universal model is one), whatever the registry says
    about them now."""
    return {name for name, recipe in ledger_member_recipes(jobs, base=base).items()
            if ensemble_registry.is_universal_origin(recipe)}


class Summaries:
    """The summaries of the runs of one job log: the models, the steps and only what differs from the recipe,
    from the resolved settings of each model. These are the settings of the run, overridden by the model's
    ``member_spec`` entry; a continued or forked model has the network of the model it comes from, which the
    job log (or its local ``origin.json``) tells.

    The log is read once: ``creators`` has the settings each model was created with, and ``recipes`` its
    network as :func:`ledger_member_recipes` resolves it through forks.
    """

    def __init__(self, jobs: Sequence[dict] | None = None) -> None:
        jobs = training_jobs(summaries=False) if jobs is None else jobs
        self.recipes = ledger_member_recipes(list(jobs))
        self.creators: dict[str, dict[str, Any]] = {}
        for job in jobs:
            if job.get("mode") in ("add", "fork"):
                for i, raw in enumerate(job.get("member_names") or []):
                    self.creators.setdefault(_member(raw), task_values(job.get("params") or {}, i))

    def __call__(self, row: Mapping[str, Any]) -> str:
        """The summary of one row of the job log (with ``params`` or ``params_json``)."""
        params = row.get("params")
        params = dict(params) if isinstance(params, Mapping) else job_params(row)
        step_id = str(row.get("step_id") or "")
        label = str(row.get("label") or step_id)
        if settings_unknown(params):
            return f"{'Training run' if step_id == 'ensemble_train' else label}, settings not recorded"
        if step_id == "ensemble_train":
            return self._training(params) or label
        return run_summary.other_step_summary(step_id, params) or label

    def _values(self, params: Mapping[str, Any], name: str, index: int) -> dict[str, Any]:
        """The resolved settings of model ``index`` of a job."""
        mode = str(params.get("mode") or "add")
        own = task_values(params, index)
        if mode == "continue":
            created = self.creators.get(_member(name))
            if created is None:
                return {}
            # A continued model keeps its network and the settings marked as kept; the run decides the rest.
            own = {**created, **{key: value for key, value in own.items()
                                 if key in FACTS and GROUP_OF[key] != "network" and not FACTS[key].kept
                                 and not is_blank(value)}}
        if mode != "add":
            network = self.recipes.get(_member(name)) or {}
            if mode == "fork":      # the weights bring the network, whatever the form said
                own = {key: value for key, value in own.items() if GROUP_OF.get(key) != "network"}
            own |= {key: value for key, value in network.items()
                    if GROUP_OF.get(key) == "network" and value is not None}
        return own

    def _training(self, params: Mapping[str, Any]) -> str:
        names = trained_names(params)
        mode = str(params.get("mode") or "add")
        values = [self._values(params, name, i) for i, name in enumerate(names)]
        kinds = [run_summary.network_of(entry) for entry in values]
        parts = []
        if names:
            kind = kinds[0] if len(set(kinds)) == 1 else None
            noun = run_summary.KIND_NAMES.get(kind or "", "Model" if len(names) == 1 else "Models")
            parts.append(f"{noun} {run_summary.model_numbers(names)}")
        elif count := tolerant.as_int(params.get("count") or params.get("n_members")):
            parts.append(f"{count} new model{'' if count == 1 else 's'}")
        parts += [text for text in (_run_length(params, values),) if text]
        if mode == "fork" and (source := str(params.get("fork_from") or "").strip().rstrip("/")):
            parts.append(f"from {run_summary.model_numbers([_member(source.rsplit('/', 1)[-1])])}")
        each = [run_summary.differences(kind, entry) if kind else {}
                for kind, entry in zip(kinds, values, strict=True)]
        if each:
            common = [text for name, text in each[0].items() if all(d.get(name) == text for d in each)]
            varying = list(dict.fromkeys(run_summary.WORDS.get(name, name.replace("_", " "))
                                         for d in each for name, text in d.items()
                                         if any(other.get(name) != text for other in each)))
            # What no model can train with any more is not in the recipe, so it is named after the rest.
            retired = [_retired_words(params, i) for i in range(len(each))]
            gone = [text for text in retired[0] if all(text in other for other in retired)]
            varying += [name for name in dict.fromkeys(name for found in retired
                                                       for text, name in found.items() if text not in gone)
                        if name not in varying]
            if varying:
                common.append(f"models differ in {', '.join(varying)}")
            if common:
                parts.append(run_summary.listed(common))
            parts += [", ".join(gone)] if gone else []
        return " · ".join(parts)


def _retired_words(params: Mapping[str, Any], index: int) -> dict[str, str]:
    """``{words: setting}`` of what model ``index`` trained with that no model can have any more."""
    values = {key: value for key, value in task_values(params, index).items() if key != "member_spec"}
    return dict(run_summary.retired_words(item) for item in _retired_settings(values))


def _member(name: Any) -> str:
    try:
        return ensemble_registry.member_name(name)
    except ValueError:
        return str(name)


def _run_length(params: Mapping[str, Any], values: Sequence[Mapping[str, Any]]) -> str:
    """How long the run trains; empty when the log does not say."""
    if str(params.get("mode") or "add") == "continue":
        if params.get("continue_basis") == "target":
            steps = tolerant.as_int(params.get("target_steps"))
            return f"continued to {run_summary.step_count(steps)} steps" if steps else "continued"
        steps = tolerant.as_int(params.get("extra_steps"))
        return f"+{run_summary.step_count(steps)} steps" if steps else "continued"
    found = {tolerant.as_int(entry.get("steps") or params.get("steps")) for entry in values or [params]}
    lengths = sorted(steps for steps in found if steps)
    return f"{'/'.join(map(run_summary.step_count, lengths))} steps" if lengths else ""


def known_member_names(reg: dict) -> set[str]:
    """The names that the registry has seen: active, registered universal or
    tombstoned."""
    return (set(reg["active"]) | set(reg["universal"])
            | {str(t.get("name")) for t in reg["archived"]})


def unregistered_universal_names(base: str, jobs: list[dict] | None = None) -> list[str]:
    """:func:`ledger_universal_names` that the registry has never seen
    (sorted): models that are only on FASRC, which the mirror would otherwise
    copy and the registry then list as active members."""
    reg = ensemble_registry.load_registry(base)
    return sorted(ledger_universal_names(jobs, base=base) - known_member_names(reg))


def train_command_preview(form: dict) -> dict:
    """What an ``ensemble_train`` submit with this form would run, without
    touching FASRC: the member names it would allocate (from the local
    registry, tombstones never reused), the array shape and the
    ``train_ensemble.py`` argv. Raises :class:`ValueError` (a
    ``TaskParamError`` included) for a form the submit would refuse.

    Beside the command it gives the resolved settings of each model
    (``models``), what differs (``comparison``) from the recipe, from the
    models' own runs (continue) or from the job ``compare_to`` names, and the
    flags of the command that a model overrides or does not read."""
    step = STEP_REGISTRY.get("ensemble_train")
    form = dict(form)
    against = str(form.pop("compare_to", "") or "").strip()      # not a setting: the argv never sees it
    params = job_config.with_fasrc_params(step.step_id, step.fill_task_params(form))
    blank_seed = str(params.get("base_seed", "")).strip() in ("", "-1")
    prepared = step.prepare_params(params)
    star = bool(prepared.pop("_star_prior_json", None))
    if star:
        prepared["_star_prior_file"] = "logs/pipeline/<job>.star-population.<sha>.json"
    if blank_seed:
        prepared["base_seed"] = ""
    command = step.build_command(prepared)
    names = trained_names(prepared)
    array = step.array_shape(prepared)
    jobs = training_jobs(summaries=False)
    resolver = _Resolver(jobs)
    models = resolver.models(prepared, names)
    if str(prepared.get("mode") or "add") == "continue":
        for model in models:
            model["from_step"] = _resume_step(model["name"])
    return {"ok": True, "mode": str(prepared.get("mode") or "add"),
            "member_names": names, "count": len(names),
            "array": ({"tasks": array[0], "max_parallel": array[1]} if array else None),
            "command": ["python", *command],
            "command_text": shlex.join(["python", *command]),
            "base_seed": None if blank_seed else prepared.get("base_seed"),
            "star_prior": star,
            "params": {k: v for k, v in prepared.items() if not str(k).startswith("_")},
            "models": models,
            "comparison": resolver.comparison(prepared, models, against),
            "overridden": _overridden_flags(prepared, command),
            "unread": _unread_flags(prepared, command),
            "test_limits": ({"max_seconds": GPU_TEST_MAX_TIME_S, "cpus_per_gpu": GPU_TEST_MAX_CPUS_PER_GPU}
                            if step.test_partition == GPU_TEST_PARTITION else None)}


def _resume_step(name: str) -> int | None:
    """The step a continued model resumes from, as the training script reads it from its checkpoint; None
    without one on this machine."""
    folder = os.path.join(locations.ensemble_dir(), _member(name))
    return checkpoint_step(folder) if checkpoint_exists(folder) else None


def _before_value(name: str, old: Mapping[str, Any]) -> str | None:
    """What an earlier model had for a setting: what was recorded, else what a missing record means; None
    where nothing tells. Today's default is never taken for it."""
    if name in old["recorded"]:
        return old["values"][name]
    facts = FACTS[name]
    if facts.absent is not None:
        return _value_text(name, facts.absent)
    # A blank of such a setting means the same in every run.
    if setting_default(name) is None and facts.stands_for is not None:
        return write_setting(facts.stands_for)
    return None


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _value_text(name: str, raw: Any) -> str:
    """``raw`` as the recipe writes it; blank is the default, or what stands for no value."""
    if is_blank(raw) or raw == []:
        value = setting_default(name)
        return write_setting(FACTS[name].stands_for if value is None else value)
    try:
        return write_setting(tolerant.truthy(raw) if setting_type(name) is bool else read_setting(name, raw))
    except ValueError:
        return str(raw)


def _overridden_flags(params: Mapping[str, Any], command: Sequence[str]) -> list[str]:
    """The flags of the run that the ``member_spec`` of a model gives another value."""
    entries = _spec_entries(params)
    return [_flag(name) for name in FLAG_SETTINGS if _flag(name) in command and any(
        name in entry and _value_text(name, entry[name]) != _value_text(name, params.get(name))
        for entry in entries)]


def _unread_flags(params: Mapping[str, Any], command: Sequence[str]) -> list[str]:
    """The flags that a continued model does not read: it keeps what it was trained with."""
    if str(params.get("mode") or "add") != "continue":
        return []
    return [_flag(name) for name in FLAG_SETTINGS if _flag(name) in command and FACTS[name].kept]


class _Resolver:
    """The settings each model of a job trains with, from the form or the job log; a continued model is read
    from its local ``origin.json`` first, as the training script does."""

    def __init__(self, jobs: Sequence[dict]) -> None:
        self.jobs = list(jobs)
        self.log = Summaries(self.jobs)
        self.own = _own_ledger_recipes(self.jobs)

    def _network(self, name: str) -> dict[str, Any]:
        found = _source_inherited(_member(name), self.own, locations.ensemble_dir(), frozenset())
        return {key: value for key, value in (found or {}).items() if value is not None}

    def _recorded(self, name: str) -> dict[str, Any]:
        """What the model's own ``origin.json`` records, name to value: its settings and those of its run.
        Empty without the file, or for a model that no version can train any more."""
        origin, _problem = model_details.listed_origin(os.path.join(locations.ensemble_dir(), _member(name)))
        if not origin:
            return {}
        try:
            return recorded_settings(origin) | run_wide_settings(origin)
        except ValueError:
            return {}

    def _continued(self, params: Mapping[str, Any], name: str, index: int) -> dict[str, Any]:
        """A continued model as the training script resolves it from its ``origin.json``: what it keeps wins,
        the run gives the rest, and a setting of the whole run that the run leaves out is the model's own.
        Empty without the file."""
        recorded = self._recorded(name)
        if not recorded:
            return {}
        given = {key: value for key, value in task_values(params, index).items()
                 if key in FACTS and GROUP_OF[key] != "network" and not is_blank(value)}
        run_wide = {key: value for key, value in recorded.items() if FACTS[key].recorded is Recorded.RUN_WIDE}
        entries = _spec_entries(params)
        override = entries[index] if index < len(entries) else {}
        kept = {key: value for key, value in recorded.items() if GROUP_OF[key] == "network"
                or (FACTS[key].kept and keeps_recorded(key, recorded, override))}
        return run_wide | given | kept

    def _raw(self, params: Mapping[str, Any], name: str, index: int) -> tuple[dict[str, Any], bool]:
        """``(settings as recorded or given, whether the model's own are known)``."""
        mode = str(params.get("mode") or "add")
        if mode == "add":
            return task_values(params, index), True
        if mode == "fork":
            values = {key: value for key, value in task_values(params, index).items()
                      if GROUP_OF.get(key) != "network"}
            network = self._network(str(params.get("fork_from") or "").strip().rstrip("/").rsplit("/", 1)[-1])
            return values | network, bool(network)
        if values := self._continued(params, name, index):
            return {**self._network(name), **values}, True
        if values := self.log._values(params, name, index):
            return {**self._network(name), **values}, True
        run = {key: value for key, value in task_values(params, index).items()
               if key in FACTS and not FACTS[key].kept and not is_blank(value)}
        return run | self._network(name), False

    def _model(self, params: Mapping[str, Any], name: str, index: int) -> dict[str, Any]:
        raw, known = self._raw(params, name, index)
        values: dict[str, str] = {}
        recorded: list[str] = []
        for key in FLAG_SETTINGS:
            given = not is_blank(raw.get(key))
            # A setting whose switch is off does nothing, and of an unknown model only what is given counts.
            switch = FACTS[key].switch
            off = switch and switch != key and _value_text(switch, raw.get(switch)) in ("", "0", "off")
            if off or not (known or given):
                continue
            values[key] = _value_text(key, raw.get(key))
            recorded += [key] if given else []
        return {"name": name, "known": known, "network": run_summary.network_of(raw),
                "values": values, "recorded": recorded}

    def models(self, params: Mapping[str, Any], names: Sequence[str]) -> list[dict[str, Any]]:
        return [self._model(params, name, i) for i, name in enumerate(names)]

    def _before(self, params: Mapping[str, Any], models: Sequence[dict], against: str
                ) -> tuple[str, str | None, list[dict[str, str | None] | None]]:
        """``(what each model is compared with, the job, its values)``; a value of None is not known."""
        job = next((j for j in self.jobs if against and j["jobid"] == against and j["mode"]), None)
        mode = str(params.get("mode") or "add")
        if job:
            earlier = self.models(job["params"], job["member_names"] or [""])
            picked = [earlier[i] if i < len(earlier) else earlier[0] for i in range(len(models))]
            return "job", job["jobid"], [
                {key: _before_value(key, old) for key in model["values"]} if old["known"] else None
                for model, old in zip(models, picked, strict=True)]
        if mode == "continue":
            found = []
            for model in models:
                made = self._recorded(model["name"]) or self.log.creators.get(_member(model["name"]))
                if not made:
                    found.append(None)
                    continue
                old = self._model({**made, "mode": "add", "member_spec": ""}, model["name"], 0)
                found.append({key: _before_value(key, old) for key in model["values"]})
            return "own", None, found
        found = []
        for model in models:
            if not model["network"]:
                found.append(None)
                continue
            recipe = recipe_of(model["network"]).settings()
            found.append({key: _value_text(key, recipe.get(key)) for key in FLAG_SETTINGS
                          if mode == "add" or GROUP_OF[key] != "network"})
        return "recipe", None, found

    def comparison(self, params: Mapping[str, Any], models: Sequence[dict], against: str) -> dict[str, Any]:
        """The settings that differ: ``rows`` of ``{setting, before, after, config, models}`` (``models``
        indexes into the preview's ``models``) and ``unknown``, the models with nothing to compare with."""
        basis, jobid, befores = self._before(params, models, against)
        skipped = {"seed", "steps"} if str(params.get("mode") or "add") == "continue" else {"seed"}
        rows: dict[tuple[str, str | None, str], dict[str, Any]] = {}
        for index, (model, before) in enumerate(zip(models, befores, strict=True)):
            if before is None:
                continue
            for key, after in model["values"].items():
                old = before.get(key)
                if key in skipped or key not in before or old == after:
                    continue
                # A setting is recorded while it is on, so an unrecorded one that is off now says nothing.
                if old is None and after in ("", "0", "off"):
                    continue
                row = rows.setdefault((key, old, after), {
                    "setting": key, "before": old, "after": after, "config": key in CONFIG_SETTINGS,
                    "models": []})
                row["models"].append(index)
        return {"against": basis, "job": jobid, "rows": list(rows.values()),
                "unknown": [i for i, before in enumerate(befores) if before is None]}
