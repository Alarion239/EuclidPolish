"""The training jobs of the job log: which models they made, with which recipe, and the next command."""

from __future__ import annotations

import json
import os
import shlex

from euclid_polish import ensemble_registry
from euclid_polish.eval.stored_models import locations, model_details
from euclid_polish.io import tolerant
from euclid_polish.web import fasrc_jobs, job_config
from euclid_polish.web.fasrc_pipeline import REGISTRY as STEP_REGISTRY


def _split_names(raw) -> list[str]:
    return [t.strip() for t in str(raw or "").split(",") if t.strip()]


def training_jobs() -> list[dict]:
    """Every ``ensemble_train`` submission in the local job log (newest
    first), with the members it created or continued and its recipe."""
    try:
        rows = fasrc_jobs.JOBLOG.history_for_step("ensemble_train")
    except Exception:  # noqa: BLE001 — a missing/corrupt log is "no jobs"
        return []
    out = []
    for r in rows:
        try:
            params = json.loads(r.get("params_json") or "{}")
        except (TypeError, ValueError):
            params = {}
        if not isinstance(params, dict):
            params = {}
        mode = str(params.get("mode") or "add")
        names = _split_names(params.get("member_names")) or _split_names(params.get("members"))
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
            "partition": r.get("partition") or None,
            "gpu_util_mean": tolerant.finite(r.get("gpu_util_mean")),
            "mode": mode,
            "member_names": names,
            "steps": tolerant.as_int(params.get("steps")),
            "continue_basis": params.get("continue_basis"),
            "target_steps": tolerant.as_int(params.get("target_steps")),
            "extra_steps": tolerant.as_int(params.get("extra_steps")),
            "params": {k: v for k, v in params.items() if not str(k).startswith("_")},
        })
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


#: Recipe keys a fork takes from its SOURCE checkpoint, never from its own
#: params or ``member_spec`` (model.py's fork path copies the knees, the
#: output knee and the learned-knee head; the depth comes with the weights).
_FORK_INHERITED = ("asinh_knees", "output_knee", "learn_output_knee", "num_res_blocks")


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


def _own_job_recipe(job: dict, index: int) -> dict:
    """:func:`job_member_recipe` before a fork's source is resolved: the
    job's run-wide params overridden by the member's ``member_spec`` entry."""
    params = job.get("params") or {}
    spec = params.get("member_spec")
    if isinstance(spec, str):
        try:
            spec = json.loads(spec) if spec.strip() else None
        except ValueError:
            spec = None
    over = (spec[index] if isinstance(spec, list) and 0 <= index < len(spec)
            and isinstance(spec[index], dict) else {})

    def pick(key):
        value = over.get(key, params.get(key))
        return None if value == "" else value

    return {
        "asinh_knees": _knee_list(pick("asinh_knees")),
        "output_knee": tolerant.finite(pick("output_knee")),
        "learn_output_knee": tolerant.truthy(pick("learn_output_knee")),
        "num_res_blocks": tolerant.as_int(pick("num_res_blocks")),
        "steps": tolerant.as_int(params.get("steps")),
        "batch_size": tolerant.as_int(pick("batch_size")),
        "crops_per_field": tolerant.as_int(pick("crops_per_field")),
        "xla": tolerant.truthy(pick("xla")),
        "bf16": tolerant.truthy(pick("bf16")),
        "fork_from": _fork_source(job),
    }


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
    when present, else ``src``'s ledger recipe (itself resolved through a
    chain of forks); ``None`` for an unknown source or a cycle."""
    origin = model_details.read_origin(os.path.join(base, src))
    if isinstance(origin, dict):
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


def job_member_recipe(job: dict, index: int, *, jobs: list[dict] | None = None,
                      base: str | None = None) -> dict:
    """The recipe array task ``index`` of an ``ensemble_train`` job (a
    :func:`training_jobs` row) trained: the run-wide task params overridden by
    that member's ``member_spec`` entry, the way ``scripts/train_ensemble.py``
    applies them. Ledger spellings: ``learn_output_knee`` (the learned head;
    ``output_knee`` is then its starting value), ``xla``, ``bf16``. Keys:
    ``asinh_knees, output_knee, learn_output_knee, num_res_blocks, steps,
    batch_size, crops_per_field, xla, bf16, fork_from``.

    A FORK inherits its source's knees and depth (:data:`_FORK_INHERITED`):
    from the source's local ``origin.json`` (``base``, default the folder
    of the models) when present, else from the source's ledger recipe (``jobs``,
    default the local job log), followed through chains of forks."""
    recipe = _own_job_recipe(job, index)
    if not recipe["fork_from"]:
        return recipe
    own = _own_ledger_recipes(training_jobs() if jobs is None else jobs)
    return _resolve_fork(recipe, own, locations.ensemble_dir() if base is None else base, frozenset())


def ledger_member_recipes(jobs: list[dict] | None = None, *,
                          base: str | None = None) -> dict[str, dict]:
    """member name → the recipe (:func:`job_member_recipe`, forks resolved
    from their source) of the newest ``ensemble_train`` add/fork job that
    created it, from the local job log (continue jobs only resume a member;
    they never change its recipe)."""
    own = _own_ledger_recipes(training_jobs() if jobs is None else jobs)
    base = locations.ensemble_dir() if base is None else base
    return {name: _resolve_fork(recipe, own, base, frozenset({name}))
            for name, recipe in own.items()}


def ledger_universal_names(jobs: list[dict] | None = None, *,
                           base: str | None = None) -> set[str]:
    """Members the local job log says were created as UNIVERSAL models
    (:func:`~euclid_polish.ensemble_registry.is_universal_origin` of their
    recipe — a fork of a universal model is one), whatever the registry says
    about them now."""
    return {name for name, recipe in ledger_member_recipes(jobs, base=base).items()
            if ensemble_registry.is_universal_origin(recipe)}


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
    ``TaskParamError`` included) for a form the submit would refuse."""
    step = STEP_REGISTRY.get("ensemble_train")
    params = step.fill_task_params(dict(form))
    for key, value in job_config.fasrc_params_for("ensemble_train").items():
        params.setdefault(key, value)
    blank_seed = str(params.get("base_seed", "")).strip() in ("", "-1")
    prepared = step.prepare_params(params)
    star = bool(prepared.pop("_star_prior_json", None))
    if star:
        prepared["_star_prior_file"] = "logs/pipeline/<job>.star-population.<sha>.json"
    if blank_seed:
        prepared["base_seed"] = ""
    command = step.build_command(prepared)
    names = (_split_names(prepared.get("member_names"))
             or _split_names(prepared.get("members")))
    array = step.array_shape(prepared)
    return {"ok": True, "mode": str(prepared.get("mode") or "add"),
            "member_names": names, "count": len(names),
            "array": ({"tasks": array[0], "max_parallel": array[1]} if array else None),
            "command": ["python", *command],
            "command_text": shlex.join(["python", *command]),
            "base_seed": None if blank_seed else prepared.get("base_seed"),
            "star_prior": star,
            "params": {k: v for k, v in prepared.items() if not str(k).startswith("_")}}
