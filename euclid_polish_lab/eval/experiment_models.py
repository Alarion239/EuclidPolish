"""Which network each model spec of an experiment record stood for when it ran.

A record names specs, and ``production`` is whatever the registry named that day. New records say it
themselves (``resolved_models``, :func:`run_models`). For older ones it is read from what they store:
the label of the spec (``Production · Universal 257``) and, else, the sidecar of an output whose
fingerprint is the record's. Nothing is guessed from dates: what no file says is ``None``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish_lab.ensemble_registry import member_fingerprint, member_name
from euclid_polish_lab.eval.stored_models import (
    locations,
    model_list,
    model_specs,
    output_store,
    score_store,
)

#: A production label as records store it, and what follows "Production · ".
_PRODUCTION_LABEL = re.compile(r"^Production · (?P<what>.+)$")
_ONE_NETWORK = re.compile(r"^(?:Universal|Member) (?P<number>\d+)(?:·psnr)?$")
_NUMBERED = (model_specs.MEMBER_PREFIX, model_specs.UNIVERSAL_PREFIX)


@dataclass(frozen=True)
class Production:
    """The production model now: its folder name, the fingerprint of its spec and the training step of the
    checkpoint it serves (``None`` when no score of this checkpoint records it)."""

    name: str | None
    fingerprint: str | None
    served_step: int | None = None


def current_production() -> Production:
    """Read once for a list of records."""
    name = model_list.production_model_name()
    return Production(name, model_list.production_spec().fingerprint, _served_step(name))


def _served_step(name: str | None) -> int | None:
    if name is None:
        return None
    entry = score_store.read_scores()["models"].get(name) or {}
    folder = os.path.join(locations.ensemble_dir(), name)
    if not entry or entry.get("fingerprint") != member_fingerprint(folder):
        return None
    return tolerant.as_int(entry.get("served_step"))


def _member_of(label: str) -> str:
    """``"257·psnr"`` / ``"257@2000000"`` → ``"member_257"``."""
    if model_specs.is_milestone_label(label):
        return model_specs.milestone_of(label)[0]
    return member_name(label)


def run_models(specs: Sequence[model_list.ModelSpec]) -> dict[str, str]:
    """``{spec: member name}`` of the networks a run is about to use, for its record."""
    return {item.spec: _member_of(item.reads[0]) for item in specs if len(item.reads) == 1}


def _named_in_spec(spec: str) -> str | None:
    """The member a ``member:`` / ``universal:`` / ``milestone:`` spec names itself."""
    if spec.startswith(model_specs.MILESTONE_PREFIX):
        return model_specs.parse_milestone_spec(spec)[0]
    for prefix in _NUMBERED:
        if spec.startswith(prefix):
            return member_name(spec.removeprefix(prefix))
    return None


def _sidecar_member(record: Mapping[str, Any], spec: str, fingerprint: str) -> str | None:
    """The one network of a stored output of this record's checkpoint (a later run may have
    replaced an output, so only an equal fingerprint counts)."""
    for ref in record.get("tiles") or []:
        source, _, identifier = str(ref).partition("/")
        meta = output_store.list_outputs(source, identifier).get(spec) or {}
        labels = meta.get("member_labels") or []
        if meta.get("fingerprint") == fingerprint and len(labels) == 1:
            return _member_of(str(labels[0]))
    return None


def _production_run(record: Mapping[str, Any], spec: str, now: Production) -> tuple[str | None, bool | None]:
    """``(member, is the current production)`` of a ``production`` spec."""
    fingerprint = (record.get("fingerprints") or {}).get(spec)
    model_id = (record.get("resolved_models") or {}).get(spec)
    combined = False
    if model_id is None:
        label = _PRODUCTION_LABEL.match(str((record.get("model_labels") or {}).get(spec) or ""))
        network = _ONE_NETWORK.match(label["what"]) if label else None
        if network:
            model_id = member_name(network["number"])
        else:
            combined = label is not None     # it names what ran, and that was not one network
            if fingerprint:
                model_id = _sidecar_member(record, spec, str(fingerprint))
    if fingerprint and fingerprint == now.fingerprint:
        return model_id or now.name, True
    if model_id is None:
        return None, False if combined and now.name else None
    return model_id, _same_checkpoint(model_id, fingerprint, now)


def _same_checkpoint(model_id: str, fingerprint: Any, now: Production) -> bool | None:
    """Whether a run of ``model_id`` used the checkpoint that is production now."""
    if now.name is None:
        return None
    if model_id != now.name:
        return False
    if not fingerprint or not now.fingerprint:
        return None
    return fingerprint == now.fingerprint       # False: retrained since


def _milestone_is_current(spec: str, now: Production) -> bool | None:
    """Whether a kept step is the checkpoint that production serves: the last one of a model is."""
    member, step = model_specs.parse_milestone_spec(spec)
    if now.name is None:
        return None
    if member != now.name:
        return False
    return None if now.served_step is None else step == now.served_step


def _resolve(record: Mapping[str, Any], spec: str, now: Production) -> dict[str, Any]:
    if spec == model_specs.SPEC_PRODUCTION:
        model_id, current = _production_run(record, spec, now)
    elif model_specs.spec_kind(spec) in model_specs.COMBINATION_KINDS:
        model_id, current = None, False if now.name else None
    else:
        model_id = _named_in_spec(spec)
        if model_id is None:
            current = None
        elif spec.startswith(model_specs.MILESTONE_PREFIX):
            current = _milestone_is_current(spec, now)
        else:
            current = _same_checkpoint(model_id, (record.get("fingerprints") or {}).get(spec), now)
    return {"model_id": model_id, "current_production": current}


def resolved(record: Mapping[str, Any], now: Production) -> dict[str, dict[str, Any]]:
    """``{spec: {model_id, current_production}}`` for every spec of a record; each value is
    ``None`` when no file of the record says it."""
    return {str(spec): _resolve(record, str(spec), now) for spec in record.get("models") or []}
