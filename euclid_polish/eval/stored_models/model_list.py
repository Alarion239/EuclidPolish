"""Every model that can run here, as specs with what they read and whether they are available."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from euclid_polish import ensemble_registry
from euclid_polish.ensemble_registry import member_fingerprint
from euclid_polish.eval.stored_models import checkpoints, locations, milestones, model_details, model_specs
from euclid_polish.io import tolerant


@dataclass(frozen=True)
class ModelSpec:
    """One runnable (or explained-unavailable) network.

    ``reads`` holds the label of the checkpoint that the spec runs and
    ``member_fingerprints`` its fingerprint; both are empty when production is
    not chosen."""

    spec: str
    kind: str                       # production | member | universal | milestone
    label: str
    reads: tuple[str, ...]
    available: bool
    reason: str | None = None
    fingerprint: str | None = None
    member_fingerprints: tuple[str | None, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return model_specs.spec_slug(self.spec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec, "kind": self.kind, "label": self.label,
            "slug": self.slug,
            "members": list(self.reads),
            "member_names": [model_specs.member_name(label) for label in self.reads],
            "reads": list(self.reads),
            "n_members": len(self.reads),
            "available": self.available, "reason": self.reason,
            "fingerprint": self.fingerprint,
            "member_fingerprints": list(self.member_fingerprints),
            "details": dict(self.details),
        }


def production_model_name() -> str | None:
    """The universal model that is production (``"member_279"``), ``None`` while none is chosen."""
    return ensemble_registry.production_name(locations.ensemble_dir())


def _network_spec(spec: str, kind: str, label: str, checkpoint: str, fingerprint: str | None, *,
                  reason: str | None, details: Mapping[str, Any], hashed_as: str | None = None) -> ModelSpec:
    """The spec of one network; ``reason`` says why it cannot run. Its
    fingerprint is the one of the kind ``hashed_as`` (default its own)."""
    return ModelSpec(
        spec, kind, label, (checkpoint,), reason is None, reason=reason,
        fingerprint=(checkpoints.spec_fingerprint(hashed_as or kind, checkpoint, fingerprint)
                     if reason is None else None),
        member_fingerprints=(fingerprint,), details=details)


def _production_spec() -> ModelSpec:
    """``production``: the universal model that the registry names."""
    name = production_model_name()
    if name is None:
        return ModelSpec(model_specs.SPEC_PRODUCTION, "production", "Production", (), False,
                         reason="no model is production — choose one in Models › Universal")
    checkpoint = model_specs.member_label(name)
    universal_spec = f"{model_specs.UNIVERSAL_PREFIX}{name}"
    fingerprint = checkpoints.member_fingerprints([checkpoint]).get(checkpoint)
    folder = os.path.join(locations.ensemble_dir(), name)
    reason = (checkpoints.unrunnable_reason(folder, fingerprint)
              if checkpoint in checkpoints.registered_universal_labels()
              else f"{name} is no longer a registered universal model")
    return _network_spec(
        model_specs.SPEC_PRODUCTION, "production", f"Production · {model_specs.spec_label(universal_spec)}",
        checkpoint, fingerprint, hashed_as="universal",
        reason=None if reason is None else f"production model {name}: {reason}",
        details={**model_details.member_details(checkpoint, ensemble_registry.UNIVERSAL_CLASS),
                 "universal": True, "model_spec": universal_spec, "member": name})


def _member_specs() -> list[ModelSpec]:
    """One spec per active member of the registry."""
    active = checkpoints.active_member_labels()
    fingerprints = checkpoints.member_fingerprints(active)
    out = []
    for checkpoint in active:
        spec = f"{model_specs.MEMBER_PREFIX}{model_specs.member_name(checkpoint)}"
        out.append(_network_spec(
            spec, "member", model_specs.spec_label(spec), checkpoint, fingerprints.get(checkpoint),
            reason=None if fingerprints.get(checkpoint) else "member has no checkpoint",
            details=model_details.member_details(checkpoint, ensemble_registry.MEMBER_CLASS)))
    return out


def _universal_specs() -> list[ModelSpec]:
    """One spec per registered universal model, on disk or not."""
    universal = checkpoints.registered_universal_labels()
    fingerprints = checkpoints.member_fingerprints(universal)
    out = []
    for checkpoint in universal:
        name = model_specs.member_name(checkpoint)
        spec = f"{model_specs.UNIVERSAL_PREFIX}{name}"
        out.append(_network_spec(
            spec, "universal", model_specs.spec_label(spec), checkpoint, fingerprints.get(checkpoint),
            reason=checkpoints.unrunnable_reason(os.path.join(locations.ensemble_dir(), name),
                                                 fingerprints.get(checkpoint)),
            details=model_details.member_details(checkpoint, ensemble_registry.UNIVERSAL_CLASS)))
    return out


def _milestone_specs() -> list[ModelSpec]:
    """One spec per pulled milestone (:func:`.milestones.local_steps`), by
    member then step; ``details`` = the member's recipe and the step."""
    out = []
    for member in milestones.local_members():
        origin = model_details.read_origin(str(milestones.local_root() / member)) or {}
        for step in milestones.local_steps(member):
            checkpoint = model_specs.milestone_label(member, step)
            fingerprint = member_fingerprint(checkpoints.milestone_dir(checkpoint))
            spec = model_specs.milestone_spec(member, step)
            out.append(_network_spec(
                spec, "milestone", model_specs.spec_label(spec), checkpoint, fingerprint,
                reason=None if fingerprint else "milestone has no checkpoint",
                details={"milestone": True, "member": member, "step": step,
                         "target_steps": tolerant.as_int(origin.get("target_steps")),
                         "num_res_blocks": tolerant.as_int(origin.get("num_res_blocks"))}))
    return out


def list_specs() -> list[ModelSpec]:
    """Every model spec: production, each active member, each registered
    universal model and each pulled milestone (unavailable ones carry a
    ``reason``). Read-only; opens no checkpoint, so it needs no TensorFlow."""
    return [_production_spec(), *_member_specs(), *_universal_specs(), *_milestone_specs()]


def panel_specs(specs: Sequence[ModelSpec] | None = None) -> list[ModelSpec]:
    """The specs the web panel lists (:func:`.model_specs.is_panel_spec`), in catalog order."""
    return [item for item in (list_specs() if specs is None else specs)
            if model_specs.is_panel_spec(item.spec)]


def resolve_spec(spec: str, specs: Sequence[ModelSpec] | None = None) -> ModelSpec:
    """The catalog entry of one spec (:class:`KeyError` when unknown)."""
    wanted = model_specs.canonical_spec(spec)
    for item in (list_specs() if specs is None else specs):
        if item.spec == wanted:
            return item
    raise KeyError(f"unknown model spec {wanted!r}")


def current_fingerprints(specs: Sequence[ModelSpec] | None = None) -> dict[str, str | None]:
    """``{spec: fingerprint}`` now (``None`` for unavailable specs)."""
    return {item.spec: item.fingerprint for item in (list_specs() if specs is None else specs)}


def needed_members(specs: Iterable[ModelSpec]) -> list[str]:
    """The checkpoints the specs run, each once, first-use order."""
    return list(dict.fromkeys(label for item in specs for label in item.reads))


def production_summary(specs: Sequence[ModelSpec] | None = None) -> dict[str, Any]:
    """What production is: ``{kind: "universal", spec (the model it runs:
    "universal:member_279"), name, label, available, reason}``; ``kind`` and
    ``name`` are ``None`` and ``spec`` is ``"production"`` while none is chosen."""
    production = resolve_spec(model_specs.SPEC_PRODUCTION, specs)
    name = production_model_name()
    chosen = name is not None
    spec = f"{model_specs.UNIVERSAL_PREFIX}{name}" if chosen else model_specs.SPEC_PRODUCTION
    return {"kind": "universal" if chosen else None, "spec": spec, "name": name,
            "label": model_specs.spec_label(spec) if chosen else production.label,
            "available": production.available, "reason": production.reason}


def catalog_payload() -> dict[str, Any]:
    """``GET /api/models``: production and the models the panel lists
    (:func:`panel_specs`)."""
    specs = list_specs()
    production = production_summary(specs)
    return {
        "regime": "starfull",
        "production_kind": production["kind"],
        "production": production,
        "first_model": model_specs.PANEL_FIRST_MODEL,
        "models": [item.to_dict() for item in panel_specs(specs)],
    }
