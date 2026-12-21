"""The one name of a model, as the console writes it (``workspaces/shared/modelName.ts`` on the page).

"EuclidPOLISH 279", "EuclidPOLISH 257 at 200k steps", or "257 @ 200k" where space is short. Production is
never a name: what made a production SR is named, and "production" stands beside it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from euclid_polish_lab.eval.stored_models import model_specs

_MODEL = re.compile(r"^(?:(?:universal|member):(?:member_)?|member_)(\d+)(?:·\w+)?$")
_MILESTONE = re.compile(r"^milestone:(?:member_)?(\d+)@(\d+)$")
_IN_A_LABEL = re.compile(r"(?:Universal|EuclidPOLISH) (\d+)")


def step_text(step: int) -> str:
    """200000 → "200k", 1005000 → "1.005M", 500 → "500". Never rounded: milestones must not share a name."""
    if step < 1000:
        return str(step)
    value, unit = (step / 1e6, "M") if step >= 1e6 else (step / 1e3, "k")
    text = repr(value)
    return f"{text.removesuffix('.0')}{unit}"


def model_name(spec: str, *, short: bool = False) -> str:
    """The name of the model a spec names; a spec that names no single model comes back unchanged."""
    milestone, model = _MILESTONE.match(spec), _MODEL.match(spec)
    found = milestone or model
    if found is None:
        return spec
    number = int(found.group(1))   # "09" is model 9, as on the page
    name = str(number) if short else f"EuclidPOLISH {number}"
    if milestone:
        step = step_text(int(milestone.group(2)))
        name += f" @ {step}" if short else f" at {step} steps"
    return name


def compact_name(spec: str) -> str:
    """The name where space is short: "257 @ 200k" for a milestone, else the whole name, since a bare
    number would not say that it is a model."""
    return model_name(spec, short=True) if _MILESTONE.match(spec) else model_name(spec)


def maker_of(spec: str, label: object, member_labels: object = None) -> str | None:
    """The model that made an SR saved under ``production``, as ``universal:member_NNN``; None when the
    record does not say. Another spec has its maker in its name."""
    if spec != model_specs.SPEC_PRODUCTION:
        return None
    if isinstance(member_labels, list | tuple) and len(member_labels) == 1:
        number = model_specs.model_number(str(member_labels[0]))
        if number is not None:
            return f"{model_specs.UNIVERSAL_PREFIX}member_{number}"
    found = _IN_A_LABEL.search(str(label or ""))
    return f"{model_specs.UNIVERSAL_PREFIX}member_{found.group(1)}" if found else None


def output_maker(spec: str, meta: Mapping[str, Any]) -> str | None:
    """:func:`maker_of` for the sidecar of a stored output."""
    return maker_of(spec, meta.get("label"), meta.get("member_labels"))
