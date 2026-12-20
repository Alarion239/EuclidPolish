"""The text names of models: a spec says which model to run, a label which checkpoint it loads.

``production`` · ``universal:member_NNN`` · ``member:member_NNN`` · ``milestone:member_NNN@STEP``.
Stored outputs also name ``mean``, ``rbf`` and ``gate:<variant>``, which combined several networks: those
specs are read so that the outputs still open, and no model answers to them. Nothing here looks at the disk.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

SPEC_PRODUCTION = "production"
MEMBER_PREFIX = "member:"
MILESTONE_PREFIX = "milestone:"
UNIVERSAL_PREFIX = "universal:"

#: Specs of stored outputs that no model of today makes.
SPEC_MEAN = "mean"
SPEC_RBF = "rbf"
GATE_PREFIX = "gate:"
_GATE_DIR_PREFIX = "spatial_gate_"
#: The gate variant that was production, so its outputs are stored as production's.
_PRODUCTION_GATE = "combiner"

#: The first model the web panel lists: the specialist members and the
#: universal models before it are left out of every list.
PANEL_FIRST_MODEL = 257

_MEMBER_DIGITS = re.compile(r"^\d{1,6}$")
_VARIANT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_MILESTONE_SPEC = re.compile(r"^(?:member_)?(\d{1,6})@(\d{1,12})$")
_MILESTONE_LABEL = re.compile(r"^(\d{1,6})@(\d{1,12})$")


def member_name(label: str) -> str:
    """``"170·psnr"`` → ``"member_170"``."""
    return "member_" + str(label).split("·")[0].removeprefix("member_")


def member_label(name: str) -> str:
    """``"member_170"`` → ``"170·psnr"``."""
    return str(name).removeprefix("member_").split("·")[0] + "·psnr"


def milestone_label(member: str, step: int) -> str:
    """``("member_257", 2000000)`` → ``"257@2000000"``."""
    return f"{str(member).removeprefix('member_')}@{int(step)}"


def is_milestone_label(label: str) -> bool:
    return bool(_MILESTONE_LABEL.fullmatch(str(label)))


def milestone_of(label: str) -> tuple[str, int]:
    """``"257@2000000"`` → ``("member_257", 2000000)``."""
    match = _MILESTONE_LABEL.fullmatch(str(label))
    if not match:
        raise ValueError(f"not a milestone label: {label!r}")
    return f"member_{match.group(1)}", int(match.group(2))


def milestone_spec(member: str, step: int) -> str:
    """``("member_257", 200000)`` → ``"milestone:member_257@200000"``."""
    return f"{MILESTONE_PREFIX}{member_name(member)}@{int(step)}"


def parse_milestone_spec(spec: str) -> tuple[str, int]:
    """``"milestone:member_257@200000"`` → ``("member_257", 200000)``; ValueError for any other spec."""
    label = spec_member_label(spec)
    if label is None or not is_milestone_label(label):
        raise ValueError(f"not a milestone spec (milestone:member_<N>@<step>): {spec!r}")
    return milestone_of(label)


def step_text(step: int) -> str:
    """``200000`` → ``0.2M``, ``15000000`` → ``15M``, ``50000`` → ``50k``."""
    if step >= 100_000:
        return f"{step / 1e6:.2f}".rstrip("0").rstrip(".") + "M"
    return f"{step // 1000}k" if step >= 1000 else str(step)


def _numbered_spec(raw: str, text: str, prefix: str) -> str:
    """``<prefix>member_<N>`` from any spelling of the member after ``prefix``."""
    name = text[len(prefix):].strip().removeprefix("member_").split("·")[0]
    if not _MEMBER_DIGITS.fullmatch(name):
        kind = prefix.removesuffix(":")
        raise ValueError(f"bad {kind} spec {raw!r} (use {prefix}member_<N>)")
    return f"{prefix}member_{name}"


def canonical_spec(raw: str) -> str:
    """Normalise a spec string (aliases: ``member:170``, ``member:170·psnr``,
    ``universal:211``, ``universal:211·psnr``, ``gate:spatial_gate_26m``);
    :class:`ValueError` when malformed."""
    text = str(raw or "").strip()
    lower = text.lower()
    if lower in (SPEC_PRODUCTION, SPEC_MEAN, SPEC_RBF):
        return lower
    if lower.startswith(MEMBER_PREFIX):
        return _numbered_spec(raw, text, MEMBER_PREFIX)
    if lower.startswith(UNIVERSAL_PREFIX):
        return _numbered_spec(raw, text, UNIVERSAL_PREFIX)
    if lower.startswith(MILESTONE_PREFIX):
        match = _MILESTONE_SPEC.fullmatch(text[len(MILESTONE_PREFIX):].strip())
        if not match:
            raise ValueError(f"bad milestone spec {raw!r} (use milestone:member_<N>@<step>)")
        return f"{MILESTONE_PREFIX}member_{match.group(1)}@{int(match.group(2))}"
    if lower.startswith(GATE_PREFIX):
        name = text[len(GATE_PREFIX):].strip().removeprefix(_GATE_DIR_PREFIX)
        if name == _PRODUCTION_GATE:
            return SPEC_PRODUCTION
        if not _VARIANT_NAME.fullmatch(name):
            raise ValueError(f"bad gate spec {raw!r} (use gate:<variant>)")
        return f"{GATE_PREFIX}{name}"
    raise ValueError(
        f"unknown model spec {raw!r}: use production, universal:<name>, member:<name> or "
        "milestone:<name>@<step>")


def parse_specs(raw: str | Iterable[str]) -> list[str]:
    """Canonical, de-duplicated specs from a comma list (order kept)."""
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for item in items:
        if not str(item).strip():
            continue
        spec = canonical_spec(item)
        if spec not in out:
            out.append(spec)
    return out


def spec_slug(spec: str) -> str:
    """Filesystem-safe name of a canonical spec (``gate:26m`` → ``gate-26m``,
    ``universal:member_211`` → ``universal-member_211``,
    ``milestone:member_257@200000`` → ``milestone-member_257-200000``)."""
    return canonical_spec(spec).replace(":", "-").replace("@", "-")


_PREFIX_KINDS = ((MEMBER_PREFIX, "member"), (GATE_PREFIX, "gate"),
                 (UNIVERSAL_PREFIX, "universal"), (MILESTONE_PREFIX, "milestone"))


def spec_kind(spec: str) -> str:
    """The kind of a canonical spec (``production`` | ``mean`` | ``rbf`` |
    ``member`` | ``gate`` | ``universal`` | ``milestone``); an unknown spec is
    its own kind."""
    text = str(spec)
    return next((kind for prefix, kind in _PREFIX_KINDS if text.startswith(prefix)), text)


def spec_member_label(spec: str) -> str | None:
    """The ``NN·psnr`` label a ``member:`` / ``universal:`` spec runs, the
    ``NN@step`` label of a ``milestone:`` spec (``None`` for every other
    spec, a malformed one included)."""
    try:
        text = canonical_spec(spec)
    except ValueError:
        return None
    if text.startswith(MILESTONE_PREFIX):
        member, step = text[len(MILESTONE_PREFIX):].split("@")
        return milestone_label(member, int(step))
    for prefix in (MEMBER_PREFIX, UNIVERSAL_PREFIX):
        if text.startswith(prefix):
            return member_label(text[len(prefix):])
    return None


def spec_label(spec: str) -> str:
    """The catalogue label of a ``member:`` / ``universal:`` spec
    (``Member 170·psnr``, ``Universal 211``) — also for one no longer in the
    catalogue; any other spec is its own label."""
    label = spec_member_label(spec)
    if label is None:
        return canonical_spec(spec)
    if is_milestone_label(label):
        member, step = milestone_of(label)
        return f"Milestone {member.removeprefix('member_')} @ {step_text(step)}"
    if spec_kind(canonical_spec(spec)) == "universal":
        return f"Universal {label.split('·')[0]}"
    return f"Member {label}"


def _model_number(text: str) -> int | None:
    """``member_257`` / ``257·psnr`` / ``universal:member_257`` /
    ``milestone:member_257@2000000`` → 257 (``None`` for no member)."""
    match = re.search(r"(?:member_|^|:)(\d{1,6})(?:·|@|$)", str(text))
    return int(match.group(1)) if match else None


def in_panel(name: str) -> bool:
    """Whether the web panel lists this model (a member name, label or spec):
    one numbered :data:`PANEL_FIRST_MODEL` or later."""
    number = _model_number(name)
    return number is not None and number >= PANEL_FIRST_MODEL


def is_panel_spec(spec: str) -> bool:
    """Whether the web panel lists a spec: production, or a universal model or
    milestone from :data:`PANEL_FIRST_MODEL` on."""
    return spec == SPEC_PRODUCTION or (
        spec.startswith((UNIVERSAL_PREFIX, MILESTONE_PREFIX)) and in_panel(spec))
