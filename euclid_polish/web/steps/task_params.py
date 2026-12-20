"""The settings a step takes from its form: their types, limits and defaults."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

TaskParamType = Literal["int", "float", "str", "bool", "choice", "json"]
#: What an explicitly blank (empty/whitespace) submitted value means.
BlankPolicy = Literal["default", "unset"]
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"", "0", "false", "no", "off"})


class TaskParamError(ValueError):
    """A submitted task parameter does not satisfy its step's schema."""


@dataclass(frozen=True)
class TaskParam:
    """One step-specific knob its ``build_command`` reads from the form.

    ``/api/fasrc/steps/status`` publishes these so the SPA renders every
    step form generically; the submit route fills absent ones from
    ``default`` (:meth:`FASRCPipelineStep.fill_task_params`) and rejects
    values :meth:`parse` refuses. A ``default`` of ``None`` means "unset":
    the step then uses its own fallback (or omits the CLI flag).
    Resource fields and the knobs ``/config`` injects
    (``job_config.FASRC_STEP_PARAMS``) are deliberately not task params.

    ``blank`` says what an explicitly blank posted value means (a generic
    form posts ``""`` when the user clears a field): ``"default"`` — the
    same as absent, i.e. ``default`` — or ``"unset"``, for the few params
    whose help gives blank its own meaning ("blank = no cut"). A param
    whose ``default`` is ``None`` is unset when blank either way.
    """

    name: str
    type: TaskParamType
    default: Any = None
    help: str = ""
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] | None = None
    required: bool = False
    #: ``False`` for values resolved afresh at every submit when left blank
    #: (fresh-entropy seeds): the job DB stores the resolved number, and
    #: prefilling it would silently replay the previous run's seeds, so
    #: :meth:`FASRCPipelineStep.last_task_params` reports them as ``None``.
    prefill: bool = True
    blank: BlankPolicy = "default"

    def to_dict(self) -> dict[str, Any]:
        """The C5 wire shape (optional keys only when set)."""
        out: dict[str, Any] = {"name": self.name, "type": self.type,
                               "default": self.default, "help": self.help}
        if self.min is not None:
            out["min"] = self.min
        if self.max is not None:
            out["max"] = self.max
        if self.choices is not None:
            out["choices"] = list(self.choices)
        if self.required:
            out["required"] = True
        return out

    def _bad(self, raw: Any, why: str) -> TaskParamError:
        return TaskParamError(f"{self.name}: {why} (got {raw!r})")

    def _check_range(self, value: float, raw: Any) -> None:
        if not math.isfinite(value):
            raise self._bad(raw, "must be a finite number")
        if self.min is not None and value < self.min:
            raise self._bad(raw, f"must be ≥ {self.min:g}")
        if self.max is not None and value > self.max:
            raise self._bad(raw, f"must be ≤ {self.max:g}")

    def parse(self, raw: Any) -> Any:
        """Typed value of one (string) form value; raises :class:`TaskParamError`."""
        text = raw.strip() if isinstance(raw, str) else raw
        if self.type == "bool":
            if isinstance(text, bool):
                return text
            word = str(text).strip().lower()
            if word in _TRUE_WORDS:
                return True
            if word in _FALSE_WORDS:
                return False
            raise self._bad(raw, "must be a boolean (1/0, true/false)")
        if self.type == "int":
            try:
                number = float(text)
            except (TypeError, ValueError):
                raise self._bad(raw, "must be an integer") from None
            if not number.is_integer():
                raise self._bad(raw, "must be an integer")
            self._check_range(number, raw)
            return int(number)
        if self.type == "float":
            try:
                number = float(text)
            except (TypeError, ValueError):
                raise self._bad(raw, "must be a number") from None
            self._check_range(number, raw)
            return number
        if self.type == "choice":
            value = str(text)
            if self.choices is None or value not in self.choices:
                raise self._bad(raw, f"must be one of {list(self.choices or ())}")
            return value
        if self.type == "json":
            if not isinstance(text, str):
                return text
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise self._bad(raw, f"is not valid JSON ({exc.msg})") from None
        return str(text)

    def form_value(self, value: Any) -> str:
        """Serialise a typed value back to the string a form would post."""
        if self.type == "bool":
            return "1" if value else "0"
        if self.type == "json":
            return json.dumps(value, separators=(",", ":"))
        if self.type == "float" and float(value).is_integer():
            return str(int(value))
        return str(value)


def is_blank(value: Any) -> bool:
    """Whether a form gives no value: the field is absent or empty."""
    return value is None or (isinstance(value, str) and value.strip() == "")


def is_on(params: Mapping[str, Any], name: str) -> bool:
    """Whether a flag of a form is set; an absent or unknown word is not."""
    return str(params.get(name, "")).strip().lower() in _TRUE_WORDS


def given_options(params: Mapping[str, Any], options: Mapping[str, str]) -> list[str]:
    """The command-line options of the texts that a form gives, from parameter name to option."""
    out: list[str] = []
    for name, option in options.items():
        value = str(params.get(name) or "").strip()
        if value:
            out += [option, value]
    return out
