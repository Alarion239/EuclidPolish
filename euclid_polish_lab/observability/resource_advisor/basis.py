"""Which past runs a recommendation learns from."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from euclid_polish_lab.observability.resource_advisor.run_usage import RunUsage, newest_first
from euclid_polish_lab.observability.resource_advisor.step_profiles import Key, StepProfile

#: A match level needs this many usable runs to win outright.
MIN_LEVEL_RUNS = 3
#: Only the newest runs of the chosen level are used.
MAX_BASIS_RUNS = 20


LEVEL_EXACT = "exact"
LEVEL_SIMILAR = "similar"
LEVEL_STEP = "step"


@dataclass(frozen=True)
class Basis:
    level: str | None
    level_label: str
    runs: tuple[RunUsage, ...]
    fell_back: bool           # the first attempted level had < MIN_LEVEL_RUNS runs


def select_basis(runs: Sequence[RunUsage], profile: StepProfile, key: Key,
                 key_label: str, cpus: int | None) -> Basis:
    """The runs to learn from: the first match level with ≥ 3 usable runs
    (``exact`` = same key and CPU count, only when memory scales with CPUs;
    ``similar`` = same key, skipped for a step without a key; ``step``),
    else the most specific non-empty level. At most the 20 newest."""
    usable = newest_first(r for r in runs if r.counted)
    levels: list[tuple[str, str, list[RunUsage]]] = []
    settings = f"same settings ({key_label})" if key_label else "same settings"
    if profile.memory_scales_with_cpus and cpus is not None and key:
        levels.append((LEVEL_EXACT, f"{settings} at {cpus} CPUs",
                       [r for r in usable if r.key == key and r.cpus == cpus]))
    if key:
        levels.append((LEVEL_SIMILAR, settings, [r for r in usable if r.key == key]))
    levels.append((LEVEL_STEP, "every run of this step", usable))
    chosen = next((lv for lv in levels if len(lv[2]) >= MIN_LEVEL_RUNS), None)
    if chosen is None:
        chosen = next((lv for lv in levels if lv[2]), None)
    if chosen is None:
        return Basis(None, "no past runs", (), fell_back=True)
    level, label, selected = chosen
    return Basis(level, label, tuple(selected[:MAX_BASIS_RUNS]),
                 fell_back=chosen is not levels[0])
