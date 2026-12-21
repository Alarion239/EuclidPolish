"""Where the models of this machine, their scores and their outputs on real tiles are stored."""

from __future__ import annotations

import os
import re
from pathlib import Path

from euclid_polish.config import Config
from euclid_polish_lab import ensemble_registry

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


def ensemble_dir() -> str:
    """The folder of the ``member_NNN`` folders."""
    return ensemble_registry.default_ensemble_dir()


def registered_folders() -> list[str]:
    """The folders of the registered networks that have a checkpoint on this machine, by name."""
    base = ensemble_dir()
    return sorted([*ensemble_registry.active_member_dirs(base),
                   *ensemble_registry.universal_member_dirs(base)])


def results_dir() -> str:
    """Results on the synthetic test fields (``<vis>/ensemble/starfull``), absolute, not created."""
    return os.path.abspath(os.path.join(Config.VIS_DIR, "ensemble", "starfull"))


def experiments_root() -> Path:
    return Path(Config.EUCLID_INFERENCE_DIR) / "experiments"


def outputs_root() -> Path:
    return experiments_root() / "outputs"


def member_cache_root() -> Path:
    """Per-tile member-SR cache of the experiments (bounded, LRU)."""
    return experiments_root() / "cache"


def check_id(value: str, what: str = "id") -> str:
    text = str(value or "")
    if not _SAFE_ID.fullmatch(text):
        raise ValueError(f"bad {what} {value!r}")
    return text


def output_dir(source: str, identifier: str) -> Path:
    return outputs_root() / check_id(source, "source") / check_id(identifier)


def member_cache_dir(source: str, identifier: str) -> Path:
    return member_cache_root() / check_id(source, "source") / check_id(identifier)
