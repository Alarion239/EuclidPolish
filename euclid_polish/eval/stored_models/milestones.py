"""The checkpoints a long run kept along the way, each loaded like a model of its own.

``Trainer.train(milestones=)`` keeps a member's state at chosen steps in
``<member>/milestones/step_<N>/``. Their local copies lie in ``<inference>/milestones/<member>/``,
beside the member's ``origin.json``, ``provenance.json`` and ``training_log.csv``; the member itself
(its served checkpoint, its scores, the registry) is never touched.
"""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
from pathlib import Path

import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.ensemble import EnsembleModel
from euclid_polish.io import atomic
from euclid_polish.training.trainer import TRAINING_LOG_FILENAME

_SPEC = re.compile(r"^milestone:(member_\d+)@(\d+)$")
_STEP_DIR = re.compile(r"^step_(\d{9})$")
#: The member files a milestone's own dir needs besides its checkpoint.
METADATA = ("origin.json", "provenance.json")


def local_root() -> Path:
    """``<inference>/milestones``."""
    return Path(Config.EUCLID_INFERENCE_DIR) / "milestones"


def step_dirname(step: int) -> str:
    return f"step_{int(step):09d}"


def spec_for(member: str, step: int) -> str:
    return f"milestone:{member}@{int(step)}"


def parse_spec(spec: str) -> tuple[str, int]:
    """``milestone:member_257@200000`` → ``("member_257", 200000)``;
    :class:`ValueError` otherwise."""
    match = _SPEC.match(str(spec).strip())
    if not match:
        raise ValueError(f"not a milestone spec (milestone:member_NNN@STEP): {spec!r}")
    return match.group(1), int(match.group(2))


def member_root(member: str) -> Path:
    if not re.fullmatch(r"member_\d+", member):
        raise ValueError(f"not a member name: {member!r}")
    return local_root() / member


def local_members() -> list[str]:
    """The members with milestones pulled, in number order."""
    root = local_root()
    names = [p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"member_\d+", p.name)] \
        if root.is_dir() else []
    return sorted(names, key=lambda name: int(name.removeprefix("member_")))


def local_steps(member: str) -> list[int]:
    """The milestones pulled for ``member`` whose checkpoint is complete."""
    folder = member_root(member) / "milestones"
    steps = []
    if folder.is_dir():
        for sub in folder.iterdir():
            match = _STEP_DIR.match(sub.name)
            if match and tf.train.latest_checkpoint(str(sub)):
                steps.append(int(match.group(1)))
    return sorted(steps)


def _keep(path: Path, content: bytes) -> None:
    """Give ``path`` this content; a file that has it already is not touched."""
    if path.is_file() and path.read_bytes() == content:
        return
    with atomic.temporary_sibling(path) as temporary:
        temporary.write_bytes(content)
        os.replace(temporary, path)


def _log_until(log: Path, step: int) -> bytes | None:
    """The rows of a ``training_log.csv`` up to ``step`` (the milestone's own hours and
    steps for its score); ``None`` without a log or rows."""
    if not log.is_file():
        return None
    with open(log, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    kept = [r for r in rows if r.get("step") and int(float(r["step"])) <= step]
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(kept)
    return text.getvalue().encode("utf-8")


def materialize(member: str, step: int) -> str:
    """One milestone as an ensemble folder of its own:
    ``<root>/<member>/ensembles/<step dir>/<member>/`` with the member's
    metadata, the milestone's checkpoint (hard links, else copies), a
    ``checkpoint`` index naming it and the training log cut at ``step``;
    returns the ensemble dir (its parent). A folder that is up to date is
    only read."""
    root = member_root(member)
    src = root / "milestones" / step_dirname(step)
    latest = tf.train.latest_checkpoint(str(src))
    if latest is None:
        raise FileNotFoundError(f"{member}: no milestone checkpoint at step {step} (pull it first)")
    ensemble = root / "ensembles" / step_dirname(step)
    dst = ensemble / member
    dst.mkdir(parents=True, exist_ok=True)
    prefix = os.path.basename(latest)
    for path in src.iterdir():
        if path.name.startswith(prefix + "."):
            target = dst / path.name
            if not target.exists():
                try:
                    os.link(path, target)
                except OSError:
                    shutil.copy2(path, target)
    for name in METADATA:
        if (root / name).is_file():
            _keep(dst / name, (root / name).read_bytes())
    log = _log_until(root / TRAINING_LOG_FILENAME, int(step))
    if log is not None:
        _keep(dst / TRAINING_LOG_FILENAME, log)
    _keep(dst / "checkpoint", (f'model_checkpoint_path: "{prefix}"\n'
                               f'all_model_checkpoint_paths: "{prefix}"\n').encode())
    return str(ensemble)


def load(member: str, step: int) -> EnsembleModel:
    """The network of one milestone."""
    return EnsembleModel(materialize(member, step), labels=[member], include_universal=True, starless=False)
