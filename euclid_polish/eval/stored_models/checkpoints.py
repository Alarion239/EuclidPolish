"""Which models are stored, and the fingerprints that tell one state of them from another."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable

import numpy as np

from euclid_polish import ensemble_registry
from euclid_polish.ensemble_registry import member_fingerprint
from euclid_polish.eval.stored_models import locations, milestones, model_details, model_specs


def active_member_labels() -> list[str]:
    """``NN·psnr`` labels of the active members that reconstruct stars, in order."""
    return list(ensemble_registry.regime_labels(locations.ensemble_dir(), False))


def universal_labels() -> list[str]:
    """``NN·psnr`` labels of every REGISTERED universal model, in name order —
    on disk or not (one still being pulled lists as unavailable)."""
    return [model_specs.member_label(name)
            for name in ensemble_registry.universal_names(locations.ensemble_dir())]


def member_fingerprints(labels: Iterable[str]) -> dict[str, str | None]:
    """Checkpoint identity of each model (``None`` without a checkpoint)."""
    base = locations.ensemble_dir()
    return {label: (member_fingerprint(milestone_dir(label)) if model_specs.is_milestone_label(label)
                    else member_fingerprint(os.path.join(base, model_specs.member_name(label))))
            for label in labels}


def milestone_dir(label: str) -> str:
    """The pulled checkpoint dir of a milestone label."""
    member, step = model_specs.milestone_of(label)
    return str(milestones.local_root() / member / "milestones" / milestones.step_dirname(step))


def unrunnable_reason(label: str, fingerprint: str | None) -> str | None:
    """Why a registered universal model cannot run now (``None`` when it can)."""
    if not fingerprint:
        return "universal model has no checkpoint (not pulled yet)"
    origin = model_details.read_origin(os.path.join(locations.ensemble_dir(), model_specs.member_name(label)))
    if origin is None:
        # Without its recipe a multi-knee checkpoint would load single-knee.
        return "universal model has no origin.json yet (its knees are unknown)"
    if origin.get("starless"):
        return "universal model is starless (real tiles run STARFULL models only)"
    return None


def runnable_universal_labels(labels: Iterable[str]) -> list[str]:
    """``labels`` that are registered universal models able to run now (a
    checkpoint and a STARFULL recipe on disk), in the order given."""
    wanted = list(dict.fromkeys(labels))
    registered = set(universal_labels()) if wanted else set()
    candidates = [label for label in wanted if label in registered]
    fps = member_fingerprints(candidates)
    return [label for label in candidates if unrunnable_reason(label, fps.get(label)) is None]


def array_sha(array: np.ndarray) -> str:
    """Content hash of an LR input (float32, C order) — keys cached outputs."""
    data = np.ascontiguousarray(np.asarray(array, np.float32))
    digest = hashlib.sha256(str(data.shape).encode("utf-8"))
    digest.update(data.tobytes())
    return digest.hexdigest()[:16]


def _hash(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def spec_fingerprint(kind: str, label: str, checkpoint: str | None) -> str | None:
    """The fingerprint of a spec of ``kind`` that runs the checkpoint ``checkpoint`` of ``label``.

    ``None`` without a checkpoint. ``production`` shares the fingerprint of the universal model it is.
    """
    return _hash(kind, label, checkpoint) if checkpoint else None
