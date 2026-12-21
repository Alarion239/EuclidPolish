"""Which models are stored, and the fingerprints that tell one state of them from another."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable

from euclid_polish.inference.spec import SPEC_FILENAME
from euclid_polish.training.origin import ORIGIN_FILENAME
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.stored_models import locations, milestones, model_details, model_specs


def active_member_labels() -> list[str]:
    """``NN·psnr`` labels of the active members that reconstruct stars, in order."""
    return list(ensemble_registry.regime_labels(locations.ensemble_dir(), False))


def registered_universal_labels() -> list[str]:
    """``NN·psnr`` labels of every REGISTERED universal model, in name order —
    on disk or not (one still being pulled lists as unavailable)."""
    return [ensemble_registry.member_label(name)
            for name in ensemble_registry.universal_names(locations.ensemble_dir())]


def member_fingerprints(labels: Iterable[str]) -> dict[str, str | None]:
    """Checkpoint identity of each model (``None`` without a checkpoint)."""
    base = locations.ensemble_dir()
    return {label: (member_fingerprint(milestone_dir(label)) if model_specs.is_milestone_label(label)
                    else member_fingerprint(os.path.join(base, ensemble_registry.member_name(label))))
            for label in labels}


def milestone_dir(label: str) -> str:
    """The pulled checkpoint dir of a milestone label."""
    member, step = model_specs.milestone_of(label)
    return str(milestones.local_root() / member / "milestones" / milestones.step_dirname(step))


def unrunnable_reason(folder: str, fingerprint: str | None) -> str | None:
    """Why the registered universal model in ``folder`` cannot run now (``None`` when it can)."""
    if not fingerprint:
        return "universal model has no checkpoint (not pulled yet)"
    origin, problem = model_details.listed_origin(folder)
    if problem is not None:
        return problem
    if not any(os.path.isfile(os.path.join(folder, name)) for name in (ORIGIN_FILENAME, SPEC_FILENAME)):
        # The weights do not tell at which knees the network expects its input.
        return "universal model has no origin.json yet (its knees are unknown)"
    if origin.get("starless"):
        return "universal model is starless (real tiles run STARFULL models only)"
    return None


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
