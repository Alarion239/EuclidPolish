"""Which network made a super-resolved image, and whether the evaluations would still run that network.

The folder of every evaluated object and the manifest of every set of SR cubes record a
:class:`ModelIdentity`. The production model of the registry has one too
(:func:`current_eval_identity`); an image is current when the two agree.
"""
from __future__ import annotations

import glob
import json
import os
from collections.abc import Mapping
from typing import Any, TypedDict

from euclid_polish.ensemble_registry import (
    default_ensemble_dir,
    member_fingerprint,
    member_label,
    member_name,
    production_name,
)

#: The record of the model in the folder of an evaluated object.
MODEL_FILE = "members.json"
#: Files that describe the SR of an object; ensembles of networks also left planes of their own.
_MODEL_OUTPUTS = (MODEL_FILE, "mean.fits", "std.fits", "pca*.fits", "disagreement.json")
#: ``combiner_kind`` of an image that one network made.
SINGLE_NETWORK = "universal"


class ModelIdentity(TypedDict):
    """The model behind an image, in the form of the saved records.

    Records of images that several networks made name all of them and the kind of their combiner.

    Attributes
    ----------
    member_labels : list of str
        Label of the network, such as ``["279·psnr"]``.
    combiner_kind : str or None
        :data:`SINGLE_NETWORK` for one network.
    combiner_fingerprint : str or None
        :func:`~euclid_polish.ensemble_registry.member_fingerprint` of the checkpoint.
    """

    member_labels: list[str]
    combiner_kind: str | None
    combiner_fingerprint: str | None


def network_identity(name: str, base_dir: str) -> ModelIdentity:
    """The identity of the network ``name``, in any spelling, under ``base_dir``."""
    return {"member_labels": [member_label(name)], "combiner_kind": SINGLE_NETWORK,
            "combiner_fingerprint": member_fingerprint(os.path.join(base_dir, member_name(name)))}


def current_eval_identity(base_dir: str | None = None) -> ModelIdentity | None:
    """The identity of the production model, without loading it; None if the registry names none.

    Parameters
    ----------
    base_dir : str, optional
        Folder of the trained networks. Default: the one of the configuration.
    """
    base = base_dir or default_ensemble_dir()
    name = production_name(base)
    return None if name is None else network_identity(name, base)


def describe_model(identity: Mapping[str, Any]) -> str:
    """A recorded model in words, such as ``universal model 279``."""
    labels = [str(label) for label in identity.get("member_labels") or []]
    kind = identity.get("combiner_kind")
    if kind == SINGLE_NETWORK and len(labels) == 1:
        return f"universal model {labels[0].split('·')[0]}"
    if kind:
        return f"the {kind} combiner of {len(labels)} networks"
    return f"the mean of {len(labels)} networks"


def difference(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> str | None:
    """Why an image of the model ``recorded`` is out of date against ``current``; None if it is not."""
    same_model = (list(recorded.get("member_labels") or []) == list(current.get("member_labels") or [])
                  and recorded.get("combiner_kind") == current.get("combiner_kind"))
    if not same_model:
        return f"production changed ({describe_model(recorded)} → {describe_model(current)})"
    if recorded.get("combiner_fingerprint") != current.get("combiner_fingerprint"):
        return "the production model was retrained"
    return None


def read_model_identity(folder: str) -> dict[str, Any] | None:
    """The model record in ``folder``; None if it is missing or unreadable."""
    try:
        with open(os.path.join(folder, MODEL_FILE)) as handle:
            recorded = json.load(handle)
    except (OSError, ValueError):
        return None
    return recorded if isinstance(recorded, dict) else None


def write_model_identity(folder: str, identity: ModelIdentity) -> None:
    """Record in ``folder`` which model made its SR."""
    with open(os.path.join(folder, MODEL_FILE), "w") as handle:
        json.dump(identity, handle)


def remove_model_outputs(folder: str) -> None:
    """Remove the model record and the planes of an SR before a new SR replaces it.

    Planes that an earlier ensemble left would pass for those of the new SR.
    """
    for pattern in _MODEL_OUTPUTS:
        for path in glob.glob(os.path.join(glob.escape(folder), pattern)):
            os.remove(path)


def object_model_state(folder: str, current: Mapping[str, Any] | None) -> dict[str, Any]:
    """Whether the SR in ``folder`` is the one that the model ``current`` would make.

    Returns
    -------
    dict
        ``state`` (``current``, ``stale`` or ``unknown``) and ``reason`` (None for a current one), then
        ``n_members`` and ``combiner_kind`` of the recorded model, None without a record.
    """
    recorded = read_model_identity(folder)
    if recorded is None:
        return {"state": "unknown", "reason": f"no model recorded ({MODEL_FILE} missing)",
                "n_members": None, "combiner_kind": None}
    made_by = {"n_members": len(recorded.get("member_labels") or []),
               "combiner_kind": recorded.get("combiner_kind")}
    if current is None:
        return {"state": "unknown", "reason": "the registry names no production model", **made_by}
    reason = difference(recorded, current)
    return {"state": "stale" if reason else "current", "reason": reason, **made_by}
