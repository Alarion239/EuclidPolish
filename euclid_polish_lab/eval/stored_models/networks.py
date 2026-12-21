"""Loading one stored network by the label of its checkpoint, a registered network or a milestone of one."""

from __future__ import annotations

import os

import numpy as np

from euclid_polish.config import Config
from euclid_polish.model import Model
from euclid_polish.training.settings import setting_default
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.stored_models import checkpoints, locations, milestones, model_specs


class StoredNetwork:
    """A network of this machine, loaded.

    Parameters
    ----------
    label : str
        Label of the checkpoint: ``"279·psnr"``, or ``"257@200000"`` for a milestone.
    folder : str
        Folder of the checkpoint.
    num_res_blocks : int, optional
        Depth for a checkpoint that does not tell its own.

    Attributes
    ----------
    fingerprint : str or None
        :func:`~euclid_polish_lab.ensemble_registry.member_fingerprint` of the folder before the checkpoint
        was read, so a copy that arrives meanwhile makes the results of this one stale.
    model : Model
    """

    def __init__(self, label: str, folder: str, num_res_blocks: int | None = None) -> None:
        self.label = label
        self.folder = folder
        self.fingerprint = member_fingerprint(folder)
        self.model = Model(folder, scale=Config.DEFAULT_REBIN_FACTOR,
                           num_res_blocks=num_res_blocks or setting_default("num_res_blocks"))

    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        """Super-resolve one cube.

        Parameters
        ----------
        lr : ndarray, shape (H, W, C)
            Electrons.

        Returns
        -------
        ndarray of float32, shape (2 H, 2 W, C)
            Electrons.
        """
        return np.asarray(self.model.upsample_array(np.ascontiguousarray(lr, np.float32)), np.float32)


def network_folder(label: str, base_dir: str | None = None) -> str:
    """The checkpoint folder of a label; for a milestone the folder that looks like a network's own.

    Parameters
    ----------
    label : str
        ``"279"``, ``"279·psnr"``, ``"member_279"`` or a milestone such as ``"257@200000"``.
    base_dir : str, optional
        Folder of the registered networks. Default: the one of the configuration.

    Raises
    ------
    ValueError
        If the registry lists no such network, or it cannot run here.
    """
    if model_specs.is_milestone_label(label):
        member, step = model_specs.milestone_of(label)
        return os.path.join(milestones.materialize(member, step), member)
    base = base_dir or locations.ensemble_dir()
    name = ensemble_registry.member_name(label)
    folder = os.path.join(base, name)
    fingerprint = member_fingerprint(folder)
    registry = ensemble_registry.load_registry(base)
    if name in registry["universal"]:
        reason = checkpoints.unrunnable_reason(folder, fingerprint)
        if reason is not None:
            raise ValueError(f"{name}: {reason}")
    elif name not in registry["active"] or ensemble_registry.member_is_starless(folder):
        raise ValueError(f"{name} is neither an active STARFULL network nor a registered universal model")
    elif fingerprint is None:
        raise ValueError(f"{name} has no checkpoint in {folder}")
    return folder


def load_network(label: str, *, base_dir: str | None = None,
                 num_res_blocks: int | None = None) -> StoredNetwork:
    """Load the network of a checkpoint label (see :func:`network_folder` for the arguments and errors)."""
    return StoredNetwork(label, network_folder(label, base_dir), num_res_blocks)
