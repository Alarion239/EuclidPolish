"""The network that the evaluations run: the production model of the registry."""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable

import numpy as np

from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish_lab.ensemble_registry import default_ensemble_dir, production_name, registry_path
from euclid_polish_lab.eval.model_identity import ModelIdentity, describe_model, network_identity
from euclid_polish_lab.eval.stored_models.networks import StoredNetwork, load_network


class ProductionModel:
    """The production network with its identity.

    Parameters
    ----------
    network : StoredNetwork
    identity : ModelIdentity
        The network in the form of the saved records.
    """

    def __init__(self, network: StoredNetwork, identity: ModelIdentity) -> None:
        self._network = network
        self.identity = identity

    @property
    def label(self) -> str:
        """str : The model in words, for logs and FITS headers."""
        return f"{describe_model(self.identity)} (production)"

    @property
    def folder(self) -> str:
        """str : Folder of the checkpoint."""
        return self._network.folder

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
        return self._network.super_resolve(lr)

    def upsample_batch(self, lr_images: Iterable[Image], *,
                       on_progress: Callable[[int, int, str], None] | None = None,
                       log: Callable[[str], None] | None = None) -> list[Image]:
        """The SR of every image, in order.

        Raises
        ------
        ValueError
            If the network returns another number of bands than an image has.
        """
        images = list(lr_images)
        out: list[Image] = []
        for i, lr in enumerate(images):
            sr = self.super_resolve(lr.data)
            n_bands = sr.shape[-1] if sr.ndim == 3 else 1
            if n_bands != len(lr.band_names):
                raise ValueError(f"{self.label} returned {n_bands} band(s) for an image of "
                                 f"{len(lr.band_names)} ({', '.join(lr.band_names)})")
            out.append(Image(data=sr, pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE, band_names=lr.band_names,
                             is_clean=True, role=Role.SR, index=lr.index, subset=lr.subset))
            if on_progress is not None:
                on_progress(i + 1, len(images), f"field {lr.index}")
            if log is not None:
                log(f"field {lr.index}: {self.label}\n")
        return out


def load_production_model(base_dir: str | None = None, num_res_blocks: int | None = None, *,
                          log: Callable[[str], None] | None = None) -> ProductionModel:
    """Load the production model of the registry.

    Parameters
    ----------
    base_dir : str, optional
        Folder of the trained networks. Default: the one of the configuration.
    num_res_blocks : int, optional
        Depth for a checkpoint that does not tell its own.
    log : callable, optional
        Receives one line that names the model.

    Raises
    ------
    RuntimeError
        If the registry names no production model, or that model does not load.
    """
    base = base_dir or default_ensemble_dir()
    name = production_name(base)
    if name is None:
        raise RuntimeError(f"the registry {registry_path(base)} names no production model: "
                           "choose one in Models › Universal")
    try:
        network = load_network(name, base_dir=base, num_res_blocks=num_res_blocks)
    except ValueError as exc:
        raise RuntimeError(f"the production model {os.path.join(base, name)} does not load: {exc}") from exc
    model = ProductionModel(network, network_identity(name, base))
    if log is not None:
        log(f"using {model.label}")
    return model
