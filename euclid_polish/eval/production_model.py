"""The network that the evaluations run: the production model of the registry."""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable

import numpy as np

from euclid_polish.config import Config
from euclid_polish.ensemble import EnsembleModel
from euclid_polish.ensemble_registry import default_ensemble_dir, production_name, registry_path
from euclid_polish.eval.model_identity import ModelIdentity, describe_model, network_identity
from euclid_polish.image import Image, Role


class ProductionModel:
    """The production network with its identity.

    Parameters
    ----------
    networks : EnsembleModel
        The loaded network.
    identity : ModelIdentity
        Which network it is.
    """

    def __init__(self, networks: EnsembleModel, identity: ModelIdentity) -> None:
        self._networks = networks
        self.identity = identity

    @property
    def label(self) -> str:
        """str : The model in words, for logs and FITS headers."""
        return f"{describe_model(self.identity)} (production)"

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
        return np.asarray(self._networks.member_arrays(np.asarray(lr, dtype=np.float32))[0], dtype=np.float32)

    def upsample_batch(self, lr_images: Iterable[Image], *,
                       on_progress: Callable[[int, int, str], None] | None = None,
                       log: Callable[[str], None] | None = None) -> list[Image]:
        """The SR of every image, in order."""
        images = list(lr_images)
        out: list[Image] = []
        for i, lr in enumerate(images):
            sr = self.super_resolve(lr.data)
            bands = lr.band_names if sr.ndim == 3 and sr.shape[-1] == len(lr.band_names) else ("VIS",)
            out.append(Image(data=sr, pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE, band_names=bands,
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
        networks = EnsembleModel(base, labels=[name], starless=False, include_universal=True,
                                 num_res_blocks=num_res_blocks or Config.DEFAULT_NUM_RES_BLOCKS)
    except ValueError as exc:
        raise RuntimeError(f"the production model {os.path.join(base, name)} does not load: {exc}") from exc
    model = ProductionModel(networks, network_identity(name, base))
    if log is not None:
        log(f"using {model.label}")
    return model
