"""Stand-ins for a network, for tests of the code around it."""
from __future__ import annotations

import os
from typing import Any

from euclid_polish.training.origin import write_origin
from euclid_polish.training.settings import NetworkSettings


class UntrainedModel:
    """Takes the arguments of ``Model``, keeps those of ``train`` and writes ``origin.json``, without a network."""

    def __init__(self, checkpoint_dir: str, *, scale: int = 2, seed: int | None = None,
                 init_weights_from: str | None = None, **network: Any) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.network_settings = NetworkSettings(**network)
        self.trained: dict[str, Any] = {}

    def train(self, lr: str, hr: str, *, origin: dict[str, Any] | None, **kwargs: Any) -> int | None:
        """Keep the keywords; ``None`` says that the training reached its end."""
        if origin is not None:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            write_origin(self.checkpoint_dir, origin)
        self.trained = kwargs
