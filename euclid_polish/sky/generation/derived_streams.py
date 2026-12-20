"""Random streams that are made from another one without drawing from it."""

from __future__ import annotations

import hashlib

import numpy as np


def derived_stream(rng: np.random.Generator, tag: int) -> np.random.Generator:
    """A stream that depends on the state of ``rng`` and on ``tag``, and leaves ``rng`` as it is."""
    digest = hashlib.sha256(repr(rng.bit_generator.state).encode()).digest()
    words = np.frombuffer(digest, dtype="<u4").astype(np.uint64)
    return np.random.default_rng(np.random.SeedSequence([
        *(int(word) for word in words), int(tag),
    ]))
