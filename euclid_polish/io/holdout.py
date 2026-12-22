"""Which simulated galaxies and PSF clusters belong to the test alone.

Training, validation and test scenes are drawn from the same TNG galaxies and the same measured PSFs unless a
record set asks for :data:`HELD_OUT`. Then a tenth of each is kept for the test. The side of an item follows
from its identity only, so it never depends on the atlas, the order of a list or a seed.
"""

from __future__ import annotations

import hashlib

SHARED = "shared"
HELD_OUT = "held_out"
#: The values of a ``test_sources`` setting. ``"shared"``: every split uses every galaxy and PSF cluster.
#: ``"held_out"``: the test uses the held-out ones, training and validation the others.
TEST_SOURCES = (SHARED, HELD_OUT)

TNG_GALAXY = "tng_galaxy"
PSF_CLUSTER = "psf_cluster"

#: The part of the galaxies or clusters that a split draws from.
EVERY, TRAINING, TEST = "every", "training", "test"

#: Share of the galaxies, and of the clusters, that only the test uses.
HELD_OUT_FRACTION = 0.1


def is_held_out(kind: str, identity: str | int) -> bool:
    """Whether an item belongs to the test alone.

    Parameters
    ----------
    kind : {"tng_galaxy", "psf_cluster"}
    identity : str or int
        Subhalo id of the galaxy, without leading zeros, or the position of the cluster in its PSF file,
        counted from 0. All views of a galaxy have the same subhalo id.

    Examples
    --------
    >>> [index for index in range(44) if is_held_out(PSF_CLUSTER, index)]
    [15, 22, 40]
    """
    digest = hashlib.sha256(f"{kind}:{identity}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") < HELD_OUT_FRACTION * 2**64


def part_of_split(test_sources: str, split: str) -> str:
    """The part that a split draws from: EVERY, TRAINING or TEST.

    Parameters
    ----------
    test_sources : str
        One of TEST_SOURCES.
    split : {"train", "validate", "test"}
    """
    if check_test_sources(test_sources) == SHARED:
        return EVERY
    return TEST if split == "test" else TRAINING


def in_part(kind: str, identity: str | int, part: str) -> bool:
    """Whether a split that draws from ``part`` may use an item, see :func:`is_held_out`."""
    if part not in (EVERY, TRAINING, TEST):
        raise ValueError(f"unknown part {part!r}")
    return part == EVERY or is_held_out(kind, identity) == (part == TEST)


def check_test_sources(value: str) -> str:
    """``value`` if it is one of TEST_SOURCES, else a ValueError."""
    if value not in TEST_SOURCES:
        raise ValueError(f"test_sources must be one of {', '.join(TEST_SOURCES)}, got {value!r}")
    return value
