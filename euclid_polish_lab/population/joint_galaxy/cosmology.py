"""The cosmology of the fits, and the part of astropy's interface they use."""

from __future__ import annotations

from typing import Any, Protocol, cast

import numpy as np
from astropy.cosmology import Planck15


class FLRWCosmology(Protocol):
    """Subset of the FLRW API used by this calibration."""

    def distmod(self, z: Any) -> Any: ...

    def differential_comoving_volume(self, z: Any) -> Any: ...

    def kpc_proper_per_arcmin(self, z: Any) -> Any: ...


COSMOLOGY = cast(FLRWCosmology, Planck15)


def comoving_volume_per_arcmin2(z: np.ndarray) -> np.ndarray:
    """Differential comoving volume at ``z``, in Mpc^3 per unit redshift and square arcminute."""
    arcmin2_per_steradian = ((180.0 / np.pi) * 60.0) ** 2
    return COSMOLOGY.differential_comoving_volume(z).value / arcmin2_per_steradian
