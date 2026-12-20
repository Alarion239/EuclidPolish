"""The cosmology of the fits, and the part of astropy's interface they use."""

from __future__ import annotations

from typing import Any, Protocol, cast

from astropy.cosmology import Planck15


class FLRWCosmology(Protocol):
    """Subset of the FLRW API used by this calibration."""

    def distmod(self, z: Any) -> Any: ...

    def differential_comoving_volume(self, z: Any) -> Any: ...

    def kpc_proper_per_arcmin(self, z: Any) -> Any: ...


COSMOLOGY = cast(FLRWCosmology, Planck15)
