"""The clients of the sky archives, made when they are first used.

``astroquery`` makes the ESA clients when its modules are imported, and each client asks its server for status
messages. The imports are therefore inside the functions: importing this package opens no connection.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from astroquery.esa.euclid import EuclidClass
    from astroquery.esa.jwst import JwstClass
    from astroquery.mast import ObservationsClass


@cache
def euclid() -> EuclidClass:
    """The client of the Euclid archive that all of astroquery shares, with its login."""
    from astroquery.esa.euclid import Euclid
    return Euclid


@cache
def jwst() -> JwstClass:
    """The client of the ESA JWST archive."""
    from astroquery.esa.jwst import Jwst
    return Jwst


@cache
def mast() -> ObservationsClass:
    """The client of the observations in MAST."""
    from astroquery.mast import Observations
    return Observations


__all__ = ["euclid", "jwst", "mast"]
