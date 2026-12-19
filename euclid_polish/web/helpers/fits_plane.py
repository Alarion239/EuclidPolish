"""Alias of :mod:`euclid_polish.io.fits_plane`: the same module object under the console's name."""
import sys

from euclid_polish.io import fits_plane

sys.modules[__name__] = fits_plane
