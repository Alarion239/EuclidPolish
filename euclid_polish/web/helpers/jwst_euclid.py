"""Alias of :mod:`euclid_polish.catalog.q1_cutouts`.

The inference scripts of the paper fetch Q1 cutouts under this name and replace ``_esa_q1_cutout`` in it while
the ESA archive is down, so it must be the same module.
"""

import sys

from euclid_polish.catalog import q1_cutouts

sys.modules[__name__] = q1_cutouts
