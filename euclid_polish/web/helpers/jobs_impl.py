"""Alias of :mod:`euclid_polish.eval.cutout_reconstruction` under its former console name.

The tests of the console and of the catalog evaluation replace its downloads and its model here.
"""
import sys

from euclid_polish.eval import cutout_reconstruction

sys.modules[__name__] = cutout_reconstruction
