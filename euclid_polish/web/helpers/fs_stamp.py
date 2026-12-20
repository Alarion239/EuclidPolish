"""Alias of :mod:`euclid_polish.io.fs_stamp`: the same module object under the console's name."""
import sys

from euclid_polish.io import fs_stamp

sys.modules[__name__] = fs_stamp
