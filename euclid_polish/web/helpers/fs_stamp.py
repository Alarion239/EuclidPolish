"""Alias of :mod:`euclid_polish.io.fs_stamp`, for outside scripts that use the console's name."""
import sys

from euclid_polish.io import fs_stamp

sys.modules[__name__] = fs_stamp
