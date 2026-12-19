"""Alias of :mod:`euclid_polish.io.atomic`: the same module object under the console's name."""
import sys

from euclid_polish.io import atomic

sys.modules[__name__] = atomic
