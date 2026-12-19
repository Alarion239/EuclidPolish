"""Alias of :mod:`euclid_polish.eval.real_metrics`: the same module object under the console's name."""
import sys

from euclid_polish.eval import real_metrics

sys.modules[__name__] = real_metrics
