"""Alias of :mod:`euclid_polish.io.fasrc_config`, the name the console uses."""
import sys

from euclid_polish.io import fasrc_config

# Type checkers do not follow the alias below: they need the names.
from euclid_polish.io.fasrc_config import CONFIG_DIR, CONFIG_PATH, FasrcConfig, load, save, update  # noqa: F401

sys.modules[__name__] = fasrc_config
