"""Alias of :mod:`euclid_polish_lab.io.fasrc_config`, the name the console uses."""
import sys

from euclid_polish_lab.io import fasrc_config

# Type checkers do not follow the alias below: they need the names.
from euclid_polish_lab.io.fasrc_config import (  # noqa: F401
    CONFIG_DIR,
    CONFIG_PATH,
    FasrcConfig,
    load,
    save,
    update,
)

sys.modules[__name__] = fasrc_config
