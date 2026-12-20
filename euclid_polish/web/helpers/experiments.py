"""Model comparisons on real tiles under the console's name.

:mod:`euclid_polish.eval.tile_experiments` runs them. ``scripts/process_milestones.py``,
``scripts/scale_blend_check.py`` and analysis scripts outside the package import these names from here.
"""

from euclid_polish.eval.real_metrics import compact_metrics as _compact
from euclid_polish.eval.tile_experiments import run_experiment

__all__ = ["_compact", "run_experiment"]
