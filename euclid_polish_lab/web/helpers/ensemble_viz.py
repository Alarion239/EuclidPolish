"""Where the models, their scores and the test records are, under the console's name.

Analysis scripts outside the package import these names from here.
"""

from euclid_polish_lab.eval.stored_models.locations import ensemble_dir
from euclid_polish_lab.eval.stored_models.score_store import score_identity as universal_score_identity
from euclid_polish_lab.eval.stored_models.score_store import scores_dir as universal_scores_dir
from euclid_polish_lab.io.fasrc_cache import records_local_dir as _sky_records_local_dir

__all__ = ["_sky_records_local_dir", "ensemble_dir", "universal_score_identity", "universal_scores_dir"]
