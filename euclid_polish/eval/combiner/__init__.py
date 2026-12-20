"""Combination of the members of an ensemble into one image.

Every combiner is convex: it averages the member predictions with weights learned from synthetic fields.

* :mod:`.registry` — the combiner kinds in order of preference. The production one is the spatial gate
  (:mod:`euclid_polish.eval.spatial_gate`), which is fitted elsewhere and saved and loaded here.
* :mod:`.rbf_gate` — the RBF member gates, in the space of :mod:`.asinh_space`. :mod:`.fit_fields` fits
  them on every pixel of streamed fields, :mod:`.fit_rows` on a small array; both place kernels with
  :mod:`.centers`.
* :mod:`.artifacts` — the saved files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.eval.combiner.artifacts import Combiner as Combiner
    from euclid_polish.eval.combiner.artifacts import (
        combiner_artifact_fingerprint as combiner_artifact_fingerprint,
    )
    from euclid_polish.eval.combiner.artifacts import load_combiner as load_combiner
    from euclid_polish.eval.combiner.artifacts import save_combiner as save_combiner
    from euclid_polish.eval.combiner.asinh_space import BAND_NAMES as BAND_NAMES
    from euclid_polish.eval.combiner.fit_buffer import FitBufferAccumulator as FitBufferAccumulator
    from euclid_polish.eval.combiner.fit_buffer import (
        build_fit_buffers_from_fields as build_fit_buffers_from_fields,
    )
    from euclid_polish.eval.combiner.fit_fields import fit_combiner_minibatched as fit_combiner_minibatched
    from euclid_polish.eval.combiner.fit_rows import fit_combiner as fit_combiner
    from euclid_polish.eval.combiner.rbf_gate import (
        RawIncrementalMinMeanMaxRBFCombiner as RawIncrementalMinMeanMaxRBFCombiner,
    )
    from euclid_polish.eval.combiner.rbf_gate import combiner_region_ids as combiner_region_ids
    from euclid_polish.eval.combiner.registry import ACTIVE_COMBINER_KINDS as ACTIVE_COMBINER_KINDS
    from euclid_polish.eval.combiner.registry import COMBINER_MODELS as COMBINER_MODELS
    from euclid_polish.eval.combiner.registry import DEFAULT_N_KERNELS as DEFAULT_N_KERNELS
    from euclid_polish.eval.combiner.registry import (
        RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND as RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND,
    )
    from euclid_polish.eval.combiner.registry import (
        RAW_INCREMENTAL_MINMEANMAX_RBF_KIND as RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
    )
    from euclid_polish.eval.combiner.registry import CombinerModelSpec as CombinerModelSpec
    from euclid_polish.eval.combiner.registry import combiner_model_spec as combiner_model_spec
    from euclid_polish.eval.combiner.registry import normalize_model_kind as normalize_model_kind

__getattr__, __dir__, __all__ = attach(__name__, {
    "registry": [
        "ACTIVE_COMBINER_KINDS", "COMBINER_MODELS", "DEFAULT_N_KERNELS",
        "RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND", "RAW_INCREMENTAL_MINMEANMAX_RBF_KIND",
        "CombinerModelSpec", "combiner_model_spec", "normalize_model_kind",
    ],
    "asinh_space": ["BAND_NAMES"],
    "rbf_gate": ["RawIncrementalMinMeanMaxRBFCombiner", "combiner_region_ids"],
    "fit_buffer": ["FitBufferAccumulator", "build_fit_buffers_from_fields"],
    "fit_rows": ["fit_combiner"],
    "fit_fields": ["fit_combiner_minibatched"],
    "artifacts": ["Combiner", "combiner_artifact_fingerprint", "load_combiner", "save_combiner"],
})
