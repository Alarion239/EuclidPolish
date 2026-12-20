"""The combiner kinds: their names, labels and artifact folders, in order of preference."""

from __future__ import annotations

from dataclasses import dataclass

from euclid_polish.eval.spatial_gate import SPATIAL_GATE_KIND

DEFAULT_N_KERNELS = 128
RAW_INCREMENTAL_MINMEANMAX_RBF_KIND = "raw_incremental_minmeanmax_rbf"
RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND = (
    "raw_incremental_frozen_minmeanmax_rbf"
)


@dataclass(frozen=True)
class CombinerModelSpec:
    kind: str
    label: str
    artifact_dir: str
    payload_name: str
    cube_prefix: str
    feature_names: tuple[str, ...]
    default_kernels: int = DEFAULT_N_KERNELS
    default_min_usage: float = 0.0


_RAW_FEATURE_NAMES = (
    "all_member_inferences_asinh_v9_staged_global_logit_convex_output",
)
COMBINER_MODELS = {
    RAW_INCREMENTAL_MINMEANMAX_RBF_KIND: CombinerModelSpec(
        RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
        "minibatched convex all-asinh RBF",
        "raw_incremental_minmeanmax_rbf_combiner",
        "raw_incremental_minmeanmax_rbf_combiner_evals.json",
        "comb_raw_incremental_minmeanmax_rbf",
        _RAW_FEATURE_NAMES,
    ),
    RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND: CombinerModelSpec(
        RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND,
        "frozen-block convex all-asinh RBF",
        "raw_incremental_frozen_minmeanmax_rbf_combiner",
        "raw_incremental_frozen_minmeanmax_rbf_combiner_evals.json",
        "comb_raw_incremental_frozen_minmeanmax_rbf",
        _RAW_FEATURE_NAMES,
    ),
    SPATIAL_GATE_KIND: CombinerModelSpec(
        SPATIAL_GATE_KIND,
        "spatial gate (convolutional, convex)",
        "spatial_gate_combiner",
        "spatial_gate_combiner_evals.json",
        "comb_spatial_gate",
        ("member_asinh_neighbourhood_plus_lr",),
        default_kernels=0,
    ),
}
#: Fitted combiners in preference order: callers that need ONE combiner take
#: the first kind that has a current fit.
ACTIVE_COMBINER_KINDS = (
    SPATIAL_GATE_KIND,
    RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
    RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND,
)


def combiner_model_spec(kind: str | None = None) -> CombinerModelSpec:
    return COMBINER_MODELS[normalize_model_kind(kind)]


def normalize_model_kind(kind: str | None) -> str:
    key = str(kind or RAW_INCREMENTAL_MINMEANMAX_RBF_KIND).strip().lower()
    if key in {
        RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
        "incremental_raw_minmeanmax_rbf",
        "raw_minmeanmax_rbf",
        "residual_rbf",
    }:
        return RAW_INCREMENTAL_MINMEANMAX_RBF_KIND
    if key in {
        RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND,
        "frozen_incremental_raw_minmeanmax_rbf",
        "frozen_block_rbf",
    }:
        return RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND
    if key in {SPATIAL_GATE_KIND, "spatial", "conv_gate"}:
        return SPATIAL_GATE_KIND
    raise ValueError(f"unsupported combiner model kind: {kind!r}")
