"""Fit the conditional color+SFR forest from the cached Euclid Q1 sample.

This is the ONLY module in the population package that imports scikit-learn:
the forest is grown here at calibration time and exported as plain arrays
(no pickle) into the joint-galaxy artifact, so the generation path stays pure
NumPy (:mod:`euclid_polish.sky.generation.priors.conditional_color_sfr`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from euclid_polish.io.checksums import file_sha256
from euclid_polish.sky.generation.priors._codec import array_sha256, encode_array
from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    AT_LIMIT,
    COLOR_SFR_FAINT_COLORS,
    COLOR_SFR_FEATURE_NAMES,
    COLOR_SFR_MODEL_KIND,
    COLOR_SFR_NOISE_REMOVALS,
    COLOR_SFR_RATIO_FLOOR,
    DEEPEST_ROWS,
    MEASURED_COLORS,
    ONE_GAUSSIAN,
    QUENCHED_BELOW_LOGSSFR,
    SFR_CLASS_QUENCHED,
    ConditionalColorSFRSampler,
    robust_band_moments,
)
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import ConditionalRadiusLaw
from euclid_polish_lab.population.color_sfr_rows import (
    COLOR_SFR_PATHOLOGICAL_LOGSSFR,
    COLOR_SFR_SELECTION,
    COLOR_SFR_VIS_SNR_FLOOR,
    COLOR_SFR_WEIGHT_POLICY,
    ColorSFRRows,
    read_color_sfr_rows,
)
from euclid_polish_lab.population.color_sfr_weights import COLOR_WEIGHT_ITERATIONS, row_color_weights

#: Version of a model with the default treatment of the colors, ``one_gaussian`` and ``deepest_rows``. In
#: version 2 the rows carry the VIS S/N and the deconvolution is joint over the three ratios (full 3×3
#: intrinsic and noise covariances). Version 1 deconvolves every band on its own.
COLOR_SFR_MODEL_VERSION = 2
#: Version of every other model. The payload names its noise removal and its faint colors, and code that
#: does not know these names refuses it.
COLOR_SFR_NAMED_MODEL_VERSION = 3
#: Ensemble size; every tree contributes its leaf population to a draw.
COLOR_SFR_FOREST_TREES = 50
#: Minimum effective galaxy weight per leaf (sets the smoothing scale).
#: Chosen by 5-fold CV of the neighborhood's CRPS on held-out Q1 rows
#: (scripts/tune_color_sfr_forest.py): 200 doubles the skill of 25 (+0.013 ± 0.001
#: paired), whose small leaves predicted the VIS ≥ 25 rows worse than the
#: unconditional distribution; 400 ties overall but loses at the bright end,
#: larger leaves lose everywhere.
COLOR_SFR_MIN_LEAF_WEIGHT = 200.0
#: Fraction of the inputs considered at each split: 0.67 → two of the three
#: (sklearn takes int(0.67·3) = 2). Same CV: a hair better than all three.
COLOR_SFR_MAX_FEATURES = 0.67
#: Log SFR is censored from below at this value in the SPLIT TARGET only
#: (PHZ reports an unphysical tail to ≈ −246 that would otherwise dominate
#: the target's standard deviation); sampled SFRs stay the raw PHZ values.
COLOR_SFR_SPLIT_CENSOR_LOGSFR = -5.0
#: Seeded forest growth so refits on identical inputs are identical.
COLOR_SFR_FIT_SEED = 20260913
#: asinh softening (ratio units) for the split-criterion color transform.
COLOR_SFR_ASINH_SOFTENING = 0.1


def weighted_mid_quantiles(
    values: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    """Weighted, tie-aware empirical CDF midpoints in ``(0, 1)``.

    Equal values share one midpoint, so a point mass at a fit-grid floor
    (censored low SFRs) automatically becomes one shared bottom rank.
    """
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (
        v.ndim != 1 or not v.size or w.shape != v.shape
        or not np.isfinite(v).all() or not np.isfinite(w).all()
        or np.any(w <= 0.0)
    ):
        raise ValueError(
            "weighted quantiles require finite values and positive weights"
        )
    unique, inverse = np.unique(v, return_inverse=True)
    mass = np.bincount(inverse, weights=w, minlength=unique.size)
    cumulative = np.cumsum(mass)
    mid = (cumulative - 0.5 * mass) / cumulative[-1]
    return mid[inverse]


def color_sfr_split_problem(
    selected: ColorSFRRows,
    *,
    sfr_censor_logsfr: float = COLOR_SFR_SPLIT_CENSOR_LOGSFR,
) -> tuple[np.ndarray, np.ndarray]:
    """Forest inputs and standardized split-criterion targets.

    Targets are the asinh-softened NISP/VIS ratios plus log SFR. Missing SFRs
    are imputed FIT-TIME-ONLY by k-NN over (magnitude, colors) so SFR has a
    voice in where the regime boundaries fall; sampled SFR values always come
    from real SFR-valid rows (the sampler's borrow policy). Log SFR is
    censored from below at ``sfr_censor_logsfr`` first: PHZ's
    unphysical tail (to log SFR ≈ −246) would otherwise inflate the SFR
    standard deviation used to standardize the target and mute SFR in the
    split choice. The censor touches the split target only.
    """
    log_sfr = np.maximum(selected.log_sfr, float(sfr_censor_logsfr))
    valid = selected.sfr_valid
    softened = np.arcsinh(selected.ratio / COLOR_SFR_ASINH_SOFTENING)
    knn_features = np.column_stack((selected.magnitude, softened))
    feature_scale = np.maximum(np.std(knn_features, axis=0), 1e-6)
    knn_features = knn_features / feature_scale[None, :]
    filled_log_sfr = log_sfr.copy()
    missing = ~valid
    if np.any(missing):
        neighbors = KNeighborsRegressor(
            n_neighbors=int(min(32, int(np.sum(valid)))),
            weights="distance",
        )
        neighbors.fit(knn_features[valid], log_sfr[valid])
        filled_log_sfr[missing] = neighbors.predict(knn_features[missing])

    targets = np.column_stack((softened, filled_log_sfr))
    target_scale = np.maximum(np.std(targets, axis=0), 1e-9)
    targets = (targets - np.mean(targets, axis=0)) / target_scale[None, :]
    features = np.column_stack((
        selected.magnitude,
        selected.log_radius,
        selected.resolved.astype(np.float64),
    ))
    return features, targets


def color_sfr_forest(
    total_weight: float,
    *,
    tree_count: int = COLOR_SFR_FOREST_TREES,
    min_leaf_weight: float = COLOR_SFR_MIN_LEAF_WEIGHT,
    max_features: float = COLOR_SFR_MAX_FEATURES,
    fit_seed: int = COLOR_SFR_FIT_SEED,
) -> RandomForestRegressor:
    """The unfitted forest; ``min_leaf_weight`` is in galaxy-weight units."""
    leaf_fraction = float(
        min(0.5, max(1e-9, float(min_leaf_weight) / float(total_weight)))
    )
    return RandomForestRegressor(
        n_estimators=int(tree_count),
        bootstrap=True,
        min_weight_fraction_leaf=leaf_fraction,
        max_features=float(max_features),
        random_state=int(fit_seed),
        n_jobs=-1,
    )


_DECONVOLUTION = {ONE_GAUSSIAN: (
    "analytic one-component extreme deconvolution, JOINT over the "
    "three ratios (3x3 intrinsic and per-row noise covariances, the "
    "shared VIS error included), within the forest "
    "neighbourhood, on ROBUST statistics (weighted-median location, "
    "16-84 half-width observed spread, trimmed weighted-mean "
    "reported noise variance over rows at or below 25x the "
    "weighted-median variance): intrinsic variance = observed minus noise, "
    "floored at zero; the drawn row's true ratio is sampled from "
    "its Gaussian posterior"
), MEASURED_COLORS: (
    "nonparametric maximum likelihood over the measured ratios of the "
    "forest neighbourhood's own rows (3x3 noise covariance of each row, "
    "the shared VIS error scaling with the true ratios): expectation "
    "maximization in every leaf gives each row one factor on its catalogue "
    "weight, averaged over the trees; the drawn row's true ratios are the "
    "measured ratios of a neighbour, drawn from the row's posterior; a row "
    "without an SFR borrows that of a neighbour drawn with weight times the "
    "same likelihood"
)}


@dataclass(frozen=True)
class _ExportedForest:
    """A fitted forest as encoded arrays, and the size of its leaves."""

    trees: list[dict[str, Any]]
    sha256: str
    leaf_counts: list[int]
    median_leaf_rows: list[float]

    @classmethod
    def from_fitted(cls, forest: RandomForestRegressor, features: np.ndarray) -> _ExportedForest:
        digest = hashlib.sha256()
        trees: list[dict[str, Any]] = []
        leaf_counts: list[int] = []
        median_leaf_rows: list[float] = []
        for estimator, leaf_of_row in zip(forest.estimators_, forest.apply(features).T, strict=True):
            arrays = _tree_arrays(estimator.tree_, leaf_of_row)
            encoded: dict[str, Any] = {"node_count": int(estimator.tree_.node_count)}
            for name, values in arrays.items():
                dtype = "<f8" if name == "threshold" else "<i4"
                encoded[f"{name}_zlib_base64"] = encode_array(values, dtype)
                digest.update(
                    np.asarray(values, dtype=dtype, order="C").tobytes(order="C")
                )
            rows_per_node = np.diff(arrays["node_row_start"])
            trees.append(encoded)
            leaf_counts.append(int(np.sum(arrays["children_left"] == -1)))
            median_leaf_rows.append(float(np.median(rows_per_node[rows_per_node > 0])))
        return cls(trees, digest.hexdigest(), leaf_counts, median_leaf_rows)


def _tree_arrays(tree: Any, leaf_of_row: np.ndarray) -> dict[str, np.ndarray]:
    """The nodes of one scikit-learn tree, and the training rows sorted by leaf."""
    assignments = leaf_of_row.astype(np.int64)
    node_row_start = np.zeros(int(tree.node_count) + 1, dtype=np.int32)
    node_row_start[1:] = np.cumsum(
        np.bincount(assignments, minlength=int(tree.node_count)), dtype=np.int64,
    )
    return {
        "feature": np.asarray(tree.feature, dtype=np.int32),
        "threshold": np.asarray(tree.threshold, dtype=np.float64),
        "children_left": np.asarray(tree.children_left, dtype=np.int32),
        "children_right": np.asarray(tree.children_right, dtype=np.int32),
        "row_order": np.argsort(assignments, kind="mergesort").astype(np.int32),
        "node_row_start": node_row_start,
    }


def _read_meta(meta_path: Path) -> dict[str, Any]:
    try:
        return json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Euclid population metadata is unavailable") from exc


def _check_rows(selected: ColorSFRRows, *, minimum_rows: int, expected_catalog_rows: int) -> None:
    row_count = int(selected.weight.size)
    if row_count < minimum_rows:
        raise ValueError(
            f"colour+SFR fit selected only {row_count} rows; at least "
            f"{minimum_rows} are required"
        )
    if expected_catalog_rows and expected_catalog_rows != selected.catalog_rows:
        raise ValueError("The cached Euclid catalogue row count is stale")
    if not np.any(selected.sfr_valid):
        raise ValueError("colour+SFR fit found no usable PHZ SFR rows")


def _sfr_ranks(selected: ColorSFRRows) -> np.ndarray:
    """Weighted rank of each SFR among the valid ones; NaN where the SFR is unknown."""
    valid = selected.sfr_valid
    ranks = np.full(valid.size, np.nan, dtype=np.float64)
    ranks[valid] = weighted_mid_quantiles(selected.log_sfr[valid], selected.weight[valid])
    return ranks


def _encoded_rows(selected: ColorSFRRows, color_weight: np.ndarray | None) -> dict[str, str]:
    """The row table of the artifact: every column encoded, with its digest."""
    columns: dict[str, tuple[np.ndarray, str]] = {
        "ratio": (selected.ratio, "<f4"),
        "ratio_var": (selected.ratio_var, "<f4"),
        "log_sfr": (selected.log_sfr, "<f4"),
        "weight": (selected.weight, "<f4"),
        "sfr_rank": (_sfr_ranks(selected), "<f4"),
        "sfr_valid": (selected.sfr_valid.astype(np.uint8), "|u1"),
        "sfr_class": (selected.sfr_class, "|u1"),
        "vis_snr": (selected.vis_snr, "<f4"),
    }
    if color_weight is not None:
        columns["color_weight"] = (color_weight, "<f4")
    section: dict[str, str] = {}
    for name, (values, dtype) in columns.items():
        section[f"{name}_zlib_base64"] = encode_array(values, dtype)
        section[f"{name}_sha256"] = array_sha256(values, dtype)
    return section


#: What the fingerprint covers besides the digests of the rows: everything that decides the fitted model.
_IDENTITY_KEYS = (
    "version", "kind", "catalog_version", "catalog_sha256", "row_count", "tree_count",
    "min_leaf_weight", "max_features", "sfr_split_censor_logsfr", "fit_seed", "vis_snr_floor",
    "selection", "weight_policy", "tree_sha256", "re_imputation",
)
#: What it also covers in a model of version 3.
_NAMED_MODEL_KEYS = ("noise_removal", "color_weight_iterations", "faint_colors", "faint_limit_mag")


def _calibration_fingerprint(payload: dict[str, Any]) -> str:
    suffix = "_sha256"
    identity = {key: payload[key] for key in _IDENTITY_KEYS}
    identity.update({key: payload[key] for key in _NAMED_MODEL_KEYS if key in payload})
    identity["row_sha256"] = {
        key.removesuffix(suffix): value
        for key, value in payload["rows"].items() if key.endswith(suffix)
    }
    return hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()


def _magnitude_diagnostics(selected: ColorSFRRows, sampler: ConditionalColorSFRSampler) -> dict[str, Any]:
    """Spread, noise and SFR coverage in half-magnitude bins, with the same estimators as the sampler."""
    edges = np.arange(
        math.floor(float(np.min(selected.magnitude))),
        math.ceil(float(np.max(selected.magnitude))) + 0.5,
        0.5,
    )
    bin_index = np.clip(
        np.searchsorted(edges, selected.magnitude, side="right") - 1,
        0, edges.size - 2,
    )
    observed_variance: list[list[float | None]] = []
    noise_variance: list[list[float | None]] = []
    sfr_valid_fraction: list[float | None] = []
    for index in range(edges.size - 1):
        inside = bin_index == index
        weight = selected.weight[inside]
        if not np.any(inside) or float(np.sum(weight)) <= 0.0:
            observed_variance.append([None, None, None])
            noise_variance.append([None, None, None])
            sfr_valid_fraction.append(None)
            continue
        moments = [
            robust_band_moments(
                selected.ratio[inside, band], selected.ratio_var[inside, band], weight)
            for band in range(3)
        ]
        observed_variance.append([observed for _, observed, _ in moments])
        noise_variance.append([noise for _, _, noise in moments])
        sfr_valid_fraction.append(float(
            np.sum(weight[selected.sfr_valid[inside]]) / np.sum(weight)
        ))
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_colors = sampler.mean_colors(centers)
    return {
        "magnitude_edges": edges.tolist(),
        "observed_ratio_variance_by_magnitude": observed_variance,
        "noise_ratio_variance_by_magnitude": noise_variance,
        "sfr_valid_weight_fraction_by_magnitude": sfr_valid_fraction,
        "mean_colors_by_magnitude": {
            "magnitude": centers.tolist(),
            "vis_minus_y": mean_colors[:, 0].tolist(),
            "y_minus_j": mean_colors[:, 1].tolist(),
            "j_minus_h": mean_colors[:, 2].tolist(),
        },
    }


def _fit_diagnostics(
    selected: ColorSFRRows, forest: _ExportedForest, sampler: ConditionalColorSFRSampler,
) -> dict[str, Any]:
    total_weight = float(np.sum(selected.weight))

    def weight_fraction(rows: np.ndarray) -> float:
        return float(np.sum(selected.weight[rows]) / total_weight)

    return {
        "catalog_rows": selected.catalog_rows,
        "selected_rows": int(selected.weight.size),
        "selected_galaxy_weight": total_weight,
        "sfr_valid_rows": int(np.sum(selected.sfr_valid)),
        "sfr_valid_weight_fraction": weight_fraction(selected.sfr_valid),
        "resolved_radius_weight_fraction": weight_fraction(selected.resolved),
        "negative_ratio_row_fraction": [
            float(np.mean(selected.ratio[:, band] <= 0.0)) for band in range(3)
        ],
        "quenched_weight_fraction": weight_fraction(selected.sfr_class == SFR_CLASS_QUENCHED),
        "leaf_count_by_tree": forest.leaf_counts,
        "median_leaf_rows_by_tree": forest.median_leaf_rows,
        **_magnitude_diagnostics(selected, sampler),
    }


def fit_conditional_color_sfr_payload(
    catalog_path: str | Path,
    meta_path: str | Path,
    *,
    radius_law: ConditionalRadiusLaw,
    expected_catalog_version: int = 7,
    require_catalog_version: bool = True,
    tree_count: int = COLOR_SFR_FOREST_TREES,
    min_leaf_weight: float = COLOR_SFR_MIN_LEAF_WEIGHT,
    max_features: float = COLOR_SFR_MAX_FEATURES,
    fit_seed: int = COLOR_SFR_FIT_SEED,
    minimum_rows: int = 200,
    noise_removal: str = ONE_GAUSSIAN,
    faint_colors: str = DEEPEST_ROWS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the ``color_sfr_model`` artifact section plus fit diagnostics.

    ``noise_removal`` says how the sampler removes the measurement noise from the colors.
    ``one_gaussian`` pulls every galaxy toward the median color of its neighborhood and loses
    those far from it, such as most of the red ones. ``measured_colors`` reweights the measured colors
    and keeps them.

    ``faint_colors`` says where a galaxy takes its colors from beyond the magnitude where the rows are no
    fair sample any more (:func:`~euclid_polish_lab.population.color_sfr_rows.representative_magnitude`).
    ``deepest_rows`` takes them from the few rows there, which are redder than the galaxies; ``at_limit``
    from the rows at that magnitude. The measurements behind both are in ``docs/decisions/population.md``.

    ``require_catalog_version`` exists only for local end-to-end smokes on a
    stale cache (every row lands in the unresolved-radius regime there);
    production fits must keep it enabled.
    """
    catalog_path = Path(catalog_path)
    meta = _read_meta(Path(meta_path))
    catalog_version = int(meta.get("catalog_version") or 0)
    if require_catalog_version and catalog_version != expected_catalog_version:
        raise ValueError(
            f"colour+SFR fit requires catalog_version "
            f"{expected_catalog_version}, got {catalog_version}; re-run the "
            "population query to refresh the cache"
        )
    selected = read_color_sfr_rows(catalog_path, radius_law=radius_law)
    _check_rows(
        selected, minimum_rows=int(minimum_rows), expected_catalog_rows=int(meta.get("rows") or 0))
    return fit_color_sfr_rows(
        selected, radius_law=radius_law, catalog_version=catalog_version,
        catalog_sha256=file_sha256(catalog_path), tree_count=tree_count, min_leaf_weight=min_leaf_weight,
        max_features=max_features, fit_seed=fit_seed, noise_removal=noise_removal, faint_colors=faint_colors)


def fit_color_sfr_rows(
    selected: ColorSFRRows,
    *,
    radius_law: ConditionalRadiusLaw,
    catalog_version: int,
    catalog_sha256: str,
    tree_count: int = COLOR_SFR_FOREST_TREES,
    min_leaf_weight: float = COLOR_SFR_MIN_LEAF_WEIGHT,
    max_features: float = COLOR_SFR_MAX_FEATURES,
    fit_seed: int = COLOR_SFR_FIT_SEED,
    noise_removal: str = ONE_GAUSSIAN,
    faint_colors: str = DEEPEST_ROWS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The same as :func:`fit_conditional_color_sfr_payload` for rows that are already selected."""
    if noise_removal not in COLOR_SFR_NOISE_REMOVALS:
        raise ValueError(f"unknown noise removal {noise_removal!r}; use one of {COLOR_SFR_NOISE_REMOVALS}")
    if faint_colors not in COLOR_SFR_FAINT_COLORS:
        raise ValueError(f"unknown faint colors {faint_colors!r}; use one of {COLOR_SFR_FAINT_COLORS}")
    features, targets = color_sfr_split_problem(selected)
    forest = color_sfr_forest(
        float(np.sum(selected.weight)),
        tree_count=tree_count,
        min_leaf_weight=min_leaf_weight,
        max_features=max_features,
        fit_seed=fit_seed,
    )
    forest.fit(features, targets, sample_weight=selected.weight)
    exported = _ExportedForest.from_fitted(forest, features)
    color_weight = (
        row_color_weights(selected, forest.apply(features).T) if noise_removal == MEASURED_COLORS else None)

    is_default = noise_removal == ONE_GAUSSIAN and faint_colors == DEEPEST_ROWS
    payload: dict[str, Any] = {
        "version": COLOR_SFR_MODEL_VERSION if is_default else COLOR_SFR_NAMED_MODEL_VERSION,
        "kind": COLOR_SFR_MODEL_KIND,
        "row_count": int(selected.weight.size),
        "tree_count": int(tree_count),
        "feature_names": list(COLOR_SFR_FEATURE_NAMES),
        "color_space": "nisp_over_vis_2fwhm_flux_ratio",
        "ratio_floor": COLOR_SFR_RATIO_FLOOR,
        "asinh_softening": COLOR_SFR_ASINH_SOFTENING,
        "sfr_units": "log10 Msun/yr (PHZ_PP_MEDIAN_SFR)",
        "activity_threshold_logssfr": QUENCHED_BELOW_LOGSSFR,
        "pathological_logssfr": COLOR_SFR_PATHOLOGICAL_LOGSSFR,
        "deconvolution": _DECONVOLUTION[noise_removal],
        "vis_snr_floor": COLOR_SFR_VIS_SNR_FLOOR,
        "selection": COLOR_SFR_SELECTION,
        "weight_policy": COLOR_SFR_WEIGHT_POLICY,
        "min_leaf_weight": float(min_leaf_weight),
        "min_weight_fraction_leaf": float(forest.min_weight_fraction_leaf),
        "max_features": float(max_features),
        "sfr_split_censor_logsfr": COLOR_SFR_SPLIT_CENSOR_LOGSFR,
        "fit_seed": int(fit_seed),
        "sklearn_version": str(sklearn.__version__),
        "catalog_version": catalog_version,
        "catalog_sha256": catalog_sha256,
        "tree_sha256": exported.sha256,
        "calibration_fingerprint": "",
        "re_imputation": {
            "pivot_mag": float(radius_law.pivot_mag),
            "intercept_log10_arcsec": float(radius_law.intercept_log10_arcsec),
            "slope_log10_arcsec_per_mag": float(radius_law.slope_log10_arcsec_per_mag),
        },
        "rows": _encoded_rows(selected, color_weight),
        "trees": exported.trees,
    }
    if not is_default:
        payload["noise_removal"] = noise_removal
        payload["faint_colors"] = faint_colors
    if noise_removal == MEASURED_COLORS:
        payload["color_weight_iterations"] = COLOR_WEIGHT_ITERATIONS
    if faint_colors == AT_LIMIT:
        payload["faint_limit_mag"] = float(min(selected.representative_mag, np.max(selected.magnitude)))
    payload["calibration_fingerprint"] = _calibration_fingerprint(payload)
    sampler = ConditionalColorSFRSampler(payload)
    return payload, _fit_diagnostics(selected, exported, sampler)
