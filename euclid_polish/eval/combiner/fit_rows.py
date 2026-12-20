"""Fit of the RBF member gate on an in-memory pixel sample, by full-batch L-BFGS."""

from __future__ import annotations

import numpy as np

from euclid_polish.eval.combiner.asinh_space import (
    ASINH_L1_SMOOTH_DELTA,
    BAND_NAMES,
    _all_inference_features,
    _band_scale,
    _member_interval_error_floor,
    _recoverable_error,
    _stretched_psnr_from_mse,
)
from euclid_polish.eval.combiner.centers import (
    CROSS_STAGE_MIN_SEPARATION,
    DEFAULT_WITHIN_STAGE_MIN_SEPARATION,
    _rbf_sigma_from_centers,
    _weighted_kmeans,
)
from euclid_polish.eval.combiner.rbf_gate import RawIncrementalMinMeanMaxRBFCombiner, _softmax_rows
from euclid_polish.eval.combiner.registry import (
    _RAW_FEATURE_NAMES,
    DEFAULT_N_KERNELS,
    RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND,
    RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
    normalize_model_kind,
)

ASINH_L1_GRADIENT_TOL = 1e-7
ASINH_L1_FTOL = 1e-10


def _fit_raw_incremental_minmeanmax_rbf(
    Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray,
    labels: list[str], names: tuple[str, ...], *, n_kernels: int,
    seed: int, residual_abort: float = 1e-3,
    increment_size: int = 16, within_increment_separation: float = 0.35,
    ridge: float = 1e-5, max_optimizer_iterations: int = 500,
    member_validation_psnr: np.ndarray | None = None,
    member_validation_metrics: dict[str, np.ndarray] | None = None,
) -> RawIncrementalMinMeanMaxRBFCombiner:
    """Fit shared convex member-logit RBF blocks from a uniform ensemble.

    Center exclusion applies across every increment, so no two kernels can
    create a near-discontinuous transition in normalized asinh feature space.
    After every increment, all accumulated member-logit coefficients are
    jointly re-optimized with deterministic full-batch L-BFGS. The previous
    optimum plus zero-valued new logits is only the warm start.
    """
    del member_validation_psnr, member_validation_metrics
    rng = np.random.default_rng(seed)
    train_features = _all_inference_features(Xtr)
    val_features = _all_inference_features(Xval)
    reference = np.median(train_features, axis=0)
    q_lo, q_hi = np.quantile(train_features, (0.005, 0.995), axis=0)
    scales = np.maximum((q_hi - q_lo) / 4.0, 1e-3)
    normalized = (train_features - reference[None, :]) / scales[None, :]

    target_k = min(max(1, int(n_kernels)), len(normalized))
    geometry_cap = min(len(normalized), max(50_000, target_k * 1024))
    geometry_idx = (np.arange(len(normalized)) if len(normalized) <= geometry_cap
                    else np.sort(rng.choice(
                        len(normalized), geometry_cap, replace=False)))
    geometry = normalized[geometry_idx]

    band_scales = np.asarray([_band_scale(name) for name in names], np.float64)
    train_targets_asinh = np.arcsinh(
        np.asarray(ytr, np.float64) / band_scales[None, :])
    val_targets_asinh = np.arcsinh(
        np.asarray(yval, np.float64) / band_scales[None, :])
    train_members_asinh = np.arcsinh(
        np.asarray(Xtr, np.float64) / band_scales[None, None, :])
    val_members_asinh = np.arcsinh(
        np.asarray(Xval, np.float64) / band_scales[None, None, :])
    train_error_floor = _member_interval_error_floor(
        train_members_asinh, train_targets_asinh)
    train_pred_asinh = np.mean(train_members_asinh, axis=1)
    val_pred_asinh = np.mean(val_members_asinh, axis=1)
    initial_val_l1 = float(np.mean(np.abs(val_pred_asinh - val_targets_asinh)))
    initial_val_vis_mse = float(np.mean(
        (val_pred_asinh[:, 0] - val_targets_asinh[:, 0]) ** 2))
    output_floors = []
    for ci in range(len(names)):
        positive = np.abs(train_targets_asinh[:, ci])
        positive = positive[positive > 1e-8]
        output_floors.append(max(
            1e-3,
            float(np.quantile(positive, 0.10)) if len(positive) else 1e-3))
    output_floors = np.asarray(output_floors, np.float64)

    all_centers: list[np.ndarray] = []
    all_sigmas: list[np.ndarray] = []
    all_increment_ids: list[np.ndarray] = []
    train_basis = np.empty((len(Xtr), 0), np.float32)
    val_basis = np.empty((len(Xval), 0), np.float32)
    coefficients = np.empty((0, len(labels)), np.float64)
    history: list[dict[str, object]] = []
    best_val_l1 = initial_val_l1
    best_val_vis_mse = initial_val_vis_mse
    best_k = 0
    best_centers = np.empty((0, train_features.shape[1]), np.float64)
    best_sigmas = np.empty((0,), np.float64)
    best_coefficients = np.empty((0, len(labels)), np.float64)
    best_increment_ids = np.empty((0,), np.int32)
    abort_reason = "kernel_limit"
    stage = 0

    def basis(features: np.ndarray, centers: np.ndarray,
              sigmas: np.ndarray, *, chunk_rows: int = 8192) -> np.ndarray:
        out = np.empty((len(features), len(centers)), np.float32)
        widths = np.maximum(np.asarray(sigmas, np.float64), 1e-6)
        normalized_centers = centers / scales[None, :]
        center_norm2 = np.sum(normalized_centers * normalized_centers, axis=1)
        for start in range(0, len(features), max(1, int(chunk_rows))):
            stop = min(len(features), start + max(1, int(chunk_rows)))
            normalized = features[start:stop] / scales[None, :]
            distance2 = (np.sum(normalized * normalized, axis=1)[:, None]
                         + center_norm2[None, :]
                         - 2.0 * normalized @ normalized_centers.T)
            np.maximum(distance2, 0.0, out=distance2)
            out[start:stop] = np.exp(
                -0.5 * distance2
                / (widths[None, :] * widths[None, :])).astype(np.float32)
        return out

    def jointly_optimize(phi: np.ndarray, initial: np.ndarray):
        from scipy.optimize import minimize

        k = phi.shape[1]
        members = len(labels)
        normalization = float(max(1, len(phi) * len(names)))

        def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
            current = np.asarray(flat, np.float64).reshape(k, members)
            weights = _softmax_rows(phi @ current)
            prediction_asinh = np.einsum(
                "nm,nmc->nc", weights, train_members_asinh, optimize=True)
            error = prediction_asinh - train_targets_asinh
            smooth = np.sqrt(error * error + ASINH_L1_SMOOTH_DELTA ** 2)
            data_loss = float(np.sum(
                smooth - ASINH_L1_SMOOTH_DELTA) / normalization)
            regularization = 0.5 * float(ridge) * float(np.sum(current ** 2))
            prediction_gradient = (error / smooth) / normalization
            weight_gradient = np.einsum(
                "nc,nmc->nm", prediction_gradient,
                train_members_asinh, optimize=True)
            logit_gradient = weights * (
                weight_gradient
                - np.sum(weight_gradient * weights, axis=1, keepdims=True))
            gradient = phi.T @ logit_gradient + float(ridge) * current
            return data_loss + regularization, gradient.reshape(-1)

        x = np.asarray(initial, np.float64).reshape(-1)
        total_iterations = 0
        result = None
        for _attempt in range(2):
            result = minimize(
                objective, x, method="L-BFGS-B", jac=True,
                options={"maxiter": max(1, int(max_optimizer_iterations)),
                         "maxls": 40, "ftol": ASINH_L1_FTOL,
                         "gtol": ASINH_L1_GRADIENT_TOL})
            total_iterations += int(result.nit)
            x = np.asarray(result.x, np.float64)
            if bool(result.success) or int(result.status) != 1:
                break
        if result is None:
            raise RuntimeError("joint optimizer did not run")
        final_loss, final_gradient = objective(x)
        return (
            x.reshape(k, members), bool(result.success), [total_iterations],
            float(np.max(np.abs(final_gradient))), float(final_loss),
            str(result.message),
        )

    while sum(len(batch) for batch in all_centers) < target_k:
        placement_recoverable_error = _recoverable_error(
            train_pred_asinh, train_targets_asinh, train_error_floor)
        row_placement_weight = np.mean(placement_recoverable_error, axis=1)
        max_placement_weight = float(np.max(row_placement_weight))
        if max_placement_weight <= float(residual_abort):
            abort_reason = "all_train_recoverable_errors_below_threshold"
            break
        stage += 1
        used = sum(len(batch) for batch in all_centers)
        add_count = min(max(1, int(increment_size)), target_k - used)
        center_weight = row_placement_weight[geometry_idx]
        existing_norm = (
            np.concatenate([
                (batch - reference[None, :]) / scales[None, :]
                for batch in all_centers
            ], axis=0)
            if all_centers else None
        )
        new_norm = _weighted_kmeans(
            geometry, center_weight, add_count, seed=seed + stage,
            existing_centers=existing_norm,
            min_separation=float(within_increment_separation),
            existing_min_separation=float(CROSS_STAGE_MIN_SEPARATION))
        if not len(new_norm):
            abort_reason = "global_center_separation_exhausted"
            break
        new_sigma = _rbf_sigma_from_centers(new_norm)
        new_sigmas = np.full(len(new_norm), new_sigma, np.float64)
        new_centers = new_norm * scales[None, :] + reference[None, :]
        phi_train = basis(train_features, new_centers, new_sigmas)
        phi_val = basis(val_features, new_centers, new_sigmas)
        train_basis = np.concatenate((train_basis, phi_train), axis=1)
        val_basis = np.concatenate((val_basis, phi_val), axis=1)
        coefficients = np.concatenate(
            (coefficients, np.zeros((len(new_centers), len(labels)), np.float64)),
            axis=0)
        initial_coefficients = coefficients.copy()
        (coefficients, optimizer_converged, optimizer_iterations_by_band,
         optimizer_gradient_inf, optimizer_loss,
         optimizer_message) = jointly_optimize(train_basis, coefficients)
        parameter_delta_norm = float(np.linalg.norm(
            coefficients - initial_coefficients))
        new_block_norm = float(np.linalg.norm(coefficients[used:]))
        optimizer_progress = bool(
            sum(optimizer_iterations_by_band) > 0
            and parameter_delta_norm > 1e-10)
        train_weights = _softmax_rows(train_basis @ coefficients)
        train_pred_asinh = np.einsum(
            "nm,nmc->nc", train_weights, train_members_asinh, optimize=True)
        train_recoverable_error = _recoverable_error(
            train_pred_asinh, train_targets_asinh, train_error_floor)
        val_weights = _softmax_rows(val_basis @ coefficients)
        val_pred_asinh = np.einsum(
            "nm,nmc->nc", val_weights, val_members_asinh, optimize=True)

        all_centers.append(new_centers)
        all_sigmas.append(new_sigmas)
        all_increment_ids.append(np.full(len(new_norm), stage, np.int32))
        total_k = sum(len(batch) for batch in all_centers)
        train_l1 = float(np.mean(np.abs(train_pred_asinh - train_targets_asinh)))
        val_l1 = float(np.mean(np.abs(val_pred_asinh - val_targets_asinh)))
        val_vis_mse = float(np.mean(
            (val_pred_asinh[:, 0] - val_targets_asinh[:, 0]) ** 2))
        selected = bool(
            optimizer_progress and np.isfinite(val_vis_mse) and np.isfinite(val_l1)
            and val_vis_mse < best_val_vis_mse - 1e-12
            and val_l1 < best_val_l1 - 1e-9)
        if selected:
            best_val_l1 = val_l1
            best_val_vis_mse = val_vis_mse
            best_k = total_k
            best_centers = np.concatenate(all_centers, axis=0).copy()
            best_sigmas = np.concatenate(all_sigmas).copy()
            best_coefficients = coefficients.copy()
            best_increment_ids = np.concatenate(all_increment_ids).copy()
        history.append({
            "stage": stage,
            "n_centers": int(total_k),
            "added_centers": int(len(new_norm)),
            "sigma": float(new_sigma),
            "train_mean_residual": train_l1,
            "train_max_residual": float(np.max(np.mean(
                np.abs(train_targets_asinh - train_pred_asinh), axis=1))),
            "train_mean_minimum_possible_l1": float(np.mean(train_error_floor)),
            "center_weight_mean_recoverable_l1": float(
                np.mean(placement_recoverable_error)),
            "center_weight_max_recoverable_l1": max_placement_weight,
            "train_mean_recoverable_l1": float(
                np.mean(train_recoverable_error)),
            "train_max_recoverable_l1": float(np.max(np.mean(
                train_recoverable_error, axis=1))),
            "val_l1": val_l1,
            "val_vis_asinh_mse": val_vis_mse,
            "val_vis_asinh_psnr": _stretched_psnr_from_mse(val_vis_mse),
            "val_improvement_from_uniform_asinh_mean": initial_val_l1 - val_l1,
            "selected_by_validation": selected,
            "optimizer_converged": bool(optimizer_converged),
            "optimizer_iterations": int(sum(optimizer_iterations_by_band)),
            "optimizer_iterations_by_band": [
                int(value) for value in optimizer_iterations_by_band],
            "optimizer_gradient_inf": float(optimizer_gradient_inf),
            "optimizer_objective": float(optimizer_loss),
            "optimizer_message": optimizer_message,
            "optimizer_progress": optimizer_progress,
            "parameter_delta_norm": parameter_delta_norm,
            "new_block_norm": new_block_norm,
        })
        if not optimizer_progress:
            abort_reason = "joint_optimizer_stalled_after_increment"
            break

    # Validation chooses a prefix of complete increments, including the exact
    # uniform convex average when every learned block generalizes poorly.
    centers = best_centers
    sigmas = best_sigmas
    coefficients = best_coefficients
    increment_ids = best_increment_ids
    return RawIncrementalMinMeanMaxRBFCombiner(
        member_labels=labels, n_kernels=int(best_k),
        coefficients=coefficients.astype(np.float32),
        centers=centers.astype(np.float32), scales=scales.astype(np.float32),
        sigmas=sigmas.astype(np.float32), increment_ids=increment_ids,
        reference_features=reference.astype(np.float32),
        output_floors=output_floors.astype(np.float32), band_names=names,
        baseline_member_index=None,
        val_l1=float(best_val_l1),
        fit_meta={
            "shared_across_bands": True,
            "features": "all member asinh inferences",
            "feature_schema": _RAW_FEATURE_NAMES[0],
            "feature_dimension": int(train_features.shape[1]),
            "input_members": int(Xtr.shape[1]),
            "input_bands": int(Xtr.shape[2]),
            "initial_prediction": "uniform_member_average_in_asinh_space",
            "baseline_member_index": None,
            "baseline_selection_metric": "not_applicable_convex_member_gate",
            "input_space": "per_band_asinh",
            "output": "shared_weight_convex_member_average_in_asinh_space",
            "output_space": "per_band_asinh_then_electrons",
            "output_activation": "member_softmax_then_asinh_average_then_sinh",
            "signed_sky_subtracted_output": True,
            "loss": "smooth_asinh_l1_plus_ridge",
            "coefficient_parameterization": "rbf_member_logits",
            "ridge_normalized_coefficient_l2": float(ridge),
            "optimizer": "joint_full_batch_lbfgs_after_every_increment",
            "optimizer_acceptance": (
                "joint validation equal-band asinh-L1 and VIS asinh-MSE "
                "improvement plus nonzero parameter progress; "
                "solver convergence is diagnostic"),
            "validation_prefix_metric": "joint_asinh_L1_and_VIS_asinh_MSE",
            "optimizer_warm_start": "previous_joint_optimum_plus_zero_new_block",
            "optimizer_max_iterations_per_call": int(max_optimizer_iterations),
            "optimizer_max_continuations": 2,
            "requested_kernels": int(target_k),
            "selected_kernels": int(best_k),
            "learned_parameter_count": int(best_k * len(labels)),
            "stored_parameter_count": int(best_k * (train_features.shape[1]
                                                       + len(labels))),
            "increment_size": int(increment_size),
            "within_increment_min_separation_normalized": float(
                within_increment_separation),
            "cross_increment_min_separation_normalized": float(
                CROSS_STAGE_MIN_SEPARATION),
            "minimum_center_separation_normalized": float(min(
                within_increment_separation, CROSS_STAGE_MIN_SEPARATION)),
            "kernel_width_rule": "per_increment_median_nearest_distance_x1.25",
            "residual_weight": "current_equal_band_recoverable_asinh_l1",
            "center_weight_rule": (
                "mean(max(abs(current-target)-distance(target,"
                "[member_min,member_max]),0)) across bands in asinh space"),
            "minimum_possible_error": (
                "per-band distance from target to the member-prediction interval"),
            "asinh_scales_e": band_scales.tolist(),
            "asinh_l1_smooth_delta": float(ASINH_L1_SMOOTH_DELTA),
            "asinh_l1_gradient_tolerance": float(ASINH_L1_GRADIENT_TOL),
            "asinh_l1_function_tolerance": float(ASINH_L1_FTOL),
            "residual_abort_threshold_asinh": float(residual_abort),
            "initial_val_l1": float(initial_val_l1),
            "initial_val_vis_asinh_mse": float(initial_val_vis_mse),
            "initial_val_vis_asinh_psnr": _stretched_psnr_from_mse(
                initial_val_vis_mse),
            "selected_val_vis_asinh_mse": float(best_val_vis_mse),
            "selected_val_vis_asinh_psnr": _stretched_psnr_from_mse(
                best_val_vis_mse),
            "center_history": history,
            "center_abort_reason": abort_reason,
        })


def fit_combiner(
    buffer,
    member_labels,
    *,
    band_names=BAND_NAMES,
    n_kernels: int = DEFAULT_N_KERNELS,
    seed: int = 0,
    holdout: float = 0.1,
    model_kind: str = RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
    member_validation_psnr: np.ndarray | None = None,
    member_validation_metrics: dict[str, np.ndarray] | None = None,
    **_unused,
) -> RawIncrementalMinMeanMaxRBFCombiner:
    """Fit the asinh-space combiner from aligned electron-domain inputs."""
    model_kind = normalize_model_kind(model_kind)
    if model_kind == RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND:
        raise ValueError(
            "the frozen-block combiner requires fit_combiner_minibatched")
    X, y = buffer
    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.float32)
    labels = [str(label) for label in member_labels]
    names = tuple(band_names)
    if X.ndim != 3 or y.ndim != 2 or len(X) != len(y):
        raise ValueError(f"expected (N,M,C)/(N,C), got {X.shape}/{y.shape}")
    if not len(X) or X.shape[1] != len(labels) or X.shape[2] != len(names):
        raise ValueError("combiner fit buffer does not match members/bands")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(X))
    if len(X) == 1:
        train_idx = val_idx = order
    else:
        n_val = min(len(X) - 1, max(1, int(round(len(X) * float(holdout)))))
        val_idx, train_idx = order[:n_val], order[n_val:]
    return _fit_raw_incremental_minmeanmax_rbf(
        X[train_idx], y[train_idx], X[val_idx], y[val_idx], labels, names,
        n_kernels=int(n_kernels), seed=int(seed),
        within_increment_separation=DEFAULT_WITHIN_STAGE_MIN_SEPARATION,
        member_validation_psnr=member_validation_psnr,
        member_validation_metrics=member_validation_metrics,
    )
