"""Fit of the RBF member gate on every pixel of streamed fields, by minibatch Adam."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np

from euclid_polish.eval.combiner.asinh_space import (
    ASINH_L1_SMOOTH_DELTA,
    BAND_NAMES,
    _all_inference_features,
    _band_scale,
    _best_member_achievable_l1_gain,
    _stretched_psnr_from_mse,
)
from euclid_polish.eval.combiner.centers import (
    CROSS_STAGE_MIN_SEPARATION,
    DEFAULT_WITHIN_STAGE_MIN_SEPARATION,
    MAX_MINIBATCH_RBF_SIGMA,
    _local_capped_rbf_sigmas,
    _weighted_separated_center_indices,
)
from euclid_polish.eval.combiner.rbf_gate import (
    RawIncrementalMinMeanMaxRBFCombiner,
    _best_psnr_initial_logits,
    _rbf_basis_matrix,
    _softmax_rows,
)
from euclid_polish.eval.combiner.registry import (
    _RAW_FEATURE_NAMES,
    DEFAULT_N_KERNELS,
    RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND,
    RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
    normalize_model_kind,
)


def fit_combiner_minibatched(
    field_factory: Callable[
        [Sequence[int]],
        Iterable[tuple[int, np.ndarray, np.ndarray]],
    ],
    field_indices: Sequence[int],
    member_labels: Sequence[str],
    *,
    band_names: Sequence[str] = BAND_NAMES,
    n_kernels: int = DEFAULT_N_KERNELS,
    seed: int = 0,
    holdout_fields: float = 0.1,
    batch_rows: int = 8192,
    epochs: int = 1,
    learning_rate: float = 0.01,
    ridge: float = 1e-5,
    normalizer_rows: int = 100_000,
    candidate_rows: int | None = None,
    increment_size: int = 16,
    initial_best_weight: float = 0.99,
    model_kind: str = RAW_INCREMENTAL_MINMEANMAX_RBF_KIND,
    member_validation_psnr: np.ndarray | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> RawIncrementalMinMeanMaxRBFCombiner:
    """Fit staged shared-band RBF logits from every streamed field pixel.

    Each stage rescans the training fields for improvement that is definitely
    attainable by selecting one shared four-band member and adds at most 16
    weighted K-means++ centers.  The original kind jointly refits every
    accumulated coefficient plus the global logits.  The separate frozen kind
    keeps the global logits and all prior blocks fixed, trains only the newest
    block, and zeros a block that does not improve whole-field validation L1.
    """
    model_kind = normalize_model_kind(model_kind)
    freeze_previous_blocks = (
        model_kind == RAW_INCREMENTAL_FROZEN_MINMEANMAX_RBF_KIND)
    labels = [str(value) for value in member_labels]
    names = tuple(str(value) for value in band_names)
    indices = np.asarray(sorted({int(value) for value in field_indices}), np.int64)
    if not len(indices):
        raise ValueError("minibatched combiner needs at least one field")
    if not labels or not names:
        raise ValueError("minibatched combiner needs members and bands")

    split_rng = np.random.default_rng(int(seed))
    shuffled_fields = split_rng.permutation(indices)
    if len(indices) == 1:
        train_fields = val_fields = indices.copy()
    else:
        n_val_fields = min(
            len(indices) - 1,
            max(1, int(round(len(indices) * float(holdout_fields)))),
        )
        val_fields = np.sort(shuffled_fields[:n_val_fields])
        train_fields = np.sort(shuffled_fields[n_val_fields:])

    def tick(position: int, total: int, label: str) -> None:
        if progress is not None:
            progress(int(position), int(total), str(label))

    # Pass 1: collect a bounded reservoir for robust feature normalization and
    # compute a pixel-weighted training PSNR fallback for the global prior.
    normalization_member_rows: list[np.ndarray] = []
    normalization_targets: list[np.ndarray] = []
    normalization_per_field = max(
        256, int(np.ceil(max(1, int(normalizer_rows)) / len(train_fields))))
    normalizer_rng = np.random.default_rng(int(seed) + 101)
    train_pixel_count = 0
    vis_index = names.index("VIS") if "VIS" in names else 0
    vis_scale = float(_band_scale(names[vis_index]))
    member_vis_squared = np.zeros(len(labels), np.float64)
    member_vis_pixels = 0
    for position, (field_index, raw0, target0) in enumerate(
            field_factory(train_fields.tolist()), 1):
        raw = np.asarray(raw0, np.float32)
        target = np.asarray(target0, np.float32)
        if raw.ndim != 4 or target.ndim != 3:
            raise ValueError(
                f"expected (M,H,W,C)/(H,W,C), got {raw.shape}/{target.shape}")
        if raw.shape[0] != len(labels) or raw.shape[-1] != len(names):
            raise ValueError("streamed field does not match members/bands")
        pixels = raw.reshape(len(labels), -1, len(names)).transpose(1, 0, 2)
        targets = target.reshape(-1, len(names))
        train_pixel_count += len(pixels)
        members_vis_asinh = np.arcsinh(
            np.asarray(raw[..., vis_index], np.float64) / vis_scale)
        target_vis_asinh = np.arcsinh(
            np.asarray(target[..., vis_index], np.float64) / vis_scale)
        member_vis_squared += np.sum(
            (members_vis_asinh - target_vis_asinh[None, ...]) ** 2,
            axis=(1, 2),
        )
        member_vis_pixels += int(target_vis_asinh.size)
        take = min(len(pixels), normalization_per_field)
        picked = normalizer_rng.choice(len(pixels), size=take, replace=False)
        normalization_member_rows.append(pixels[picked])
        normalization_targets.append(targets[picked])
        tick(position, len(train_fields),
             f"feature normalization field {field_index}")
    if not normalization_member_rows:
        raise ValueError("streamed training fields produced no pixels")

    normalization_pixels = np.concatenate(normalization_member_rows)
    normalization_features = _all_inference_features(normalization_pixels)
    reference = np.median(normalization_features, axis=0)
    q_lo, q_hi = np.quantile(
        normalization_features, (0.005, 0.995), axis=0)
    feature_scales = np.maximum((q_hi - q_lo) / 4.0, 1e-3)
    band_scales = np.asarray([_band_scale(name) for name in names], np.float64)

    supplied_psnr = (None if member_validation_psnr is None
                     else np.asarray(member_validation_psnr, np.float64))
    if (supplied_psnr is not None
            and supplied_psnr.shape == (len(labels),)
            and np.any(np.isfinite(supplied_psnr))):
        initialization_psnr = supplied_psnr.copy()
        psnr_source = "supplied member evaluation PSNR"
    else:
        initialization_psnr = np.asarray([
            _stretched_psnr_from_mse(value / max(1, member_vis_pixels))
            for value in member_vis_squared
        ], np.float64)
        psnr_source = "streamed training-field VIS asinh PSNR"
    initial_global_logits, initial_probabilities, best_member_index = (
        _best_psnr_initial_logits(
            initialization_psnr, best_weight=float(initial_best_weight)))

    target_k = max(1, int(n_kernels))
    candidate_cap = max(target_k, int(candidate_rows or max(
        16_384, min(131_072, target_k * 64))))
    per_field_candidates = max(
        64, int(np.ceil(candidate_cap / len(train_fields))))
    basis_element_budget = 4_000_000

    positive_targets = np.abs(np.arcsinh(
        np.asarray(np.concatenate(normalization_targets), np.float64)
        / band_scales[None, :]))
    output_floors = []
    for channel in range(len(names)):
        positive = positive_targets[:, channel]
        positive = positive[positive > 1e-8]
        output_floors.append(max(
            1e-3,
            float(np.quantile(positive, 0.10)) if len(positive) else 1e-3,
        ))
    output_floors = np.asarray(output_floors, np.float64)

    def basis_rows(batch: np.ndarray, centers: np.ndarray,
                   sigmas: np.ndarray) -> np.ndarray:
        return _rbf_basis_matrix(
            _all_inference_features(batch), centers, feature_scales, sigmas)

    def predict_asinh(batch: np.ndarray, centers: np.ndarray,
                      sigmas: np.ndarray, theta: np.ndarray,
                      global_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        members_asinh = np.arcsinh(
            np.asarray(batch, np.float64) / band_scales[None, None, :])
        logits = global_logits[None, :]
        if len(centers):
            logits = logits + basis_rows(batch, centers, sigmas) @ theta
        weights = _softmax_rows(logits)
        prediction = np.einsum(
            "nm,nmc->nc", weights, members_asinh, optimize=True)
        return prediction, members_asinh

    def effective_rows(center_count: int) -> int:
        return max(1, min(
            max(1, int(batch_rows)),
            basis_element_budget // max(1, int(center_count)),
        ))

    def evaluate(centers: np.ndarray, sigmas: np.ndarray, theta: np.ndarray,
                 global_logits: np.ndarray, selected_fields: np.ndarray,
                 label: str) -> tuple[float, float, int]:
        l1_total = 0.0
        vis_squared_total = 0.0
        pixel_total = 0
        rows = effective_rows(len(centers))
        for position, (field_index, raw0, target0) in enumerate(
                field_factory(selected_fields.tolist()), 1):
            raw = np.asarray(raw0, np.float32)
            target = np.asarray(target0, np.float32)
            pixels = raw.reshape(
                len(labels), -1, len(names)).transpose(1, 0, 2)
            targets = target.reshape(-1, len(names))
            for start in range(0, len(pixels), rows):
                stop = min(len(pixels), start + rows)
                batch = pixels[start:stop]
                prediction_asinh, _ = predict_asinh(
                    batch, centers, sigmas, theta, global_logits)
                target_asinh = np.arcsinh(
                    np.asarray(targets[start:stop], np.float64)
                    / band_scales[None, :])
                error = prediction_asinh - target_asinh
                l1_total += float(np.sum(np.abs(error)))
                vis_squared_total += float(np.sum(error[:, 0] ** 2))
                pixel_total += len(error)
            tick(position, len(selected_fields),
                 f"{label} field {field_index}")
        if pixel_total <= 0:
            raise ValueError("streamed validation fields produced no pixels")
        return (
            l1_total / (pixel_total * len(names)),
            vis_squared_total / pixel_total,
            pixel_total,
        )

    candidate_rng = np.random.default_rng(int(seed) + 211)

    def collect_candidates(stage: int, centers: np.ndarray,
                           sigmas: np.ndarray, theta: np.ndarray,
                           global_logits: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray, float, float]:
        candidate_member_rows: list[np.ndarray] = []
        candidate_weights: list[np.ndarray] = []
        gain_sum = 0.0
        gain_count = 0
        gain_max = 0.0
        rows = effective_rows(len(centers))
        for position, (field_index, raw0, target0) in enumerate(
                field_factory(train_fields.tolist()), 1):
            raw = np.asarray(raw0, np.float32)
            target = np.asarray(target0, np.float32)
            pixels = raw.reshape(
                len(labels), -1, len(names)).transpose(1, 0, 2)
            targets = target.reshape(-1, len(names))
            gains = np.empty(len(pixels), np.float32)
            for start in range(0, len(pixels), rows):
                stop = min(len(pixels), start + rows)
                prediction, members_asinh = predict_asinh(
                    pixels[start:stop], centers, sigmas, theta, global_logits)
                target_asinh = np.arcsinh(
                    np.asarray(targets[start:stop], np.float64)
                    / band_scales[None, :])
                gain, _ = _best_member_achievable_l1_gain(
                    members_asinh, target_asinh, prediction)
                gains[start:stop] = gain.astype(np.float32)
            gain_sum += float(np.sum(gains, dtype=np.float64))
            gain_count += len(gains)
            gain_max = max(gain_max, float(np.max(gains, initial=0.0)))
            hard_take = min(
                len(pixels), max(1, int(per_field_candidates * 0.8)))
            hard = (np.arange(len(pixels)) if hard_take == len(pixels)
                    else np.argpartition(
                        gains, len(gains) - hard_take)[-hard_take:])
            remaining_take = min(
                len(pixels) - hard_take,
                max(0, per_field_candidates - hard_take),
            )
            if remaining_take:
                available = np.ones(len(pixels), bool)
                available[hard] = False
                random_rows = candidate_rng.choice(
                    np.flatnonzero(available),
                    size=remaining_take,
                    replace=False,
                )
                chosen = np.concatenate((hard, random_rows))
            else:
                chosen = hard
            candidate_member_rows.append(pixels[chosen])
            candidate_weights.append(np.maximum(gains[chosen], 1e-12))
            tick(position, len(train_fields),
                 f"stage {stage} achievable-gain scan field {field_index}")
        candidates = np.concatenate(candidate_member_rows)
        placement = np.concatenate(candidate_weights).astype(np.float64)
        if len(candidates) > candidate_cap:
            keep = np.argpartition(placement, -candidate_cap)[-candidate_cap:]
            candidates = candidates[keep]
            placement = placement[keep]
        return (
            candidates,
            placement,
            gain_sum / max(1, gain_count),
            gain_max,
        )

    centers = np.empty((0, len(labels) * len(names)), np.float64)
    sigmas = np.empty((0,), np.float64)
    increment_ids = np.empty((0,), np.int32)
    theta = np.empty((0, len(labels)), np.float64)
    global_logits = initial_global_logits.copy()
    initial_val_l1, initial_val_vis_mse, val_pixel_count = evaluate(
        centers, sigmas, theta, global_logits, val_fields,
        "best-PSNR initialization validation")
    best_val_l1 = initial_val_l1
    best_val_vis_mse = initial_val_vis_mse
    best_centers = centers.copy()
    best_sigmas = sigmas.copy()
    best_increment_ids = increment_ids.copy()
    best_theta = theta.copy()
    best_global_logits = global_logits.copy()
    accepted_kernel_mask = np.empty((0,), bool)
    best_accepted_kernel_mask = accepted_kernel_mask.copy()
    best_stage = 0
    history: list[dict[str, object]] = []
    optimizer_rng = np.random.default_rng(int(seed) + 307)
    abort_reason = "kernel_limit"
    stage = 0
    last_candidate_count = 0

    while len(centers) < target_k:
        stage += 1
        candidates, placement_weights, mean_gain, max_gain = collect_candidates(
            stage, centers, sigmas, theta, global_logits)
        last_candidate_count = len(candidates)
        if max_gain <= 1e-12 or not np.any(placement_weights > 1e-12):
            abort_reason = "no_remaining_best_member_achievable_gain"
            break
        candidate_features = _all_inference_features(candidates)
        normalized_candidates = (
            candidate_features - reference[None, :]) / feature_scales[None, :]
        existing_normalized = (
            (centers - reference[None, :]) / feature_scales[None, :]
            if len(centers) else None)
        add_count = min(max(1, int(increment_size)), target_k - len(centers))
        center_rows = _weighted_separated_center_indices(
            normalized_candidates,
            placement_weights,
            add_count,
            min_separation=DEFAULT_WITHIN_STAGE_MIN_SEPARATION,
            existing_centers=existing_normalized,
            existing_min_separation=CROSS_STAGE_MIN_SEPARATION,
            seed=int(seed) + 223 + stage,
        )
        if not len(center_rows):
            abort_reason = "global_center_separation_limited"
            break
        new_centers = candidate_features[center_rows].astype(np.float64)
        new_normalized = normalized_candidates[center_rows]
        combined_normalized = (
            new_normalized if existing_normalized is None
            else np.concatenate((existing_normalized, new_normalized), axis=0))
        new_sigmas = _local_capped_rbf_sigmas(combined_normalized)[-len(new_centers):]
        used = len(centers)
        centers = np.concatenate((centers, new_centers), axis=0)
        sigmas = np.concatenate((sigmas, new_sigmas))
        increment_ids = np.concatenate((
            increment_ids,
            np.full(len(new_centers), stage, np.int32),
        ))
        theta = np.concatenate((
            theta,
            np.zeros((len(new_centers), len(labels)), np.float64),
        ), axis=0)
        accepted_kernel_mask = np.concatenate((
            accepted_kernel_mask,
            np.full(len(new_centers), not freeze_previous_blocks, bool),
        ))

        # The original model jointly refits all accumulated parameters.  The
        # additive comparison model has separate state and updates only the
        # newly appended rows; its prior gate is therefore exactly preserved.
        optimized_theta = theta[used:] if freeze_previous_blocks else theta
        theta_first = np.zeros_like(optimized_theta)
        theta_second = np.zeros_like(optimized_theta)
        global_first = np.zeros_like(global_logits)
        global_second = np.zeros_like(global_logits)
        frozen_prefix_before = theta[:used].copy()
        frozen_global_before = global_logits.copy()
        adam_step = 0
        stage_l1_total = 0.0
        stage_pixel_count = 0
        batches = 0
        rows = effective_rows(len(centers))
        for epoch in range(1, max(1, int(epochs)) + 1):
            for position, (field_index, raw0, target0) in enumerate(
                    field_factory(train_fields.tolist()), 1):
                raw = np.asarray(raw0, np.float32)
                target = np.asarray(target0, np.float32)
                pixels = raw.reshape(
                    len(labels), -1, len(names)).transpose(1, 0, 2)
                targets = target.reshape(-1, len(names))
                order = optimizer_rng.permutation(len(pixels))
                for start in range(0, len(order), rows):
                    chosen = order[start:start + rows]
                    batch = pixels[chosen]
                    target_batch = targets[chosen]
                    phi = basis_rows(batch, centers, sigmas)
                    members_asinh = np.arcsinh(
                        np.asarray(batch, np.float64)
                        / band_scales[None, None, :])
                    member_weights = _softmax_rows(
                        global_logits[None, :] + phi @ theta)
                    prediction_asinh = np.einsum(
                        "nm,nmc->nc", member_weights, members_asinh,
                        optimize=True)
                    target_asinh = np.arcsinh(
                        np.asarray(target_batch, np.float64)
                        / band_scales[None, :])
                    error = prediction_asinh - target_asinh
                    smooth = np.sqrt(
                        error * error + ASINH_L1_SMOOTH_DELTA ** 2)
                    prediction_gradient = (
                        error / smooth) / (len(batch) * len(names))
                    weight_gradient = np.einsum(
                        "nc,nmc->nm", prediction_gradient,
                        members_asinh, optimize=True)
                    logit_gradient = member_weights * (
                        weight_gradient - np.sum(
                            weight_gradient * member_weights,
                            axis=1, keepdims=True))
                    if freeze_previous_blocks:
                        theta_gradient = (
                            phi[:, used:].T @ logit_gradient
                            + float(ridge) * theta[used:])
                        global_gradient = np.zeros_like(global_logits)
                    else:
                        theta_gradient = (
                            phi.T @ logit_gradient + float(ridge) * theta)
                        global_gradient = np.sum(logit_gradient, axis=0)
                    adam_step += 1
                    theta_first = 0.9 * theta_first + 0.1 * theta_gradient
                    theta_second = (
                        0.999 * theta_second + 0.001 * theta_gradient ** 2)
                    correction1 = 1.0 - 0.9 ** adam_step
                    correction2 = 1.0 - 0.999 ** adam_step
                    theta_update = float(learning_rate) * (
                        theta_first / correction1) / (
                            np.sqrt(theta_second / correction2) + 1e-8)
                    if freeze_previous_blocks:
                        theta[used:] -= theta_update
                    else:
                        theta -= theta_update
                        global_first = (
                            0.9 * global_first + 0.1 * global_gradient)
                        global_second = (
                            0.999 * global_second
                            + 0.001 * global_gradient ** 2)
                        global_logits -= float(learning_rate) * (
                            global_first / correction1) / (
                            np.sqrt(global_second / correction2) + 1e-8)
                        global_logits -= np.mean(global_logits)
                    stage_l1_total += float(np.sum(np.abs(error)))
                    stage_pixel_count += len(batch)
                    batches += 1
                tick(position, len(train_fields),
                     f"stage {stage} refit {epoch}/{epochs} field {field_index}")

        val_l1, val_vis_mse, _ = evaluate(
            centers, sigmas, theta, global_logits, val_fields,
            f"stage {stage} validation")
        selected = bool(
            np.isfinite(val_l1) and val_l1 < best_val_l1 - 1e-9)
        candidate_block_norm = float(np.linalg.norm(theta[used:]))
        frozen_prefix_delta = float(np.linalg.norm(
            theta[:used] - frozen_prefix_before))
        frozen_global_delta = float(np.linalg.norm(
            global_logits - frozen_global_before))
        if selected:
            if freeze_previous_blocks:
                accepted_kernel_mask[used:] = True
            best_val_l1 = val_l1
            best_val_vis_mse = val_vis_mse
            best_centers = centers.copy()
            best_sigmas = sigmas.copy()
            best_increment_ids = increment_ids.copy()
            best_theta = theta.copy()
            best_global_logits = global_logits.copy()
            best_accepted_kernel_mask = accepted_kernel_mask.copy()
            best_stage = stage
        elif freeze_previous_blocks:
            # Keep the attempted centers for cross-stage separation, but make
            # their rejected block exactly neutral before placing the next one.
            theta[used:] = 0.0
        history.append({
            "stage": int(stage),
            "epoch": int(max(1, int(epochs))),
            "n_centers": int(len(centers)),
            "added_centers": int(len(new_centers)),
            "train_pixels": int(stage_pixel_count),
            "train_l1": float(
                stage_l1_total / max(1, stage_pixel_count * len(names))),
            "candidate_pixels": int(len(candidates)),
            "candidate_mean_achievable_gain": float(mean_gain),
            "candidate_max_achievable_gain": float(max_gain),
            "val_pixels": int(val_pixel_count),
            "val_l1": float(val_l1),
            "accepted_val_l1": float(best_val_l1),
            "val_vis_asinh_mse": float(val_vis_mse),
            "val_vis_asinh_psnr": _stretched_psnr_from_mse(val_vis_mse),
            "selected_by_validation": selected,
            "optimizer_iterations": int(batches),
            "optimizer_progress": bool(batches > 0),
            "new_block_norm": candidate_block_norm,
            "accepted_kernels": int(np.count_nonzero(
                accepted_kernel_mask)),
            "block_retained": bool(selected or not freeze_previous_blocks),
            "frozen_prefix_delta_norm": frozen_prefix_delta,
            "frozen_global_logit_delta_norm": frozen_global_delta,
        })

    if freeze_previous_blocks:
        best_centers = best_centers[best_accepted_kernel_mask]
        best_sigmas = best_sigmas[best_accepted_kernel_mask]
        best_increment_ids = best_increment_ids[best_accepted_kernel_mask]
        best_theta = best_theta[best_accepted_kernel_mask]
    selected_k = len(best_centers)

    return RawIncrementalMinMeanMaxRBFCombiner(
        member_labels=labels,
        n_kernels=int(selected_k),
        coefficients=best_theta.astype(np.float32),
        centers=best_centers.astype(np.float32),
        scales=feature_scales.astype(np.float32),
        sigmas=best_sigmas.astype(np.float32),
        increment_ids=best_increment_ids,
        reference_features=reference.astype(np.float32),
        output_floors=output_floors.astype(np.float32),
        band_names=names,
        baseline_member_index=None,
        global_logits=best_global_logits.astype(np.float32),
        val_l1=float(best_val_l1),
        kind=model_kind,
        fit_meta={
            "shared_across_bands": True,
            "features": "all member asinh inferences",
            "feature_schema": _RAW_FEATURE_NAMES[0],
            "feature_dimension": int(len(labels) * len(names)),
            "input_members": int(len(labels)),
            "input_bands": int(len(names)),
            "initial_prediction": "near_one_hot_best_PSNR_member",
            "initial_best_member_index": int(best_member_index),
            "initial_best_member_label": labels[best_member_index],
            "initial_member_probabilities": initial_probabilities.tolist(),
            "initialization_member_psnr": initialization_psnr.tolist(),
            "initialization_psnr_source": psnr_source,
            "baseline_member_index": None,
            "baseline_selection_metric": "PSNR_initialization_only",
            "input_space": "per_band_asinh",
            "output": "shared_weight_convex_member_average_in_asinh_space",
            "output_space": "per_band_asinh_then_electrons",
            "output_activation": "member_softmax_then_asinh_average_then_sinh",
            "signed_sky_subtracted_output": True,
            "loss": "minibatch_smooth_asinh_l1_plus_ridge",
            "coefficient_parameterization": "global_plus_rbf_member_logits",
            "stage_parameter_updates": (
                "newest_16_rbf_rows_only"
                if freeze_previous_blocks
                else "all_rbf_rows_plus_global_logits"),
            "previous_rbf_blocks_frozen": bool(freeze_previous_blocks),
            "global_logits_frozen_after_initialization": bool(
                freeze_previous_blocks),
            "rejected_stage_behavior": (
                "zero_new_block_then_continue_with_attempted_centers_reserved"
                if freeze_previous_blocks else "continue_from_joint_refit"),
            "ridge_normalized_coefficient_l2": float(ridge),
            "optimizer": "streaming_minibatch_adam",
            "optimizer_acceptance": (
                "monotonic whole-field holdout asinh-L1 with block rollback"
                if freeze_previous_blocks
                else "lowest whole-field holdout asinh-L1"),
            "validation_prefix_metric": "asinh_L1_primary",
            "training_mode": "all_validation_pixels_minibatch",
            "field_split": "deterministic_disjoint_fields",
            "training_field_indices": train_fields.tolist(),
            "validation_field_indices": val_fields.tolist(),
            "training_fields": int(len(train_fields)),
            "validation_fields": int(len(val_fields)),
            "training_pixels_per_epoch": int(train_pixel_count),
            "validation_pixels_per_epoch": int(val_pixel_count),
            "requested_batch_rows": int(batch_rows),
            "batch_rows": int(effective_rows(max(1, selected_k))),
            "basis_element_budget": int(basis_element_budget),
            "requested_epochs": int(max(1, int(epochs))),
            "selected_epoch": int(max(1, int(epochs)) if best_stage else 0),
            "selected_stage": int(best_stage),
            "requested_kernels": int(target_k),
            "selected_kernels": int(selected_k),
            "learned_parameter_count": int(
                (0 if freeze_previous_blocks else len(labels))
                + selected_k * len(labels)),
            "stored_parameter_count": int(
                selected_k * (len(labels) * len(names) + len(labels))),
            "allocated_kernels": int(len(centers)),
            "accepted_kernel_blocks": int(
                sum(bool(row["selected_by_validation"]) for row in history)
                if freeze_previous_blocks else len(history)),
            "rejected_kernel_blocks": int(
                sum(not bool(row["selected_by_validation"])
                    for row in history) if freeze_previous_blocks else 0),
            "center_candidates": int(last_candidate_count),
            "center_candidate_rule": (
                "rescanned after every stage; field-balanced hard attainable-"
                "gain plus uniform coverage; P(center) proportional to linear "
                "best-member achievable asinh-L1 gain times nearest distance^2"),
            "achievable_gain_floor": (
                "best single member equal-band asinh-L1 with one member shared "
                "across all four bands"),
            "increment_size": int(max(1, int(increment_size))),
            "within_increment_min_separation_normalized": float(
                DEFAULT_WITHIN_STAGE_MIN_SEPARATION),
            "cross_increment_min_separation_normalized": float(
                CROSS_STAGE_MIN_SEPARATION),
            "global_center_min_separation_normalized": float(
                CROSS_STAGE_MIN_SEPARATION),
            "normalization_rows": int(len(normalization_pixels)),
            "kernel_width_rule": (
                "0.75x local nearest-center distance capped in normalized space"),
            "max_kernel_sigma_normalized": float(MAX_MINIBATCH_RBF_SIGMA),
            "asinh_scales_e": band_scales.tolist(),
            "asinh_l1_smooth_delta": float(ASINH_L1_SMOOTH_DELTA),
            "initial_val_l1": float(initial_val_l1),
            "initial_val_vis_asinh_mse": float(initial_val_vis_mse),
            "initial_val_vis_asinh_psnr": _stretched_psnr_from_mse(
                initial_val_vis_mse),
            "selected_val_vis_asinh_mse": float(best_val_vis_mse),
            "selected_val_vis_asinh_psnr": _stretched_psnr_from_mse(
                best_val_vis_mse),
            "center_history": history,
            "center_abort_reason": abort_reason,
        },
    )
