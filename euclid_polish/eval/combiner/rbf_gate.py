"""The convex RBF member gate: one softmax weight per member and pixel, shared by the bands."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from euclid_polish.eval.combiner.asinh_space import BAND_NAMES, _all_inference_features, _band_scale
from euclid_polish.eval.combiner.registry import RAW_INCREMENTAL_MINMEANMAX_RBF_KIND

GATE_LEVEL_RANGE = (-1.0, 13.0)


def _rbf_basis_matrix(features: np.ndarray, centers: np.ndarray,
                      scales: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    values = np.asarray(features, np.float64)
    kernels = np.asarray(centers, np.float64)
    if not len(kernels):
        return np.zeros((len(values), 0), np.float32)
    safe_scales = np.maximum(np.asarray(scales, np.float64), 1e-8)
    normalized = values / safe_scales[None, :]
    normalized_centers = kernels / safe_scales[None, :]
    distance2 = (np.sum(normalized * normalized, axis=1)[:, None]
                 + np.sum(normalized_centers * normalized_centers, axis=1)[None, :]
                 - 2.0 * normalized @ normalized_centers.T)
    np.maximum(distance2, 0.0, out=distance2)
    widths = np.maximum(np.asarray(sigmas, np.float64), 1e-6)
    return np.exp(
        -0.5 * distance2 / (widths[None, :] * widths[None, :])
    ).astype(np.float32)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, np.float64)
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError("softmax expects a nonempty (N,M) matrix")
    shifted = values - np.max(values, axis=1, keepdims=True)
    numerator = np.exp(shifted)
    return numerator / np.sum(numerator, axis=1, keepdims=True)


def _best_psnr_initial_logits(
    member_psnr: np.ndarray,
    *,
    best_weight: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Finite softmax logits for a near-one-hot best-PSNR initialization."""
    scores = np.asarray(member_psnr, np.float64).reshape(-1)
    if not len(scores) or not np.any(np.isfinite(scores)):
        raise ValueError("best-PSNR initialization needs a finite member score")
    best = int(np.nanargmax(scores))
    if len(scores) == 1:
        probabilities = np.ones(1, np.float64)
    else:
        selected = float(np.clip(best_weight, 0.5, 1.0 - 1e-6))
        probabilities = np.full(
            len(scores), (1.0 - selected) / (len(scores) - 1), np.float64)
        probabilities[best] = selected
    logits = np.log(np.maximum(probabilities, 1e-12))
    logits -= np.mean(logits)
    return logits, probabilities, best


@dataclass
class RawIncrementalMinMeanMaxRBFCombiner:
    """Shared-band convex member gate in all-inference asinh space.

    A learned global logit plus localized RBF residual logits produce one
    shared softmax member-weight vector. All bands are mixed in asinh space, so
    every transformed output stays inside the member convex hull before the
    final per-band sinh transform.
    The historical class name is retained for artifact/API compatibility.
    """

    member_labels: list[str]
    n_kernels: int
    coefficients: np.ndarray       # (K, M), member-logit coefficients
    centers: np.ndarray            # (K, M*C), asinh member coordinates
    scales: np.ndarray             # (M*C,), distance normalization only
    sigmas: np.ndarray             # (K,), fixed per-increment widths
    increment_ids: np.ndarray      # (K,), allocation batch for diagnostics
    reference_features: np.ndarray # (M*C,), validation median
    output_floors: np.ndarray      # retained artifact field; unused by gate
    baseline_member_index: int | None = None
    global_logits: np.ndarray | None = None  # (M,), learned global prior
    band_names: tuple[str, ...] = BAND_NAMES
    level_range: tuple[float, float] = GATE_LEVEL_RANGE
    records_fp: str | None = None
    starfull: bool = True
    val_l1: float | None = None
    kind: str = RAW_INCREMENTAL_MINMEANMAX_RBF_KIND
    fit_meta: dict = field(default_factory=dict)
    member_weight_peaks: dict[str, list[float]] = field(default_factory=dict)
    member_weight_integrals: dict[str, list[float]] = field(default_factory=dict)
    sigma_scale: float = 1.0
    min_usage: float = 0.0
    max_prune_regret: float = 0.0
    min_peak_weight: float = 0.0
    member_importance: dict[str, list[float]] = field(default_factory=dict)
    member_ablation: dict = field(default_factory=dict)

    @property
    def bands(self) -> dict:
        return {}

    @property
    def weight_labels(self) -> list[str]:
        return list(self.member_labels)

    def features_from_electrons(self, pixels: np.ndarray) -> np.ndarray:
        raw = np.asarray(pixels, np.float64)
        if raw.ndim != 3 or raw.shape[1] != len(self.member_labels):
            raise ValueError(
                f"expected (N,{len(self.member_labels)},C) member pixels, got {raw.shape}")
        if raw.shape[2] != len(self.band_names):
            raise ValueError(f"expected {len(self.band_names)} bands, got {raw.shape[2]}")
        return _all_inference_features(raw)

    def _basis_from_features(self, features: np.ndarray) -> np.ndarray:
        return _rbf_basis_matrix(
            features, self.centers, self.scales, self.sigmas)

    def weights_from_electrons(self, pixels: np.ndarray, *,
                               chunk_rows: int = 4096) -> np.ndarray:
        """Return one shared convex member-weight vector per pixel."""
        features = self.features_from_electrons(pixels)
        coefficients = np.asarray(self.coefficients, np.float64)
        if coefficients.shape != (self.n_kernels, len(self.member_labels)):
            raise ValueError(
                "convex RBF coefficients must have shape (kernels, members)")
        global_logits = (
            np.zeros(len(self.member_labels), np.float64)
            if self.global_logits is None
            else np.asarray(self.global_logits, np.float64))
        if global_logits.shape != (len(self.member_labels),):
            raise ValueError("convex RBF global logits must match members")
        out = np.empty((len(features), len(self.member_labels)), np.float64)
        chunk = max(1, int(chunk_rows))
        for start in range(0, len(features), chunk):
            stop = min(len(features), start + chunk)
            logits = (global_logits[None, :]
                      + self._basis_from_features(features[start:stop])
                      @ coefficients)
            out[start:stop] = _softmax_rows(logits)
        return out

    def predict_pixels(self, pixels: np.ndarray) -> np.ndarray:
        raw = np.asarray(pixels, np.float64)
        scales = np.asarray(
            [_band_scale(name) for name in self.band_names], np.float64)
        members_asinh = np.arcsinh(raw / scales[None, None, :])
        weights = self.weights_from_electrons(raw)
        prediction_asinh = np.einsum(
            "nm,nmc->nc", weights, members_asinh, optimize=True)
        return np.sinh(prediction_asinh) * scales[None, :]

    def apply_field(self, preds: np.ndarray,
                    band_names: tuple[str, ...] | None = None, *,
                    lr: np.ndarray | None = None) -> np.ndarray:
        """``lr`` is accepted for interface parity with the spatial gate and
        ignored: this gate sees only the member values at each pixel."""
        del lr
        raw = np.asarray(preds, np.float32)
        if raw.ndim != 4:
            raise ValueError(f"expected (M,H,W,C) member stack, got {raw.shape}")
        m, h, w, c = raw.shape
        names = tuple(band_names) if band_names is not None else self.band_names
        if (m != len(self.member_labels) or c != len(self.band_names)
                or tuple(names) != tuple(self.band_names)):
            raise ValueError(
                f"raw incremental RBF expects {len(self.member_labels)} members "
                f"and bands {self.band_names}, got {m} members and {names}")
        pixels = raw.reshape(m, h * w, c).transpose(1, 0, 2)
        return self.predict_pixels(pixels).reshape(h, w, c).astype(np.float32)

    def needed_member_indices(self) -> list[int]:
        return list(range(len(self.member_labels)))

    def member_pruned(self, index: int) -> bool:
        return False

    def without_member(self, index: int):
        raise ValueError("a raw incremental RBF must be refitted after membership changes")

    def surviving_members(self) -> dict[str, list[bool]]:
        return {"source": [True] * len(self.member_labels)}

    def upsample(self, ens, lr_array: np.ndarray) -> np.ndarray:
        return self.apply_field(ens.member_arrays(lr_array))

    def pca_weight_surface(self, pixels: np.ndarray, *, n_pc1: int = 31,
                           n_pc2: int = 31,
                           integration_neighbors: int = 256) -> dict:
        """Empirically integrate full-space member weights onto PC1 x PC2."""
        raw_pixels = np.asarray(pixels)
        features = self.features_from_electrons(raw_pixels)
        finite = np.all(np.isfinite(features), axis=1)
        features = features[finite]
        raw_pixels = raw_pixels[finite]
        if len(features) < 2 or features.shape[1] < 2:
            return {"n_pixels": int(len(features)), "available": False}
        scales = np.maximum(np.asarray(self.scales, np.float64), 1e-8)
        feature_mean = np.mean(features, axis=0)
        normalized = (features - feature_mean[None, :]) / scales[None, :]
        covariance = normalized.T @ normalized / max(1, len(normalized) - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order[:2]], 0.0)
        components = eigenvectors[:, order[:2]].T
        for component in components:
            pivot = int(np.argmax(np.abs(component)))
            if component[pivot] < 0:
                component *= -1.0
        scores = normalized @ components.T
        center_geometry = ((np.asarray(self.centers, np.float64)
                            - feature_mean[None, :]) / scales[None, :])
        center_scores = (center_geometry @ components.T if len(center_geometry)
                         else np.empty((0, 2), np.float64))
        bounds: list[tuple[float, float]] = []
        for ci in range(2):
            lo, hi = np.quantile(scores[:, ci], (0.005, 0.995))
            if len(center_scores):
                lo = min(float(lo), float(np.min(center_scores[:, ci])))
                hi = max(float(hi), float(np.max(center_scores[:, ci])))
            span = max(float(hi - lo), 1e-3)
            bounds.append((float(min(lo, 0.0) - 0.05 * span),
                           float(max(hi, 0.0) + 0.05 * span)))
        pc1 = np.linspace(*bounds[0], max(3, int(n_pc1)))
        pc2 = np.linspace(*bounds[1], max(3, int(n_pc2)))
        xx, yy = np.meshgrid(pc1, pc2, indexing="xy")
        projected_grid = np.stack((xx.reshape(-1), yy.reshape(-1)), axis=1)

        # Evaluate the actual gate in full feature space first.  The omitted
        # PCs are then marginalized over the empirical validation
        # distribution rather than being fixed to zero/mean.  An adaptive
        # k-nearest-neighbour Gaussian gives a smooth conditional expectation
        # E[w | PC1, PC2] without constructing a G x N distance matrix.
        observed_weights = self.weights_from_electrons(raw_pixels)
        from scipy.spatial import cKDTree
        neighbor_count = min(
            len(scores), max(1, int(integration_neighbors)))
        raw_distances, raw_neighbors = cKDTree(scores).query(
            projected_grid, k=neighbor_count, workers=1)
        distances = np.asarray(raw_distances, np.float64).reshape(
            len(projected_grid), neighbor_count)
        neighbors = np.asarray(raw_neighbors, np.intp).reshape(
            len(projected_grid), neighbor_count)
        bandwidth = np.maximum(distances[:, -1], 1e-8)
        kernel = np.exp(
            -0.5 * (distances / bandwidth[:, None]) ** 2)
        kernel_sum = np.maximum(np.sum(kernel, axis=1, keepdims=True), 1e-12)
        weights = np.einsum(
            "gk,gkm->gm", kernel, observed_weights[neighbors], optimize=True
        ) / kernel_sum
        projected_density = 1.0 / np.maximum(bandwidth * bandwidth, 1e-12)
        projected_density /= max(float(np.max(projected_density)), 1e-12)
        feature_names = [
            f"{label}:{band} asinh" for label in self.member_labels
            for band in self.band_names
        ]
        total_variance = max(float(np.trace(covariance)), 1e-12)
        return {
            "available": True,
            "n_pixels": int(len(features)),
            "feature_space": "scale-normalized all-member asinh inferences",
            "conditioning_note": (
                "The surface is the empirical conditional mean member weight "
                "at PC1 and PC2; omitted PCs are integrated over nearby "
                "full-dimensional validation pixels."),
            "projection_method": "adaptive_knn_conditional_weight_mean",
            "integration_neighbors": int(neighbor_count),
            "pc1": pc1, "pc2": pc2,
            "center_pc1": center_scores[:, 0],
            "center_pc2": center_scores[:, 1],
            "weights": weights.reshape(len(pc2), len(pc1), -1),
            "projected_density": projected_density.reshape(len(pc2), len(pc1)),
            "integrated_weights": np.mean(observed_weights, axis=0),
            "peak_weights": np.max(observed_weights, axis=0),
            "explained_variance_ratio": eigenvalues / total_variance,
            "feature_names": feature_names,
            "loadings": components.copy(),
            "z_label": "integrated shared member weight [0-1]",
            "surface_labels": list(self.member_labels),
        }


def combiner_region_ids(comb: RawIncrementalMinMeanMaxRBFCombiner,
                        pixels: np.ndarray, band: str | None = None) -> np.ndarray:
    """Return the nearest active-kernel id for aligned four-band pixels."""
    del band
    features = comb.features_from_electrons(np.asarray(pixels, np.float64))
    if not comb.n_kernels:
        return np.full(len(features), -1, np.int32)
    scales = np.maximum(np.asarray(comb.scales, np.float64), 1e-8)
    distance = ((features[:, None, :] - np.asarray(comb.centers)[None, :, :])
                / scales[None, None, :])
    return np.argmin(np.sum(distance * distance, axis=2), axis=1).astype(np.int32)
