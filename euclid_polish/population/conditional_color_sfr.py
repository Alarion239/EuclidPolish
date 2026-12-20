"""Empirical conditional colour+SFR sampler: forest leaf resampling.

The model is a conditional-distribution random forest in the quantile-forest
construction (Meinshausen 2006; Ćevid et al. 2022): trees partition the
(VIS 2FWHM magnitude, log10 R_e, R_e-resolved) feature space into regions of
homogeneous NISP/VIS colours and SFR, every leaf stores the *real* Euclid Q1
catalogue rows routed to it, and a draw resamples one catalogue row from the
weighted union of the query point's leaves across all trees. The joint of
(colours, SFR) inside a neighbourhood is therefore exactly empirical.

Measurement noise is removed by analytic one-component extreme deconvolution
(Bovy, Hogg & Roweis 2011) *within the drawn neighbourhood*: MER NISP fluxes
are forced photometry at the VIS position, so each row's flux ratio is
``true + N(0, var_row)`` with the per-row variance propagated from the
catalogue flux errors. Per draw, the neighbourhood's intrinsic variance is
its observed spread minus its reported noise variance (floored at zero) and
the drawn row's true ratio is sampled from its Gaussian posterior around the
neighbourhood location. Marginalized over rows this reproduces the intrinsic
distribution under the local-Gaussian model: bright rows come back
essentially raw (k → 1), while noise-dominated faint neighbourhoods collapse
toward the local colour relation — all the data can identify there. Negative
observed fluxes are informative and kept; the final ratio is floored at a
small positive value only against extreme posterior tails.

A few percent of MER rows report absurd flux errors (tens of µJy against a
~0.2 µJy typical σ), so every neighbourhood statistic is ROBUST: the location
is the weighted median, the observed spread the weighted 16–84 half-width,
and the noise level the weighted mean of the reported variances over rows
below 25× their weighted median. A junk-σ
row still enters a neighbourhood, but its own posterior gain k ≈ 0 collapses
it to the local relation, and it cannot poison the neighbourhood estimates.

Fitting lives in :mod:`euclid_polish.population.conditional_color_sfr_fit`
(the only place scikit-learn is imported); this module is pure NumPy so the
generation path never needs sklearn. Trees are stored as plain arrays — no
pickle — with SHA-256 digests pinning every array.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from euclid_polish.population._codec import decode_array

#: Version of a fitted model. In version 2 the rows carry the VIS S/N and the
#: deconvolution is joint over the three ratios (full 3×3 intrinsic and noise
#: covariances). Version 1 deconvolves every band on its own. It stays
#: readable because population calibrations with such a model are archived:
#: scenes of the records made with them can only be repeated with it.
COLOR_SFR_MODEL_VERSION = 2
COLOR_SFR_SUPPORTED_VERSIONS = (1, 2)
COLOR_SFR_MODEL_KIND = "conditional_color_sfr_forest"
#: Ensemble size; every tree contributes its leaf population to a draw.
COLOR_SFR_FOREST_TREES = 50
#: Minimum effective galaxy weight per leaf (sets the smoothing scale).
#: Chosen by 5-fold CV of the neighbourhood's CRPS on held-out Q1 rows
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
#: asinh softening (ratio units) for the split-criterion colour transform.
COLOR_SFR_ASINH_SOFTENING = 0.1
#: Posterior colour draws are floored at this NISP/VIS flux ratio.
COLOR_SFR_RATIO_FLOOR = 1e-4
#: Colour-training rows need this VIS 2FWHM S/N: below it the VIS flux sits
#: in the ratio DENOMINATOR at its own noise level, so the measured ratios
#: blow up non-Gaussianly and carry no colour information. Fainter generated
#: magnitudes terminal-pool at the deepest rows above this floor.
COLOR_SFR_VIS_SNR_FLOOR = 5.0
#: log10 sSFR below which a galaxy counts as quenched (project convention).
COLOR_SFR_ACTIVITY_THRESHOLD_LOGSSFR = -11.0
#: log10 sSFR at or above which the PHZ physical fit is pathological.
COLOR_SFR_PATHOLOGICAL_LOGSSFR = -8.2

COLOR_SFR_FEATURE_NAMES = ("vis_2fwhm_mag", "log10_re_arcsec", "re_resolved")
#: NISP bands whose 2FWHM aperture flux ratio to VIS is modelled.
COLOR_SFR_RATIO_BANDS = ("Y_E", "J_E", "H_E")
SFR_CLASS_QUENCHED = 0
SFR_CLASS_STAR_FORMING = 1
SFR_CLASS_UNKNOWN = 255
_SFR_CLASS_NAMES = {
    SFR_CLASS_QUENCHED: "quenched",
    SFR_CLASS_STAR_FORMING: "star_forming",
    SFR_CLASS_UNKNOWN: "unknown",
}
_SFR_CLASS_CODES = {
    "quenched": SFR_CLASS_QUENCHED,
    "star_forming": SFR_CLASS_STAR_FORMING,
}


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


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: np.ndarray | tuple[float, ...] | float,
) -> np.ndarray:
    """Weighted quantiles at the cumulative-weight midpoints of each value."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    ordered_values = v[order]
    ordered_weights = w[order]
    cumulative = np.cumsum(ordered_weights)
    grid = (cumulative - 0.5 * ordered_weights) / cumulative[-1]
    return np.interp(
        np.asarray(quantiles, dtype=np.float64), grid, ordered_values,
    )


def ratios_to_colors(ratios: np.ndarray) -> tuple[float, float, float]:
    """AB colours (VIS−Y, Y−J, J−H) from positive NISP/VIS flux ratios."""
    r = np.asarray(ratios, dtype=np.float64)
    if r.shape != (3,) or not np.all(np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("colour conversion requires three positive ratios")
    vis_minus_y = 2.5 * math.log10(r[0])
    y_minus_j = 2.5 * math.log10(r[1] / r[0])
    j_minus_h = 2.5 * math.log10(r[2] / r[1])
    return vis_minus_y, y_minus_j, j_minus_h


@dataclass(frozen=True)
class ColorSFRDraw:
    """One resampled catalogue neighbour with deconvolved colours."""

    ratio_y: float
    ratio_j: float
    ratio_h: float
    vis_minus_y: float
    y_minus_j: float
    j_minus_h: float
    log_sfr: float
    sfr_valid: bool
    sfr_borrowed: bool
    sfr_rank: float
    sfr_class: str
    neighborhood_rows: int
    pooling: str

    @property
    def ratios(self) -> tuple[float, float, float]:
        return (self.ratio_y, self.ratio_j, self.ratio_h)


@dataclass(frozen=True)
class _RowTable:
    """The catalogue rows that the leaves point to, one array element each."""

    ratio: np.ndarray
    ratio_var: np.ndarray
    log_sfr: np.ndarray
    weight: np.ndarray
    sfr_rank: np.ndarray
    sfr_valid: np.ndarray
    sfr_class: np.ndarray
    vis_snr: np.ndarray | None

    @classmethod
    def decode(cls, rows: dict[str, Any], row_count: int, version: int) -> _RowTable:
        def column(name: str, title: str, dtype: str = "<f4", *shape: int) -> np.ndarray:
            return decode_array(
                rows[f"{name}_zlib_base64"], (row_count, *shape), dtype,
                sha256=rows.get(f"{name}_sha256"), name=title,
            )

        try:
            table = cls(
                ratio=column("ratio", "colour ratios", "<f4", 3).astype(np.float64),
                ratio_var=column(
                    "ratio_var", "colour ratio variances", "<f4", 3).astype(np.float64),
                log_sfr=column("log_sfr", "log SFR").astype(np.float64),
                weight=column("weight", "row weights").astype(np.float64),
                sfr_rank=column("sfr_rank", "SFR ranks").astype(np.float64),
                sfr_valid=column("sfr_valid", "SFR validity", "|u1").astype(bool),
                sfr_class=column("sfr_class", "SFR classes", "|u1"),
                vis_snr=column("vis_snr", "VIS S/N").astype(np.float64) if version >= 2 else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("colour+SFR row table is malformed") from exc
        if not (row_count >= 2 and table._is_valid()):
            raise ValueError("colour+SFR row table is invalid")
        return table

    def _is_valid(self) -> bool:
        valid = self.sfr_valid
        rank = self.sfr_rank[valid]
        return bool(
            np.all(np.isfinite(self.ratio))
            and np.all(np.isfinite(self.ratio_var) & (self.ratio_var >= 0.0))
            and np.all(np.isfinite(self.weight) & (self.weight > 0.0))
            and np.all(np.isfinite(self.log_sfr[valid]))
            and np.all(np.isfinite(rank) & (rank > 0.0) & (rank < 1.0))
            and np.all(np.isin(self.sfr_class[valid], (SFR_CLASS_QUENCHED, SFR_CLASS_STAR_FORMING)))
            and np.all(self.sfr_class[~valid] == SFR_CLASS_UNKNOWN)
            and np.any(valid)
            and (
                self.vis_snr is None
                or np.all(np.isfinite(self.vis_snr) & (self.vis_snr > 0.0))
            )
        )


@dataclass(frozen=True)
class _Tree:
    """One tree: its nodes, and the rows of each node as a slice of ``row_order``."""

    feature: np.ndarray
    threshold: np.ndarray
    children_left: np.ndarray
    children_right: np.ndarray
    row_order: np.ndarray
    node_row_start: np.ndarray
    leaf_weight: np.ndarray

    @classmethod
    def decode(cls, tree: dict[str, Any], index: int, weight: np.ndarray) -> _Tree:
        try:
            node_count = int(tree["node_count"])
            lengths = {
                "feature": node_count, "threshold": node_count,
                "children_left": node_count, "children_right": node_count,
                "row_order": weight.size, "node_row_start": node_count + 1,
            }
            arrays = {
                name: decode_array(
                    tree[f"{name}_zlib_base64"], (length,), "<f8" if name == "threshold" else "<i4",
                    name=f"tree {index} {name}",
                )
                for name, length in lengths.items()
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"colour+SFR forest tree {index} is malformed"
            ) from exc
        if not _is_valid_tree(arrays, node_count, weight.size):
            raise ValueError(f"colour+SFR forest tree {index} is invalid")
        starts = arrays["node_row_start"]
        cumulative = np.concatenate(([0.0], np.cumsum(weight[arrays["row_order"]])))
        return cls(**arrays, leaf_weight=cumulative[starts[1:]] - cumulative[starts[:-1]])

    def leaf(self, x: np.ndarray) -> int:
        """The leaf that holds the feature vector ``x``."""
        node = 0
        while self.children_left[node] != -1:
            node = (
                int(self.children_left[node])
                if x[self.feature[node]] <= self.threshold[node]
                else int(self.children_right[node])
            )
        return node


def _is_valid_tree(tree: dict[str, np.ndarray], node_count: int, row_count: int) -> bool:
    if node_count < 1:
        return False
    leaves = tree["children_left"] == -1
    inner = ~leaves

    def within(name: str, low: int, high: int) -> bool:
        return bool(np.all((tree[name][inner] >= low) & (tree[name][inner] < high)))

    starts = tree["node_row_start"]
    return bool(
        np.array_equal(leaves, tree["children_right"] == -1)
        and within("children_left", 1, node_count)
        and within("children_right", 1, node_count)
        and within("feature", 0, len(COLOR_SFR_FEATURE_NAMES))
        and np.all(np.isfinite(tree["threshold"][inner]))
        and np.array_equal(np.sort(tree["row_order"]), np.arange(row_count))
        and starts[0] == 0
        and starts[-1] == row_count
        and np.all(np.diff(starts) >= 0)
    )


@dataclass(frozen=True)
class _RadiusImputation:
    """Log radius of a source without a resolved radius, from its magnitude."""

    pivot_mag: float
    intercept_log10_arcsec: float
    slope_log10_arcsec_per_mag: float

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> _RadiusImputation:
        try:
            values = [float(payload[field.name]) for field in fields(cls)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "colour+SFR radius imputation is malformed"
            ) from exc
        if not np.isfinite(values).all():
            raise ValueError("colour+SFR radius imputation is invalid")
        return cls(*values)

    def log_radius(self, magnitude: float) -> float:
        return (
            self.intercept_log10_arcsec
            + self.slope_log10_arcsec_per_mag * (magnitude - self.pivot_mag)
        )


def robust_band_moments(
    ratio: np.ndarray, variance: np.ndarray, weights: np.ndarray,
) -> tuple[float, float, float]:
    """Location, observed variance and mean reported noise variance of one flux ratio.

    The location is the weighted median and the observed spread the weighted
    16–84 half-width. The noise is the weighted mean reported variance over
    rows below 25× the median variance (legitimate error heterogeneity belongs
    in the noise term, but the few-percent junk-σ tail — hundreds of times the
    typical error — must not zero the intrinsic variance or drag the location).
    """
    low, middle, high = weighted_quantile(ratio, weights, (0.16, 0.5, 0.84))
    median_variance = float(weighted_quantile(variance, weights, 0.5))
    sane = variance <= 25.0 * max(median_variance, 1e-300)
    noise_variance = float(np.average(variance[sane], weights=weights[sane]))
    return float(middle), float((0.5 * (high - low)) ** 2), noise_variance


class ConditionalColorSFRSampler:
    """Load-time-validated forest sampler over real catalogue rows."""

    def __init__(self, payload: dict[str, Any]):
        self.version = int(payload.get("version") or 0)
        if self.version not in COLOR_SFR_SUPPORTED_VERSIONS:
            raise ValueError("colour+SFR model has an unsupported version")
        if payload.get("kind") != COLOR_SFR_MODEL_KIND:
            raise ValueError("colour+SFR model has the wrong kind")
        self.calibration_fingerprint = str(
            payload.get("calibration_fingerprint") or ""
        )
        if len(self.calibration_fingerprint) != 64:
            raise ValueError("colour+SFR model fingerprint is invalid")
        self.catalog_version = int(payload.get("catalog_version") or 0)
        self.selection = str(payload.get("selection") or "")
        if not self.selection.strip():
            raise ValueError("colour+SFR model has no selection description")
        self.ratio_floor = float(
            payload.get("ratio_floor", COLOR_SFR_RATIO_FLOOR)
        )
        if not np.isfinite(self.ratio_floor) or self.ratio_floor <= 0.0:
            raise ValueError("colour+SFR ratio floor must be positive")

        self.row_count = int(payload.get("row_count") or 0)
        self._rows = _RowTable.decode(payload.get("rows") or {}, self.row_count, self.version)
        self._imputation = _RadiusImputation.from_payload(payload.get("re_imputation") or {})
        trees = payload.get("trees")
        if not isinstance(trees, (list, tuple)) or not trees:
            raise ValueError("colour+SFR model has no trees")
        self._trees = [
            _Tree.decode(tree, index, self._rows.weight) for index, tree in enumerate(trees)
        ]
        self.tree_count = len(self._trees)

        valid = self._rows.sfr_valid
        self._sfr_pool = self._pool(valid)
        self._class_pools = {
            code: self._pool(members)
            for code in (SFR_CLASS_QUENCHED, SFR_CLASS_STAR_FORMING)
            if np.any(members := valid & (self._rows.sfr_class == code))
        }
        self._payload = payload

    def to_payload(self) -> dict[str, Any]:
        return self._payload

    def _pool(self, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rows of a population and the probability of each."""
        rows = np.flatnonzero(members)
        weight = self._rows.weight[rows]
        return rows, weight / np.sum(weight)

    def _gather(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Union of the query's leaf populations, QRF-weighted per tree."""
        rows: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        for tree in self._trees:
            node = tree.leaf(x)
            start = int(tree.node_row_start[node])
            stop = int(tree.node_row_start[node + 1])
            leaf_weight = float(tree.leaf_weight[node])
            if stop <= start or leaf_weight <= 0.0:
                continue
            members = tree.row_order[start:stop]
            rows.append(members)
            weights.append(self._rows.weight[members] / leaf_weight)
        if not rows:
            raise ValueError("colour+SFR forest produced an empty neighbourhood")
        return np.concatenate(rows), np.concatenate(weights)

    def _neighborhood_moments(
        self,
        rows: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Robust per-band (location, intrinsic variance) of a neighbourhood."""
        location = np.empty(3, dtype=np.float64)
        intrinsic = np.empty(3, dtype=np.float64)
        for band in range(3):
            location[band], observed, noise = robust_band_moments(
                self._rows.ratio[rows, band], self._rows.ratio_var[rows, band], weights,
            )
            intrinsic[band] = max(observed - noise, 0.0)
        return location, intrinsic

    def _row_noise_covariance(self, row: int, vis_snr: float) -> np.ndarray:
        """3×3 noise covariance of one row's ratios.

        The diagonal is the catalogue variance (NISP and VIS terms); the
        off-diagonal is the shared VIS-flux error, r_a·r_b / SNR_VIS².
        """
        ratio = self._rows.ratio[row]
        covariance = np.outer(ratio, ratio) / vis_snr ** 2
        covariance[np.diag_indices(3)] = self._rows.ratio_var[row]
        return covariance

    def _joint_neighborhood_moments(
        self,
        rows: np.ndarray,
        weights: np.ndarray,
        vis_snr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Robust (location, 3×3 intrinsic covariance) of a neighbourhood.

        Per band, the location and observed spread are the weighted median
        and 16–84 half-width (as in the per-band version). The correlations
        come from the rows whose reported errors are sane in all three bands
        (≤ 25× each band's median), with each band clipped to its weighted
        2–98% range. Observed covariance minus the mean noise covariance
        (shared-VIS terms included) of the same sane rows is the intrinsic
        covariance, projected onto the positive-semidefinite cone.
        """
        values = self._rows.ratio[rows]
        variances = self._rows.ratio_var[rows]
        location = np.empty(3)
        spread = np.empty(3)
        for band in range(3):
            low, mid, high = weighted_quantile(values[:, band], weights, (0.16, 0.5, 0.84))
            location[band] = mid
            spread[band] = 0.5 * (high - low)
        median_variance = np.array([
            float(weighted_quantile(variances[:, band], weights, 0.5)) for band in range(3)
        ])
        sane = np.all(variances <= 25.0 * np.maximum(median_variance, 1e-300), axis=1)
        if int(np.sum(sane)) < 3:
            sane = np.ones(rows.size, dtype=bool)
        w = weights[sane]
        clipped = values[sane].copy()
        for band in range(3):
            lo, hi = weighted_quantile(clipped[:, band], w, (0.02, 0.98))
            clipped[:, band] = np.clip(clipped[:, band], lo, hi)
        centred = clipped - np.average(clipped, axis=0, weights=w)
        moment = (centred * w[:, None]).T @ centred / np.sum(w)
        scale = np.sqrt(np.maximum(np.diag(moment), 1e-300))
        correlation = np.clip(moment / np.outer(scale, scale), -1.0, 1.0)
        observed = correlation * np.outer(spread, spread)
        snr = vis_snr[sane]
        ratio = values[sane]
        noise = np.einsum("n,na,nb->ab", w / snr**2, ratio, ratio) / np.sum(w)
        noise[np.diag_indices(3)] = np.average(variances[sane], axis=0, weights=w)
        intrinsic = observed - noise
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (intrinsic + intrinsic.T))
        # Floor at 1e-6 of the largest eigenvalue rather than 0: an exactly
        # singular intrinsic covariance would pull even noise-free rows to the
        # neighbourhood median along its null directions.
        floor = 1e-6 * max(float(eigenvalues[-1]), 0.0)
        intrinsic = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
        return location, 0.5 * (intrinsic + intrinsic.T)

    def _deconvolved_ratios(
        self,
        rows: np.ndarray,
        weights: np.ndarray,
        row: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Posterior draw of the chosen row's true ratios (analytic XD).

        Version 2: one 3×3 Gaussian posterior, so correlated intrinsic
        colours and correlated (shared-VIS) noise are handled jointly.
        Version 1: three independent per-band posteriors.
        """
        if self._rows.vis_snr is not None:
            location, intrinsic = self._joint_neighborhood_moments(
                rows, weights, self._rows.vis_snr[rows])
            noise = self._row_noise_covariance(row, self._rows.vis_snr[row])
            total = intrinsic + noise
            jitter = 1e-12 * max(float(np.trace(total)), 1e-300)
            gain = np.linalg.solve(total + jitter * np.eye(3), intrinsic).T
            mean = location + gain @ (self._rows.ratio[row] - location)
            posterior = intrinsic - gain @ intrinsic
            values, vectors = np.linalg.eigh(0.5 * (posterior + posterior.T))
            root = vectors * np.sqrt(np.maximum(values, 0.0))
            draws = mean + root @ rng.standard_normal(3)
            return np.maximum(draws, self.ratio_floor)
        location, intrinsic = self._neighborhood_moments(rows, weights)
        row_variance = self._rows.ratio_var[row]
        gain = np.divide(
            intrinsic,
            intrinsic + row_variance,
            out=np.zeros(3, dtype=np.float64),
            where=intrinsic + row_variance > 0.0,
        )
        mean = location + gain * (self._rows.ratio[row] - location)
        spread = np.sqrt(np.maximum((1.0 - gain) * intrinsic, 0.0))
        draws = mean + spread * rng.standard_normal(3)
        return np.maximum(draws, self.ratio_floor)

    def _draw(
        self,
        rows: np.ndarray,
        weights: np.ndarray,
        rng: np.random.Generator,
        *,
        pooling: str,
    ) -> ColorSFRDraw:
        probability = weights / np.sum(weights)
        pick = int(rng.choice(rows.size, p=probability))
        row = int(rows[pick])
        ratios = self._deconvolved_ratios(rows, weights, row, rng)
        borrowed = False
        if self._rows.sfr_valid[row]:
            sfr_row = row
        else:
            borrowed = True
            valid = self._rows.sfr_valid[rows]
            if np.any(valid):
                valid_probability = weights[valid] / np.sum(weights[valid])
                sfr_row = int(rows[valid][int(
                    rng.choice(int(np.sum(valid)), p=valid_probability)
                )])
            else:
                pooling = f"{pooling}+global_sfr_pool"
                pool_rows, pool_probability = self._sfr_pool
                sfr_row = int(pool_rows[int(rng.choice(pool_rows.size, p=pool_probability))])
        vis_minus_y, y_minus_j, j_minus_h = ratios_to_colors(ratios)
        return ColorSFRDraw(
            ratio_y=float(ratios[0]),
            ratio_j=float(ratios[1]),
            ratio_h=float(ratios[2]),
            vis_minus_y=vis_minus_y,
            y_minus_j=y_minus_j,
            j_minus_h=j_minus_h,
            log_sfr=float(self._rows.log_sfr[sfr_row]),
            sfr_valid=bool(self._rows.sfr_valid[row]),
            sfr_borrowed=borrowed,
            sfr_rank=float(self._rows.sfr_rank[sfr_row]),
            sfr_class=_SFR_CLASS_NAMES[int(self._rows.sfr_class[sfr_row])],
            neighborhood_rows=int(rows.size),
            pooling=pooling,
        )

    def sample(
        self,
        magnitude: float,
        re_arcsec: float,
        rng: np.random.Generator,
    ) -> ColorSFRDraw:
        """Draw (colours, SFR) at a sampled VIS 2FWHM magnitude and radius."""
        mag = float(magnitude)
        radius = float(re_arcsec)
        if not (math.isfinite(mag) and math.isfinite(radius) and radius > 0.0):
            raise ValueError(
                "colour+SFR sampling requires a finite magnitude and radius"
            )
        x = np.asarray([mag, math.log10(radius), 1.0], dtype=np.float64)
        rows, weights = self._gather(x)
        return self._draw(rows, weights, rng, pooling="forest")

    def sample_class_conditioned(
        self,
        magnitude: float,
        sfr_class: str,
        rng: np.random.Generator,
    ) -> ColorSFRDraw:
        """Draw (colours, SFR) restricted to one activity class (lens path)."""
        mag = float(magnitude)
        if not math.isfinite(mag):
            raise ValueError("colour+SFR class sampling requires a magnitude")
        code = _SFR_CLASS_CODES.get(str(sfr_class))
        if code is None:
            raise ValueError(f"unknown SFR class {sfr_class!r}")
        x = np.asarray(
            [mag, self._imputation.log_radius(mag), 0.0], dtype=np.float64,
        )
        rows, weights = self._gather(x)
        selected = self._rows.sfr_valid[rows] & (self._rows.sfr_class[rows] == code)
        if np.any(selected):
            return self._draw(
                rows[selected], weights[selected], rng,
                pooling="forest_class",
            )
        pool = self._class_pools.get(code)
        if pool is None:
            raise ValueError(
                f"colour+SFR model has no {sfr_class!r} population"
            )
        return self._draw(
            pool[0], pool[1], rng, pooling="global_class_pool",
        )

    def mean_colors(self, magnitude: np.ndarray) -> np.ndarray:
        """Deterministic median-colour trend for diagnostics."""
        values = np.atleast_1d(np.asarray(magnitude, dtype=np.float64))
        result = np.empty((values.size, 3), dtype=np.float64)
        for index, mag in enumerate(values):
            x = np.asarray(
                [mag, self._imputation.log_radius(float(mag)), 1.0],
                dtype=np.float64,
            )
            rows, weights = self._gather(x)
            location, _ = self._neighborhood_moments(rows, weights)
            result[index] = ratios_to_colors(
                np.maximum(location, self.ratio_floor)
            )
        return result
