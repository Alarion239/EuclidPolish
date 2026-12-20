"""Member and target pixels in per-band asinh space: the features and the errors of the RBF member gates."""

from __future__ import annotations

import numpy as np

from euclid_polish.config import Config

_BAND_SCALE = {name: float(Config.get_band(name).asinh_stretch_scale_e)
               for name in Config.HR_TARGET_BAND_NAMES}
ASINH_L1_SMOOTH_DELTA = 1e-4
BAND_NAMES = tuple(Config.HR_TARGET_BAND_NAMES)


def _band_scale(name: str) -> float:
    return _BAND_SCALE[name]


def _stretched_psnr_from_mse(mse: float) -> float:
    value = float(mse)
    if value <= 0.0:
        return float("inf")
    peak = float(Config.PSNR_PEAK_STRETCHED)
    return float(10.0 * np.log10(peak * peak / value))


def _all_inference_features(member_pixels: np.ndarray) -> np.ndarray:
    values = np.asarray(member_pixels, np.float64)
    if values.ndim != 3:
        raise ValueError(f"expected (N,M,C) member pixels, got {values.shape}")
    if values.shape[2] != len(BAND_NAMES):
        raise ValueError(
            f"expected {len(BAND_NAMES)} bands, got {values.shape[2]}")
    scales = np.asarray([_band_scale(name) for name in BAND_NAMES], np.float64)
    return np.arcsinh(
        values / scales[None, None, :]
    ).reshape(len(values), -1)


def _member_interval_error_floor(member_values: np.ndarray,
                                 target_values: np.ndarray) -> np.ndarray:
    """Smallest per-band error attainable inside the member interval.

    Both inputs are expected in the space where error is measured.  During
    fitting that is asinh space, so the returned floor uses exactly the same
    units as the optimization objective.
    """
    members = np.asarray(member_values, np.float64)
    targets = np.asarray(target_values, np.float64)
    if members.ndim != 3 or targets.shape != (len(members), members.shape[2]):
        raise ValueError(
            "member-interval error expects (N,M,C) members and (N,C) targets")
    lower = np.min(members, axis=1)
    upper = np.max(members, axis=1)
    return np.maximum(
        np.maximum(lower - targets, targets - upper), 0.0)


def _recoverable_error(current_values: np.ndarray,
                       target_values: np.ndarray,
                       error_floor: np.ndarray) -> np.ndarray:
    """Error remaining after subtracting the member-interval error floor."""
    current = np.asarray(current_values, np.float64)
    targets = np.asarray(target_values, np.float64)
    floor = np.asarray(error_floor, np.float64)
    if current.shape != targets.shape or floor.shape != targets.shape:
        raise ValueError("recoverable error inputs must have matching shapes")
    return np.maximum(np.abs(current - targets) - floor, 0.0)


def _best_member_achievable_l1_gain(
    member_values: np.ndarray,
    target_values: np.ndarray,
    current_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return attainable shared-band improvement and its best-member floor."""
    members = np.asarray(member_values, np.float64)
    targets = np.asarray(target_values, np.float64)
    current = np.asarray(current_values, np.float64)
    if (members.ndim != 3
            or targets.shape != (len(members), members.shape[2])
            or current.shape != targets.shape):
        raise ValueError("achievable gain inputs have incompatible shapes")
    member_l1 = np.mean(
        np.abs(members - targets[:, None, :]), axis=2)
    floor = np.min(member_l1, axis=1)
    current_l1 = np.mean(np.abs(current - targets), axis=1)
    return np.maximum(current_l1 - floor, 0.0), floor
