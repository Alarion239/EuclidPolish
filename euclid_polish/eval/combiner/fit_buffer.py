"""Bounded, brightness-stratified pixel sample of streamed fields."""

from __future__ import annotations

import numpy as np

from euclid_polish.config import Config
from euclid_polish.eval.combiner.asinh_space import BAND_NAMES, _band_scale, _stretched_psnr_from_mse


class FitBufferAccumulator:
    """Bounded, aligned four-band pixels for fitting the incremental combiner.

    Sampling is stratified by the brightest target band, but a selected pixel
    always retains every member and every band.  This alignment is what makes
    one shared asinh-space model possible.
    """

    def __init__(self, band_names, *, max_rows: int = 200_000,
                 n_bright_bins: int = 8, per_bin_per_field: int = 250,
                 level_range: tuple[float, float] = (-1.0, 12.0), seed: int = 0):
        self.band_names = tuple(band_names)
        self.max_rows = int(max_rows)
        self.n_bright_bins = int(n_bright_bins)
        self.per_bin_per_field = int(per_bin_per_field)
        self.edges = np.linspace(level_range[0], level_range[1],
                                 self.n_bright_bins + 1)
        self._rng = np.random.default_rng(seed)
        self._X: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._n = 0
        self._member_vis_psnr_sum: np.ndarray | None = None
        self._member_asinh_l1_sum: np.ndarray | None = None
        self._n_psnr_fields = 0
        self._coherence_accumulator = None

    def add(self, preds: np.ndarray, hr: np.ndarray) -> None:
        raw = np.asarray(preds, np.float32)
        target = np.asarray(hr, np.float32)
        if raw.ndim != 4 or target.ndim != 3:
            raise ValueError(f"expected (M,H,W,C)/(H,W,C), got {raw.shape}/{target.shape}")
        m, _, _, c = raw.shape
        if c != len(self.band_names) or target.shape[-1] != c:
            raise ValueError(f"expected bands {self.band_names}, got {c}")
        vis_index = self.band_names.index("VIS") if "VIS" in self.band_names else 0
        knee = float(Config.STRETCH_SCALE_E)
        truth_vis = np.arcsinh(
            np.asarray(target[..., vis_index], np.float64) / knee)
        member_psnr = np.empty(m, np.float64)
        for mi in range(m):
            pred_vis = np.arcsinh(
                np.asarray(raw[mi, ..., vis_index], np.float64) / knee)
            mse = float(np.mean((pred_vis - truth_vis) ** 2))
            member_psnr[mi] = _stretched_psnr_from_mse(mse)
        member_vis_psnr_sum = self._member_vis_psnr_sum
        if member_vis_psnr_sum is None:
            member_vis_psnr_sum = np.zeros(m, np.float64)
            self._member_vis_psnr_sum = member_vis_psnr_sum
        if len(member_vis_psnr_sum) != m:
            raise ValueError("fit-buffer member count changed between fields")
        member_vis_psnr_sum += member_psnr
        band_scales = np.asarray(
            [_band_scale(name) for name in self.band_names], np.float64)
        members_asinh = np.arcsinh(
            np.asarray(raw, np.float64) / band_scales[None, None, None, :])
        target_asinh = np.arcsinh(
            np.asarray(target, np.float64) / band_scales[None, None, :])
        member_l1 = np.mean(
            np.abs(members_asinh - target_asinh[None, ...]), axis=(1, 2, 3))
        member_asinh_l1_sum = self._member_asinh_l1_sum
        if member_asinh_l1_sum is None:
            member_asinh_l1_sum = np.zeros(m, np.float64)
            self._member_asinh_l1_sum = member_asinh_l1_sum
        member_asinh_l1_sum += member_l1
        self._n_psnr_fields += 1
        if raw.shape[1] == raw.shape[2]:
            from euclid_polish.eval.power_spectrum import EnsembleSpectrumAccumulator

            if self._coherence_accumulator is None:
                self._coherence_accumulator = EnsembleSpectrumAccumulator(
                    int(raw.shape[1]), float(Config.DEFAULT_PIXEL_SCALE),
                    collect_pairwise=False)
            self._coherence_accumulator.add(
                target[..., vis_index], np.mean(raw[..., vis_index], axis=0),
                raw[..., vis_index])
        if self._n >= self.max_rows:
            return
        pixels = raw.reshape(m, -1, c).transpose(1, 0, 2)
        targets = target.reshape(-1, c)
        scales = np.asarray([_band_scale(name) for name in self.band_names])
        target_asinh = np.arcsinh(targets / scales[None, :])
        level = np.max(target_asinh, axis=1)
        bin_idx = np.clip(np.digitize(level, self.edges) - 1,
                          0, self.n_bright_bins - 1)
        for bin_i in range(self.n_bright_bins):
            if self._n >= self.max_rows:
                break
            selected = np.where(bin_idx == bin_i)[0]
            if selected.size == 0:
                continue
            take = int(min(self.per_bin_per_field, selected.size,
                           self.max_rows - self._n))
            pick = self._rng.choice(selected, size=take, replace=False)
            self._X.append(pixels[pick])
            self._y.append(targets[pick])
            self._n += take

    def buffer(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._X:
            return (np.zeros((0, 0, len(self.band_names)), np.float32),
                    np.zeros((0, len(self.band_names)), np.float32))
        return (np.concatenate(self._X).astype(np.float32),
                np.concatenate(self._y).astype(np.float32))

    def member_validation_psnr(self) -> np.ndarray | None:
        if self._member_vis_psnr_sum is None or self._n_psnr_fields <= 0:
            return None
        return self._member_vis_psnr_sum.copy() / self._n_psnr_fields

    def member_validation_metrics(self) -> dict[str, np.ndarray]:
        metrics: dict[str, np.ndarray] = {}
        if self._n_psnr_fields > 0:
            if self._member_vis_psnr_sum is not None:
                metrics["vis_asinh_psnr"] = (
                    self._member_vis_psnr_sum.copy() / self._n_psnr_fields)
            if self._member_asinh_l1_sum is not None:
                metrics["asinh_l1"] = (
                    self._member_asinh_l1_sum.copy() / self._n_psnr_fields)
        if self._coherence_accumulator is not None:
            scores = self._coherence_accumulator.coherence_scores().get("scores", [])
            members = [row for row in scores
                       if str(row.get("id", "")).startswith("member_")]
            if members:
                members.sort(key=lambda row: int(str(row["id"]).split("_", 1)[1]))
                metrics["coherence_overall"] = np.asarray(
                    [row.get("overall", np.nan) for row in members], np.float64)
                metrics["coherence_sr"] = np.asarray(
                    [row.get("sr", np.nan) for row in members], np.float64)
        return metrics


def build_fit_buffers_from_fields(field_iter, band_names=BAND_NAMES, **kwargs):
    accumulator = FitBufferAccumulator(band_names, **kwargs)
    for predictions, target in field_iter:
        accumulator.add(predictions, target)
    return accumulator.buffer()
