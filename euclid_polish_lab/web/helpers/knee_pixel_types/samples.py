"""The sampled pixels of a knee-attribution run, with their brightness, knees and stamps.

Everything is in units of the noise σ per LR pixel of the band, measured on the stored
LR of the field from lag-4 differences (the noise of resampled NISP is correlated over
neighboring pixels; records up to version 4 hold a lag-1 σ that is 2.6 times too small).

The *scene* is the truth on synthetic fields. On real tiles it is the LR above the
clipped sky level of the tile, smoothed 3×3 (its noise is σ/3). The SR is not used there:
a hole of the model in a bright core would pass for a faint pixel. The brightness of a
pixel is the scene under it in the electrons that an LR pixel of that surface brightness
holds (the HR value times ``SCALE²``, the unit of the knees), over σ.

A pixel whose LR block holds a blanked pixel (exactly 0) is marked ``blank``:
``1/√(q² + 0)`` puts its share on the lowest knee whatever the network does.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from euclid_polish.instrument import EUCLID
from euclid_polish_lab.eval import knee_attribution as ka
from euclid_polish_lab.eval import knee_pixel_types as kt
from euclid_polish_lab.web.helpers import knee_attribution_runs as runs

BANDS = EUCLID.band_names
#: The two kinds of field of a run.
KINDS = ("synthetic", "real")
#: HR pixels per LR pixel along one side.
SCALE = EUCLID.rebin
#: Side of a stamp in HR pixels (odd).
STAMP = 41
#: Fewest pixels a group needs to be stacked and plotted.
MIN_GROUP = 12
#: Edges of the brightness bins in σ.
EDGES = kt.SIGMA_EDGES
N_BINS = len(EDGES) - 1
#: A pixel of a real tile with a fainter scene than this is noise and goes to the
#: first bin, "sky".
REAL_SKY_SIGMA = 0.1


@dataclass(frozen=True)
class FieldPlanes:
    """The images of one field, HWC float32 in electrons, and their noise.

    Attributes
    ----------
    sr, scene : ndarray
        The prediction and the scene on the HR grid.
    lr : ndarray
        The input on the LR grid.
    sigma : ndarray
        Noise σ of an LR pixel, one value per band.
    sky_level : ndarray or None
        Clipped sky level of a real tile, one value per band.
    """

    sr: np.ndarray
    scene: np.ndarray
    lr: np.ndarray
    sigma: np.ndarray
    sky_level: np.ndarray | None


@dataclass(frozen=True)
class Samples:
    """Sampled pixels, one row of every array per pixel.

    Attributes
    ----------
    field, band, y, x : ndarray
        Index of the field, index of the band and HR position.
    label : ndarray
        Name of the class of the pixel.
    weight : ndarray
        Number of field pixels it stands for.
    share : ndarray
        Share of every knee in the local split of its own band, ``(N, K)``.
    sigma : ndarray
        Noise σ of its band in its field, in electrons.
    bright : ndarray
        Brightness of the scene under it, in σ.
    blank : ndarray
        Whether its LR block holds a blanked pixel.
    log_q, log_q_chain : ndarray
        ``log10`` of the effective knee over σ, of the network and of the chain rule alone.
    block_sigma : ndarray
        Mean ``|x|`` of its LR block, in σ.
    """

    field: np.ndarray
    band: np.ndarray
    y: np.ndarray
    x: np.ndarray
    label: np.ndarray
    weight: np.ndarray
    share: np.ndarray
    sigma: np.ndarray
    bright: np.ndarray
    blank: np.ndarray
    log_q: np.ndarray
    log_q_chain: np.ndarray
    block_sigma: np.ndarray

    def __len__(self) -> int:
        return self.band.size

    @property
    def preference(self) -> np.ndarray:
        """Effective knee over that of the chain rule, in dex: the choice of the network itself."""
        return self.log_q - self.log_q_chain

    def select(self, rows: np.ndarray) -> Samples:
        """The pixels of ``rows``, a mask or an index array."""
        return Samples(**{f.name: getattr(self, f.name)[rows] for f in dataclasses.fields(self)})

    def of_band(self, band: int) -> Samples:
        """The pixels of one band that are not blank."""
        return self.select((self.band == band) & ~self.blank)


@dataclass(frozen=True)
class FieldSet:
    """The fields of one kind that one model was run on, and the pixels sampled there.

    Attributes
    ----------
    kind : str
        ``"synthetic"`` or ``"real"``.
    knees : ndarray
        Input knees of the model in electrons.
    refs : tuple of str
        Name of every field.
    planes : tuple of FieldPlanes
        Images of every field.
    samples : Samples
        The sampled pixels of all the fields.
    """

    kind: str
    knees: np.ndarray
    refs: tuple[str, ...]
    planes: tuple[FieldPlanes, ...]
    samples: Samples


def bin_label(index: int, kind: str) -> str:
    """Text of a brightness bin, such as ``"1–10σ"``."""
    low, high = EDGES[index], EDGES[index + 1]
    if index == 0:
        return f"sky < {REAL_SKY_SIGMA:g}σ" if kind == "real" else f"< {high:g}σ"
    if index == N_BINS - 1:
        return f"≥ {low:g}σ"
    return f"{low:g}–{high:g}σ"


def bin_centers_log() -> np.ndarray:
    """``log10`` of the center of every brightness bin; the first, open one sits at -2.5."""
    centers = 0.5 * (np.log10(EDGES[:-1]) + np.log10(EDGES[1:]))
    centers[0] = -2.5
    return centers


def _real_scene(lr: np.ndarray, sky_level: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    above = lr - sky_level.astype(np.float32)
    smooth = uniform_filter(above, size=(3, 3, 1), mode="nearest") / SCALE ** 2
    return np.repeat(np.repeat(smooth, SCALE, axis=0), SCALE, axis=1)[:shape[0], :shape[1]]


def _read_planes(run_id: str, spec: str, ref: str, kind: str) -> FieldPlanes:
    """The stored images of one field with their noise and scene."""
    with np.load(runs.field_path(run_id, spec, ref)) as stored:
        sr = np.asarray(stored["sr"], np.float32)
        lr = np.asarray(stored["lr"], np.float32)
        truth = np.asarray(stored["truth"], np.float32) if "truth" in stored else None
    sigma = ka.noise_sigma(lr).astype(np.float64)
    if kind == "synthetic" and truth is not None:
        return FieldPlanes(sr, truth, lr, sigma, None)
    sky = np.array([kt.sky_level(lr[..., band], sigma[band]) for band in range(lr.shape[2])])
    return FieldPlanes(sr, _real_scene(lr, sky, sr.shape), lr, sigma, sky)


def _lr_blocks(field: np.ndarray, band: np.ndarray, y: np.ndarray, x: np.ndarray,
               planes: Sequence[FieldPlanes]) -> np.ndarray:
    """The LR block of every pixel in its own band, ``(N, 9)`` electrons, NaN beyond the field."""
    r = ka.LOCAL_RADIUS
    offsets = np.arange(-r, r + 1)
    out = np.full((band.size, offsets.size ** 2), np.nan)
    for index in np.unique(field):
        rows = np.flatnonzero(field == index)
        padded = np.pad(planes[index].lr, ((r, r), (r, r), (0, 0)), constant_values=np.nan)
        center_y = y[rows] // SCALE + r
        center_x = x[rows] // SCALE + r
        block_y = (center_y[:, None] + offsets)[:, :, None]
        block_x = (center_x[:, None] + offsets)[:, None, :]
        out[rows] = padded[block_y, block_x, band[rows][:, None, None]].reshape(rows.size, -1)
    return out


def _column(fields: Sequence[Mapping[str, Any]], key: str, dtype: Any = None) -> np.ndarray:
    return np.concatenate([np.asarray(field["samples"][key], dtype) for field in fields])


def _samples(fields: Sequence[Mapping[str, Any]], planes: Sequence[FieldPlanes], knees: np.ndarray,
             kind: str) -> Samples:
    """The pixels of the record with everything that follows from the images."""
    field = np.repeat(np.arange(len(fields)), [len(f["samples"]["band"]) for f in fields])
    band, y, x = (_column(fields, key, np.int64) for key in ("band", "y", "x"))
    share = np.concatenate([np.asarray(f["samples"]["knee_share_own_local"], np.float64)
                            .reshape(len(f["samples"]["band"]), -1) for f in fields])
    sigma = np.empty(band.size)
    for index, plane in enumerate(planes):
        rows = field == index
        sigma[rows] = plane.sigma[band[rows]]
    if kind == "real":
        bright = np.empty(band.size)
        for index, plane in enumerate(planes):
            rows = field == index
            bright[rows] = plane.scene[y[rows], x[rows], band[rows]] * SCALE ** 2 / sigma[rows]
        bright = np.where(bright < REAL_SKY_SIGMA, 10 ** -2.5, bright)
    else:
        bright = _column(fields, "value_e", np.float64) * SCALE ** 2 / sigma
    blocks = _lr_blocks(field, band, y, x, planes)
    log_sigma = np.log10(sigma)
    with np.errstate(all="ignore"):
        return Samples(field=field, band=band, y=y, x=x, label=_column(fields, "class"),
                       weight=_column(fields, "weight", np.float64), share=share, sigma=sigma,
                       bright=bright, blank=(blocks == 0).any(axis=1),
                       log_q=kt.effective_knee(share, knees) - log_sigma,
                       log_q_chain=kt.effective_knee(kt.mechanical_share(blocks, knees), knees) - log_sigma,
                       block_sigma=np.nanmean(np.abs(blocks), axis=1) / sigma)


def read_field_set(run_id: str, spec: str, entry: Mapping[str, Any], kind: str) -> FieldSet | None:
    """Fields and pixels of one kind, or ``None`` when the run has no field of that kind.

    Parameters
    ----------
    run_id, spec : str
        The run and the model in it.
    entry : mapping
        The entry of the model in the record of the run.
    kind : str
        ``"synthetic"`` or ``"real"``.
    """
    fields = [field for field in entry["fields"] if field["kind"] == kind]
    if not fields:
        return None
    knees = np.asarray(entry["knees"], np.float64)
    planes = tuple(_read_planes(run_id, spec, field["ref"], kind) for field in fields)
    return FieldSet(kind, knees, tuple(field["ref"] for field in fields), planes,
                    _samples(fields, planes, knees, kind))


@dataclass(frozen=True)
class Stamps:
    """Cutouts around every pixel in σ, each turned so that its scene is brighter upward."""

    sr: np.ndarray
    scene: np.ndarray


def cut_stamps(samples: Samples, planes: Sequence[FieldPlanes]) -> Stamps:
    """The stamps of the SR and of the scene around every pixel."""
    shape = (len(samples), STAMP, STAMP)
    sr, scene = np.empty(shape, np.float32), np.empty(shape, np.float32)
    for field in np.unique(samples.field):
        for band in np.unique(samples.band):
            rows = np.flatnonzero((samples.field == field) & (samples.band == band))
            if not rows.size:
                continue
            y, x = samples.y[rows], samples.x[rows]
            unit = (SCALE ** 2 / samples.sigma[rows])[:, None, None]
            sr[rows] = kt.cut_stamps(planes[field].sr[..., band], y, x, STAMP) * unit
            scene[rows] = kt.cut_stamps(planes[field].scene[..., band], y, x, STAMP) * unit
    moves = kt.alignment(scene)
    return Stamps(kt.apply_alignment(sr, moves), kt.apply_alignment(scene, moves))
