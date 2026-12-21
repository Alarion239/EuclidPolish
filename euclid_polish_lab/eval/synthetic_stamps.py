"""Stamps around single sources of the synthetic fields: their choice, their cubes and their files.

Synthetic fields are crowded. A stamp has one known source at its center, a lens or a galaxy, so that it
compares to the cutout of a real object.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.sky.generation.source_catalog import source_is_off_field
from euclid_polish_lab.eval.model_identity import ModelIdentity, remove_model_outputs, write_model_identity
from euclid_polish_lab.eval.stamp_geometry import crop_stamp

#: The groups of the evaluation: the grade in the manifest and the type of the source at the center.
SUBGROUPS = (("syn-lens", "lens"), ("syn-gal", "galaxy"))


@dataclass(frozen=True)
class PlannedStamp:
    """One stamp that a run will cut.

    Attributes
    ----------
    field : int
        Index of the record.
    grade : str
        Group in the manifest.
    source : dict
        Row of the source catalog, with ``x_pix`` and ``y_pix`` on the HR grid.
    rank : int
        Place of the source in its field, the brightest of its type first.
    """

    field: int
    grade: str
    source: dict[str, Any]
    rank: int

    @property
    def id(self) -> str:
        """str : Name of the stamp, unique in its run."""
        return f"{self.grade}_{self.field:04d}_{self.rank}"

    @property
    def center(self) -> tuple[float, float]:
        """tuple of float : x and y of the source on the HR grid."""
        return float(self.source["x_pix"]), float(self.source["y_pix"])


@dataclass(frozen=True)
class StampCubes:
    """The images of one stamp, in electrons.

    Attributes
    ----------
    lr : ndarray, shape (m / 2, m / 2, C)
    sr : ndarray, shape (m, m, C) or (m, m)
    truth : ndarray, shape (m, m, C)
        The sharp truth.
    target : ndarray, shape (m, m, C)
        The truth at the resolution of the training target.
    """

    lr: np.ndarray
    sr: np.ndarray
    truth: np.ndarray
    target: np.ndarray


def _flux(source: dict[str, Any]) -> float:
    try:
        return float(source.get("flux_vis_e", 0.0))
    except (TypeError, ValueError):
        return 0.0


def fitting_sources(sources: Sequence[dict[str, Any]], want_type: str, *, field: int,
                    m: int) -> list[dict[str, Any]]:
    """The sources of one type whose stamp lies inside the field, the brightest in VIS first.

    Parameters
    ----------
    sources : sequence of dict
        Rows of the source catalog of one field.
    want_type : str
        ``lens`` or ``galaxy``.
    field : int
        Side of the field in HR pixels.
    m : int
        Side of the stamp in HR pixels.
    """
    low, high = m / 2.0, field - m / 2.0
    inside = [s for s in sources
              if s.get("type") == want_type and not source_is_off_field(s)
              and low <= float(s["x_pix"]) <= high and low <= float(s["y_pix"]) <= high]
    return sorted(inside, key=lambda s: -_flux(s))


def plan_stamps(sources_by_field: Mapping[int, Sequence[dict[str, Any]]], n: int, *, field: int, m: int,
                seed: int, log: Callable[[str], None]) -> list[PlannedStamp]:
    """Choose up to ``n`` stamps of each group.

    The fields take turns in random order. Each gives its brightest source first, then the next one, so
    the stamps spread over as many fields as possible.

    Returns
    -------
    list of PlannedStamp
        In the order of the fields.
    """
    order = sorted(sources_by_field)
    np.random.default_rng(seed).shuffle(order)
    plan: list[PlannedStamp] = []
    for grade, source_type in SUBGROUPS:
        fitting = {i: fitting_sources(sources_by_field[i], source_type, field=field, m=m) for i in order}
        deepest = max((len(sources) for sources in fitting.values()), default=0)
        turns = [PlannedStamp(i, grade, fitting[i][rank], rank)
                 for rank in range(deepest) for i in order if rank < len(fitting[i])]
        taken = turns[:n]
        plan.extend(taken)
        n_fields = sum(1 for sources in fitting.values() if sources)
        log(f"{grade}: {len(taken)}/{n} stamps across {n_fields} field(s)"
            + (" (brightest first)" if len(taken) == n else " — short of target (brightest taken first)"))
    return sorted(plan, key=lambda stamp: (stamp.field, stamp.grade, stamp.rank))


def cut_stamp(center: tuple[float, float], m: int, field: StampCubes) -> StampCubes:
    """Cut the stamp of ``m`` HR pixels around ``center`` out of the cubes of its field.

    The truth of a VIS-only record has no band axis; its stamp gets one.
    """
    def cut(cube: np.ndarray, shrink: int = 1) -> np.ndarray:
        # A copy: float32 sums over a stamp depend on its layout in memory.
        stamp = crop_stamp(cube, cx=center[0] / shrink, cy=center[1] / shrink, m=m // shrink)
        return np.ascontiguousarray(stamp)

    def cut_truth(cube: np.ndarray) -> np.ndarray:
        stamp = cut(cube)
        return stamp if stamp.ndim == 3 else stamp[..., None]

    return StampCubes(lr=cut(field.lr, shrink=2), sr=cut(field.sr),
                      truth=cut_truth(field.truth), target=cut_truth(field.target))


def write_stamp(obj_dir: str, stamp: PlannedStamp, cubes: StampCubes, identity: ModelIdentity, *,
                asinh_scale: float) -> None:
    """Write the images of a stamp as FITS files, with the record of the model behind the SR.

    Parameters
    ----------
    obj_dir : str
        Folder of the stamp. It may hold an earlier version, which is replaced.
    stamp : PlannedStamp
    cubes : StampCubes
    identity : ModelIdentity
        The model that made the SR.
    asinh_scale : float
        Knee for the pictures of the stamp, in electrons.
    """
    x, y = stamp.center
    bands = (",".join(Config.LR_INPUT_BAND_NAMES), "NAXIS3 plane order (band 0 = VIS)")

    def write(name: str, cube: np.ndarray, what: str, **cards: Any) -> None:
        header = fits.Header()
        header["OBJECT"] = f"{stamp.grade} {what}"
        header["BUNIT"] = "electron"
        header["ASINH"] = (asinh_scale, "asinh knee for the local renderer")
        header["SRCX"] = (x, "source x_pix in HR field")
        header["SRCY"] = (y, "source y_pix in HR field")
        header["BANDS"] = bands
        for key, card in cards.items():
            header[key] = card
        planes = np.moveaxis(cube, -1, 0) if cube.ndim == 3 else cube
        fits.PrimaryHDU(np.ascontiguousarray(planes), header=header).writeto(
            os.path.join(obj_dir, name), overwrite=True, output_verify="silentfix")

    os.makedirs(obj_dir, exist_ok=True)
    write("original_stack.fits", cubes.lr, "LR stamp (electrons)")
    remove_model_outputs(obj_dir)
    write("SR.fits", cubes.sr, "SR stamp (WDSR)")
    write("HR.fits", cubes.truth, "HR truth (electrons)")
    write("BHR.fits", cubes.target, "blurred HR target (electrons)",
          TARGFWH=(float(Config.TARGET_PSF_FWHM_ARCSEC), "Gaussian target PSF FWHM [arcsec]"))
    write_model_identity(obj_dir, identity)
