"""Redshift probabilities of the census galaxies on the grid of the galaxy fit."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.io.atomic import temporary_sibling
from euclid_polish_lab.population.joint_galaxy import LF_Z_EDGES

#: The redshifts of the archive's probability vectors.
PHZ_PDF_GRID = np.linspace(0.0, 6.0, 601, dtype=np.float64)


@dataclass(frozen=True)
class RebinnedPdf:
    """Probability per redshift bin of the fit, and the share of the archive's PDF inside the grid."""

    probability: np.ndarray
    retained: float


def rebin_redshift_pdf(value: np.ndarray | None) -> RebinnedPdf | None:
    """Sum an archive PDF over the bins of the fit; ``None`` when it is absent or not a probability."""
    if value is None or np.any(value < 0.0):
        return None
    total = float(np.sum(value))
    if not np.isfinite(total) or total <= 0.0:
        return None
    rebinned = np.histogram(PHZ_PDF_GRID, bins=LF_Z_EDGES, weights=value / total)[0].astype(np.float64)
    retained = float(np.sum(rebinned))
    if not np.isfinite(retained) or retained <= 0.0:
        return None
    return RebinnedPdf((rebinned / retained).astype(np.float32), retained)


def write_phz_pdf_cache(path: Path, object_ids: Sequence[str], probability: Sequence[np.ndarray]) -> str:
    """Write one PDF per object to ``path``; returns the SHA-256 of the file."""
    matrix = (
        np.stack(probability).astype(np.float32)
        if probability else np.empty((0, len(LF_Z_EDGES) - 1), np.float32)
    )
    with temporary_sibling(path) as temporary:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                object_id=np.asarray(object_ids, dtype=str),
                probability=matrix,
                z_edges=np.asarray(LF_Z_EDGES, dtype=np.float64),
            )
        digest = file_sha256(temporary)
        os.replace(temporary, path)
    return digest
