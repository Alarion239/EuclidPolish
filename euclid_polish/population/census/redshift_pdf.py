"""Redshift probabilities of the census galaxies on the grid of the galaxy fit."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.population.census.files import euclid_phz_pdf_path
from euclid_polish.population.joint_galaxy import LF_Z_EDGES

PHZ_PDF_GRID = np.linspace(0.0, 6.0, 601, dtype=np.float64)


def result_vector(raw: Any, key: str, length: int) -> np.ndarray | None:
    """Return one finite archive vector without leaking masked values."""
    try:
        value = raw[key]
    except (KeyError, IndexError, TypeError):
        return None
    if value is None or np.ma.is_masked(value):
        return None
    try:
        if isinstance(value, (str, bytes, np.bytes_)):
            text = (
                value.decode("utf-8")
                if isinstance(value, (bytes, np.bytes_)) else value
            ).strip()
            if len(text) >= 2 and (text[0], text[-1]) in {
                ("[", "]"), ("(", ")"), ("{", "}"),
            }:
                text = text[1:-1]
            tokens = text.replace(",", " ").split()
            array = np.asarray(tokens, dtype=np.float64).reshape(-1)
        else:
            array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size != length or not np.isfinite(array).all():
        return None
    return array


def rebin_redshift_pdf(value: np.ndarray | None) -> tuple[np.ndarray | None, float]:
    """Compress the fixed Q1 601-point redshift PDF onto the fit grid."""
    if value is None or np.any(value < 0.0):
        return None, 0.0
    total = float(np.sum(value))
    if not math.isfinite(total) or total <= 0.0:
        return None, 0.0
    probability = value / total
    rebinned = np.histogram(
        PHZ_PDF_GRID, bins=LF_Z_EDGES, weights=probability,
    )[0].astype(np.float64)
    retained = float(np.sum(rebinned))
    if not math.isfinite(retained) or retained <= 0.0:
        return None, 0.0
    rebinned /= retained
    if not np.isfinite(rebinned).all() or np.any(rebinned < 0.0):
        return None, 0.0
    return rebinned.astype(np.float32), retained


def write_phz_pdf_cache(
    path: Path, object_ids: list[str], probability: list[np.ndarray],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    matrix = (
        np.stack(probability).astype(np.float32)
        if probability else np.empty((0, len(LF_Z_EDGES) - 1), np.float32)
    )
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            object_id=np.asarray(object_ids, dtype=str),
            probability=matrix,
            z_edges=np.asarray(LF_Z_EDGES, dtype=np.float64),
        )
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    os.replace(temporary, path)
    return digest


def read_phz_pdf_cache(path: str | Path | None = None) -> dict[str, np.ndarray]:
    source = Path(path) if path is not None else euclid_phz_pdf_path()
    with np.load(source, allow_pickle=False) as data:
        object_id = np.asarray(data["object_id"]).astype(str)
        probability = np.asarray(data["probability"], dtype=np.float64)
        z_edges = np.asarray(data["z_edges"], dtype=np.float64)
    if probability.shape != (object_id.size, z_edges.size - 1):
        raise ValueError("PHZ PDF cache arrays are not aligned")
    if (
        probability.size
        and (not np.isfinite(probability).all() or np.any(probability < 0.0))
    ):
        raise ValueError("PHZ PDF cache contains invalid probabilities")
    if probability.size and not np.allclose(
        np.sum(probability, axis=1), 1.0, rtol=1e-5, atol=1e-6,
    ):
        raise ValueError("PHZ PDF cache rows are not normalized")
    return {
        "object_id": object_id,
        "probability": probability,
        "z_edges": z_edges,
    }
