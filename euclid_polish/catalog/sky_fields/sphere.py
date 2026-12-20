"""Positions on the sky as unit vectors."""

from __future__ import annotations

import math

import numpy as np

__all__ = ["angles_from_unit", "random_position_in_cap", "separations_deg", "unit_vector", "unit_vectors"]


def unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """``(n, 3)`` unit vectors of ``n`` positions in degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def unit_vector(ra_deg: float, dec_deg: float) -> np.ndarray:
    """The unit vector of one position in degrees."""
    return unit_vectors(np.asarray([ra_deg]), np.asarray([dec_deg]))[0]


def angles_from_unit(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(ra, dec)`` in degrees of ``(n, 3)`` vectors of any length."""
    vectors = np.asarray(vectors, dtype=np.float64)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    ra = np.rad2deg(np.arctan2(vectors[:, 1], vectors[:, 0])) % 360.0
    dec = np.rad2deg(np.arcsin(np.clip(vectors[:, 2], -1.0, 1.0)))
    return ra, dec


def separations_deg(
    ra_deg: float, dec_deg: float, other_ra_deg: np.ndarray, other_dec_deg: np.ndarray,
) -> np.ndarray:
    """Angles in degrees between one position and many."""
    others = unit_vectors(other_ra_deg, other_dec_deg)
    return np.rad2deg(np.arccos(np.clip(others @ unit_vector(ra_deg, dec_deg), -1.0, 1.0)))


def random_position_in_cap(
    ra_deg: float, dec_deg: float, radius_deg: float, rng: np.random.Generator,
) -> tuple[float, float]:
    """One position drawn uniformly, by solid angle, from a spherical cap."""
    if not 0.0 <= float(radius_deg) < 180.0:
        raise ValueError("radius_deg must be in [0, 180)")
    ra = math.radians(float(ra_deg))
    dec = math.radians(float(dec_deg))
    east = np.asarray([-math.sin(ra), math.cos(ra), 0.0])
    north = np.asarray([
        -math.sin(dec) * math.cos(ra),
        -math.sin(dec) * math.sin(ra),
        math.cos(dec),
    ])
    cos_radius = math.cos(math.radians(float(radius_deg)))
    cos_theta = 1.0 - float(rng.random()) * (1.0 - cos_radius)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    bearing = 2.0 * math.pi * float(rng.random())
    vector = (
        cos_theta * unit_vector(ra_deg, dec_deg)
        + sin_theta * (math.cos(bearing) * north + math.sin(bearing) * east)
    )
    out_ra, out_dec = angles_from_unit(vector[None, :])
    return float(out_ra[0]), float(out_dec[0])
