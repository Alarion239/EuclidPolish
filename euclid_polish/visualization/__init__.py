"""
Visualization module for EuclidPolish.

This module provides visualization utilities for all aspects of the project,
including Euclid data, sky generation, and training results. The drawing helpers of the interactive menu are
lab code in :mod:`euclid_polish_lab.visualization.methods`.
"""

from typing import TYPE_CHECKING

from euclid_polish._moved import moved_attribute
from euclid_polish.visualization.base import BaseVisualizer

__all__ = [
    "BaseVisualizer",
]


if not TYPE_CHECKING:
    # The type checker does not see this hook, so it still flags a misspelled name and an old one.
    def __getattr__(name: str) -> object:
        return moved_attribute(__name__, name)
