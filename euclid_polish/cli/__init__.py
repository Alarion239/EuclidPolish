"""
CLI framework for EuclidPolish.

This module provides a unified command-line interface for all EuclidPolish operations. The library command is
:mod:`euclid_polish.cli.app`; the interactive menu and its prompt helpers (:mod:`euclid_polish.cli.utils`) are
lab code.
"""

from euclid_polish._moved import moved_attribute


def __getattr__(name: str) -> object:
    return moved_attribute(__name__, name)
